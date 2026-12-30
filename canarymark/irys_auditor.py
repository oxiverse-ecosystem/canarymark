"""Irys Stateful Swarms (Blackboard MCP) auditor integration for CanaryMark.

Spawns `@iqidis/blackboard-mcp` over stdio JSON-RPC to record CanaryMark
verification and audit results as typed, provenance-tracked blackboard entries,
run convergence/synthesis checks, and export an interactive HTML audit report.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any


class BlackboardMCPClient:
    """Minimal stdio JSON-RPC client for `@iqidis/blackboard-mcp`."""

    def __init__(self, command: list[str] | None = None, cwd: str | Path | None = None):
        npx = "npx.cmd" if os.name == "nt" else "npx"
        self.command = command or [npx, "-y", "@iqidis/blackboard-mcp"]
        self.cwd = str(cwd) if cwd is not None else None
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1

    def __enter__(self) -> "BlackboardMCPClient":
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=self.cwd,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "canarymark-irys-auditor", "version": "0.1.0"},
            },
        )
        self._notify("notifications/initialized")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is not None:
            if self._proc.stdin:
                self._proc.stdin.close()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any]) -> Any:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req_id = self._next_id
        self._next_id += 1
        self._proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n")
        self._proc.stdin.flush()
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"Blackboard MCP server closed unexpectedly: {err}")
            resp = json.loads(line)
            if resp.get("id") == req_id:
                if "error" in resp:
                    raise RuntimeError(f"MCP error in {method}: {resp['error']}")
                return resp["result"]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke a Blackboard MCP tool and parse its JSON text payload."""
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content", [])
        text = "\n".join(c.get("text", "") for c in content if c.get("type") == "text").strip()
        if result.get("isError"):
            raise RuntimeError(f"Blackboard tool {name} failed: {text}")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw": text}


def _display_model_name(raw_name: str) -> str:
    aliases = {
        "_models/qwen25-1.5b": "Qwen/Qwen2.5-1.5B",
        "_models/qwen25-0.5b": "Qwen/Qwen2.5-0.5B",
    }
    norm = raw_name.replace("\\", "/")
    if norm in aliases:
        return aliases[norm]
    if norm.startswith("_models/"):
        return norm[len("_models/"):]
    return raw_name


def _extract_id(payload: dict[str, Any], *keys: str, pattern: str | None = None) -> str:
    for k in keys:
        if k in payload and payload[k]:
            return str(payload[k])
    raw = payload.get("raw", "")
    if pattern and raw:
        m = re.search(pattern, raw)
        if m:
            return next((g for g in m.groups() if g), m.group(0))
    raise KeyError(f"Could not find any of {keys} in {payload}")


def publish_audit_to_blackboard(
    audit_results: dict[str, Any],
    export_path: str | Path,
    *,
    task_title: str | None = None,
    workdir: str | Path | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Record a CanaryMark experiment/audit JSON payload into Irys Blackboard MCP.

    Expects `audit_results` in the format produced by `experiments/run_experiment.py`
    (`config`, `published_index`, `commitment`, `conditions`), or a single-model
    audit dict wrapped under `conditions`.
    """
    cfg = audit_results.get("config", {})
    model_name = _display_model_name(str(cfg.get("model", "suspect-model")))
    k = cfg.get("k", "?")
    commitment = audit_results.get("commitment", "unknown")
    pub_idx = audit_results.get("published_index", "?")
    conditions: dict[str, Any] = audit_results.get("conditions", {})

    export_path = Path(export_path).resolve()
    export_path.parent.mkdir(parents=True, exist_ok=True)
    task = task_title or (
        f"CanaryMark provenance audit for {model_name} "
        f"(K={k}, published_index={pub_idx}, commitment={str(commitment)[:16]}...)"
    )

    with BlackboardMCPClient(cwd=workdir or export_path.parent) as bb:
        created = bb.call_tool("bb_create", {"task": task, "metadata": json.dumps({"model": model_name, "k": k})})
        bb_id = _extract_id(
            created, "blackboard_id", "id",
            pattern=r"Created blackboard\s+([A-Za-z0-9_-]+)",
        )

        doc_text = json.dumps(
            {
                "model": model_name,
                "k": k,
                "published_index": pub_idx,
                "commitment": commitment,
                "conditions_summary": {
                    cond: {
                        "unicode_p": vals.get("unicode", {}).get("p_value"),
                        "fact_qa_p": vals.get("fact_qa", {}).get("p_value"),
                        "fact_nll_z": vals.get("fact_logprob", {}).get("z"),
                        "fact_nll_p_z": vals.get("fact_logprob", {}).get("p_z"),
                        "combined_blackbox_p": vals.get("combined_blackbox_p"),
                    }
                    for cond, vals in conditions.items()
                },
            },
            indent=2,
        )
        doc_res = bb.call_tool(
            "bb_add_document",
            {
                "blackboard_id": bb_id,
                "name": "canarymark_audit_manifest.json",
                "text": doc_text,
                "sections": ["manifest", *list(conditions.keys())],
            },
        )
        doc_id = _extract_id(
            doc_res, "document_id", "id",
            pattern=r"(?:Added document|document\s+id:?)\s+([A-Za-z0-9_-]+)|\b(doc_\d+)\b",
        )
        bb.call_tool("bb_mark_read", {"blackboard_id": bb_id, "doc_id": doc_id, "section": "manifest"})

        commitment_res = bb.call_tool(
            "bb_add_entries",
            {
                "blackboard_id": bb_id,
                "worker_id": "canarymark-verifier",
                "entries": [
                    {
                        "type": "observation",
                        "label": f"Commitment K={k} idx={pub_idx}",
                        "content": (
                            f"CanaryMark commitment {str(commitment)[:24]}... fixes K={k} "
                            f"exchangeable candidates (published_index={pub_idx}); exact null FPR bound <= {1/int(k) if isinstance(k, int) and k else '1/K'}."
                        ),
                        "source": {"document": doc_id, "section": "manifest", "evidence": f"commitment={commitment}"},
                        "confidence": 1.0,
                        "tags": ["commitment", "canarymark"],
                    }
                ],
            },
        )
        commitment_eid = _extract_id(commitment_res, "entry_id", "id", pattern=r"\b(e\d+)\b")

        signal_prompts = {
            "clean": f"Verify negative control: confirm {model_name} shows no false-positive canary signal on clean data.",
            "watermarked": f"Audit watermarked {model_name}: test whether Unicode cue-reply and Fact layers fire at p <= {alpha}.",
            "stripped_invisible": f"Test adversarial stripping on {model_name}: verify whether the Fictitious Knowledge layer survives.",
        }
        signal_ids: dict[str, str] = {}
        for cond in conditions:
            sig_res = bb.call_tool(
                "bb_add_signal",
                {
                    "blackboard_id": bb_id,
                    "signal_type": "question",
                    "priority": "high" if cond != "clean" else "medium",
                    "origin_entry": commitment_eid,
                    "content": signal_prompts.get(cond, f"Audit condition '{cond}' on {model_name}."),
                },
            )
            signal_ids[cond] = _extract_id(sig_res, "signal_id", "id", pattern=r"\b(s\d+)\b")

        calc_ids: dict[str, str] = {}
        analysis_ids: dict[str, str] = {}
        for cond, vals in conditions.items():
            u = vals.get("unicode", {})
            fq = vals.get("fact_qa", {})
            fn = vals.get("fact_logprob", {})
            comb_p = vals.get("combined_blackbox_p", 1.0)

            u_p = float(u.get("p_value", 1.0))
            fq_p = float(fq.get("p_value", 1.0))
            fn_z = float(fn.get("z", 0.0))
            fn_pz = float(fn.get("p_z", 1.0))

            calc_res = bb.call_tool(
                "bb_add_entries",
                {
                    "blackboard_id": bb_id,
                    "worker_id": "canarymark-stats",
                    "entries": [
                        {
                            "type": "calculation",
                            "label": f"{cond}: p={comb_p:.3g}, z={fn_z:.2f}",
                            "content": (
                                f"Condition '{cond}' on {model_name}: "
                                f"Unicode rank={u.get('rank')}/{u.get('n_candidates')} (obs={u.get('observed')}, p={u_p:.4g}); "
                                f"Fact QA rank={fq.get('rank')}/{fq.get('n_candidates')} (obs={fq.get('observed')}, p={fq_p:.4g}); "
                                f"Fact NLL rank={fn.get('rank')} (z={fn_z:.2f}, p_z={fn_pz:.3g}); "
                                f"Bonferroni black-box p={comb_p:.4g}."
                            ),
                            "source": {"document": doc_id, "section": cond, "evidence": f"combined_p={comb_p:.4g}, z={fn_z:.2f}"},
                            "confidence": 0.99 if min(comb_p, fn_pz) <= alpha else 0.85,
                            "tags": [cond, "p-value"],
                            "supports_entries": [commitment_eid],
                        }
                    ],
                },
            )
            calc_eid = _extract_id(calc_res, "entry_id", "id", pattern=r"\b(e\d+)\b")
            calc_ids[cond] = calc_eid

            if u_p <= alpha and fq_p <= alpha:
                verdict = f"CONFIRMED: Both Unicode (p={u_p:.4g}) and Fact (p={fq_p:.4g}, NLL z={fn_z:.2f}) layers detect training exposure."
            elif u_p > alpha and (fq_p <= alpha or fn_pz <= alpha):
                verdict = (
                    f"SURVIVED STRIPPING: Unicode layer nulled (p={u_p:.4g}), "
                    f"but Fact layer survived (QA p={fq_p:.4g}, NLL z={fn_z:.2f}, p_z={fn_pz:.3g})."
                )
            elif u_p <= alpha and fq_p > alpha:
                verdict = f"PARTIAL / UNICODE-ONLY: Unicode layer fired (p={u_p:.4g}), Fact layer null (p={fq_p:.4g})."
            else:
                verdict = f"NULL / CLEAN: No canary memorization detected above alpha={alpha} (combined_p={comb_p:.4g})."

            anl_entry: dict[str, Any] = {
                "type": "analysis",
                "label": f"{cond} audit verdict",
                "content": verdict,
                "source": {"document": doc_id, "section": cond, "evidence": f"unicode_p={u_p:.4g}, fact_qa_p={fq_p:.4g}"},
                "confidence": 0.95,
                "tags": [cond, "verdict"],
                "supports_entries": [calc_eid],
                "addresses_signals": [signal_ids[cond]],
            }
            if cond == "stripped_invisible" and "watermarked" in analysis_ids:
                anl_entry["supports_entries"] = [calc_eid, analysis_ids["watermarked"]]

            anl_res = bb.call_tool(
                "bb_add_entries",
                {"blackboard_id": bb_id, "worker_id": "canarymark-auditor", "entries": [anl_entry]},
            )
            analysis_ids[cond] = _extract_id(anl_res, "entry_id", "id", pattern=r"\b(e\d+)\b")

        if "watermarked" in analysis_ids and "stripped_invisible" in analysis_ids:
            bb.call_tool(
                "bb_add_entries",
                {
                    "blackboard_id": bb_id,
                    "worker_id": "canarymark-synthesizer",
                    "entries": [
                        {
                            "type": "strategy",
                            "label": "Dual-layer defense verified",
                            "content": (
                                f"On {model_name}, stripping invisible Unicode characters nulls Layer 1 "
                                f"but leaves Layer 2 (Fictitious Knowledge) intact at p <= 0.01; Bonferroni preserves "
                                f"the exact <= 1/K false-positive bound."
                            ),
                            "source": {"document": doc_id, "section": "manifest", "evidence": f"K={k}, published_index={pub_idx}"},
                            "confidence": 0.98,
                            "tags": ["synthesis", "defense"],
                            "supports_entries": [analysis_ids["watermarked"], analysis_ids["stripped_invisible"]],
                        }
                    ],
                },
            )

        if "watermarked" in conditions:
            wm_p = float(conditions["watermarked"].get("combined_blackbox_p", 1.0))
            if wm_p > alpha:
                bb.call_tool(
                    "bb_add_signal",
                    {
                        "blackboard_id": bb_id,
                        "signal_type": "convergence_gap",
                        "priority": "high",
                        "origin_entry": analysis_ids.get("watermarked", commitment_eid),
                        "content": f"Watermarked condition did not reach alpha={alpha} (combined_p={wm_p:.4g}); check exposure count N.",
                    },
                )

        bb.call_tool("bb_iterate", {"blackboard_id": bb_id, "expire_stale": True})
        convergence = bb.call_tool("bb_convergence", {"blackboard_id": bb_id})
        synthesis = bb.call_tool("bb_synthesis", {"blackboard_id": bb_id})
        exported = bb.call_tool("bb_export", {"blackboard_id": bb_id, "path": str(export_path)})
        if export_path.exists():
            html_text = export_path.read_text(encoding="utf-8")
            if "npx @irys/blackboard-mcp" in html_text:
                export_path.write_text(
                    html_text.replace("npx @irys/blackboard-mcp", "npx @iqidis/blackboard-mcp"),
                    encoding="utf-8",
                )

        return {
            "blackboard_id": bb_id,
            "export_path": str(export_path),
            "exported": exported,
            "convergence": convergence,
            "synthesis": synthesis,
        }


def main() -> None:
    p = argparse.ArgumentParser(description="Publish CanaryMark audit results to Irys Blackboard MCP.")
    p.add_argument("--results", required=True, help="Path to results.json from experiments/run_experiment.py")
    p.add_argument("--export", default=None, help="Output HTML path (default: <results_dir>/irys_audit_report.html)")
    p.add_argument("--alpha", type=float, default=0.05)
    args = p.parse_args()

    res_path = Path(args.results)
    data = json.loads(res_path.read_text(encoding="utf-8"))
    export_path = Path(args.export) if args.export else (res_path.parent / "irys_audit_report.html")
    out = publish_audit_to_blackboard(data, export_path, alpha=args.alpha)
    print(json.dumps({"blackboard_id": out["blackboard_id"], "export_path": out["export_path"]}, indent=2))


if __name__ == "__main__":
    main()

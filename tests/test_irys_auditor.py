"""Unit tests for the Irys Blackboard MCP auditor integration."""

from __future__ import annotations

from pathlib import Path

from canarymark import irys_auditor


class _FakeBlackboardClient:
    def __init__(self, cwd=None):
        self.calls: list[tuple[str, dict]] = []
        self._entry_n = 0
        self._sig_n = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None

    def call_tool(self, name: str, arguments: dict) -> dict:
        self.calls.append((name, arguments))
        if name == "bb_create":
            return {"raw": "✓ Created blackboard abcd1234\n"}
        if name == "bb_add_document":
            return {"raw": "✓ Added document doc_1 (canarymark_audit_manifest.json)\n"}
        if name == "bb_add_entries":
            self._entry_n += 1
            return {"raw": f"✓ Added entry e{self._entry_n}\n"}
        if name == "bb_add_signal":
            self._sig_n += 1
            return {"raw": f"✓ Added signal s{self._sig_n}\n"}
        if name == "bb_export":
            Path(arguments["path"]).write_text("<html>npx @irys/blackboard-mcp</html>", encoding="utf-8")
            return {"raw": f"Exported to {arguments['path']}"}
        return {"raw": "ok"}


def test_publish_audit_to_blackboard(tmp_path, monkeypatch):
    fake_client = _FakeBlackboardClient()
    monkeypatch.setattr(irys_auditor, "BlackboardMCPClient", lambda cwd=None: fake_client)

    sample = {
        "config": {"model": "_models/qwen25-1.5b", "k": 100},
        "published_index": 39,
        "commitment": "deadbeef" * 8,
        "conditions": {
            "clean": {
                "unicode": {"rank": 40, "n_candidates": 100, "observed": 0.0, "p_value": 1.0},
                "fact_qa": {"rank": 15, "n_candidates": 100, "observed": 0.083, "p_value": 0.2},
                "fact_logprob": {"rank": 37, "p_value": 0.37, "z": -0.42, "p_z": 0.338},
                "combined_blackbox_p": 0.4,
            },
            "watermarked": {
                "unicode": {"rank": 1, "n_candidates": 100, "observed": 0.5, "p_value": 0.01},
                "fact_qa": {"rank": 1, "n_candidates": 100, "observed": 0.667, "p_value": 0.01},
                "fact_logprob": {"rank": 1, "p_value": 0.01, "z": -10.91, "p_z": 5.36e-28},
                "combined_blackbox_p": 0.02,
            },
        },
    }

    export_file = tmp_path / "audit.html"
    res = irys_auditor.publish_audit_to_blackboard(sample, export_file)

    assert res["blackboard_id"] == "abcd1234"
    assert export_file.exists()
    assert "@iqidis/blackboard-mcp" in export_file.read_text(encoding="utf-8")
    create_call = dict(fake_client.calls)["bb_create"]
    assert "Qwen/Qwen2.5-1.5B" in create_call["task"]
    tool_names = [name for name, _ in fake_client.calls]
    assert "bb_add_signal" in tool_names
    assert tool_names[-4:] == ["bb_iterate", "bb_convergence", "bb_synthesis", "bb_export"]

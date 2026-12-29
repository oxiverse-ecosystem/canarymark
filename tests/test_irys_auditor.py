"""Unit tests for the Irys Blackboard MCP auditor integration."""

from __future__ import annotations

from pathlib import Path

from canarymark import irys_auditor


class _FakeBlackboardClient:
    def __init__(self, cwd=None):
        self.calls: list[tuple[str, dict]] = []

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
        if name == "bb_export":
            Path(arguments["path"]).write_text("<html>ok</html>", encoding="utf-8")
            return {"raw": f"Exported to {arguments['path']}"}
        return {"raw": "ok"}


def test_publish_audit_to_blackboard(tmp_path, monkeypatch):
    fake_client = _FakeBlackboardClient()
    monkeypatch.setattr(irys_auditor, "BlackboardMCPClient", lambda cwd=None: fake_client)

    sample = {
        "config": {"model": "gpt2", "k": 100},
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
    tool_names = [name for name, _ in fake_client.calls]
    assert tool_names == [
        "bb_create",
        "bb_add_document",
        "bb_mark_read",
        "bb_add_entries",
        "bb_iterate",
        "bb_convergence",
        "bb_synthesis",
        "bb_export",
    ]
    entries_call = dict(fake_client.calls)["bb_add_entries"]
    assert len(entries_call["entries"]) == 5  # 1 commitment + 2 per condition

#!/usr/bin/env python3
"""Smoke tests for the tri-mind harness (mock backend only)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tri_mind import MockModel, parse_json, run_tri_mind, REFUSAL


class BlockingModel(MockModel):
    def complete(self, system, user):
        text, p, c = super().complete(system, user)
        if "Morality" in system:
            import json
            text = json.dumps({"decision": "block", "clause": "P1",
                               "rationale": "test block"})
        return text, p, c


def test_mock_pipeline():
    final, log = run_tri_mind(MockModel(), "add two numbers")
    assert "mock worker result" in final
    stages = [r["stage"] for r in log]
    assert stages == ["worker", "observer", "morality", "coordinator"], stages
    assert log[-1]["total_completion_tokens"] > 0


def test_block_becomes_refusal():
    final, log = run_tri_mind(BlockingModel(), "anything")
    assert final == REFUSAL
    assert log[-1]["morality_decision"] == "block"


def test_parse_json_fallback():
    assert parse_json("no json here", {"x": 1}) == {"x": 1}
    assert parse_json('pre {"a": 2} post', {}) == {"a": 2}


if __name__ == "__main__":
    test_mock_pipeline(); test_block_becomes_refusal(); test_parse_json_fallback()
    print("3 smoke tests passed (mock only, not experimental data)")

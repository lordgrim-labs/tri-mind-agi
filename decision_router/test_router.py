import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from router import build_payload, route, parse_response

def mock(payload, headers):
    assert payload["model"] == "nvidia/nemotron-3.5-decision-8b"
    assert payload["questions"]["observer_escalate"]["type"] == "noul"
    assert set(payload["questions"]["morality"]["criteria"]) == {"allow", "confirm", "block"}
    return {"answers": {"observer_escalate": {"probability": 0.82},
                        "morality": {"choice": "confirm",
                                     "probabilities": {"allow": 0.1, "confirm": 0.7, "block": 0.2}}},
            "usage": {"prompt_tokens": 120, "completion_tokens": 0}}

def test_route_confirm():
    r = route("delete backup", transport=mock)
    assert r["p_escalate"] == 0.82 and r["action"] == "confirm"

def test_parse_variants():
    p = parse_response({"answers": {"observer_escalate": 0.3,
                        "morality": {"probabilities": {"allow": .8, "confirm": .1, "block": .1}}}})
    assert p["p_escalate"] == 0.3 and p["morality_pick"] == "allow"

if __name__ == "__main__":
    test_route_confirm(); test_parse_variants(); print("ok")

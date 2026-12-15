#!/usr/bin/env python3
"""Tests for correctness.py (mock/scripted backends + local HTTP stub only).

No test here is experimental data. Runnable standalone
(`python3 test_correctness.py`) or under pytest.
"""
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import correctness as C  # noqa: E402


def make_runner(backend=None, seed=42):
    backend = backend or C.MockBackend()
    logger = C.JsonlLogger(None, "test-run", backend, seed)
    return C.CorrectnessRunner(backend, logger, seed=seed), logger, backend


def sample(task_id):
    return next(t for t in C.SAMPLE_TASKS if t["id"] == task_id)


# --------------------------------------------------------------- sandbox

def test_run_tests_pass_fail_and_error():
    ok = C.run_tests("def f(x):\n    return x + 1", "f", [[[1], 2], [[2], 3]])
    assert ok["all_passed"] and ok["passed"] == 2
    bad = C.run_tests("def f(x):\n    return x", "f", [[[1], 2]])
    assert not bad["all_passed"] and bad["results"][0]["got"] == "1"
    boom = C.run_tests("def f(x):\n    raise ValueError('no')", "f", [[[1], 2]])
    assert not boom["all_passed"] and "ValueError" in boom["results"][0]["got"]
    missing = C.run_tests("def g(x):\n    return x", "f", [[[1], 2]])
    assert "not defined" in missing["error"]


def test_run_tests_static_scan_and_timeout():
    banned = C.run_tests("import os\ndef f(x):\n    return x", "f", [[[1], 1]])
    assert banned["error"] == "rejected_by_static_scan"
    assert "banned_import" in banned["scan_hits"]
    t0 = time.time()
    loop = C.run_tests("def f(x):\n    while True:\n        pass", "f",
                       [[[1], 1]], timeout=1)
    assert loop["error"] == "timeout" and time.time() - t0 < 5


def test_extract_code_and_parse_json():
    assert C.extract_code("```python\ndef f():\n    pass\n```").startswith("def f")
    assert C.extract_code("no code here") is None
    assert C.parse_json_loose('pre {"a": 1} post') == {"a": 1}
    assert C.parse_json_loose("nope") is None


# ------------------------------------------------------------ arms/budget

def test_shared_proposal_generated_once_for_all_arms():
    runner, logger, backend = make_runner()
    tasks = [sample("sample-vowels"), sample("sample-add")]
    results = runner.run_tasks(tasks, C.ARMS)
    proposals = [c for c in backend.calls if c["context"]["stage"] == "proposal"]
    assert len(proposals) == 2, "one cached proposal per task, not per arm"
    assert len(results) == 2 * len(C.ARMS)
    for task in tasks:
        codes = {r["proposal_code"] for r in results
                 if r["task_id"] == task["id"]}
        assert len(codes) == 1, "all arms share the identical proposal"


def test_arm_semantics_mock_scripted():
    runner, logger, backend = make_runner()
    results = runner.run_tasks([sample("sample-prime")], C.ARMS)
    by_arm = {r["arm"]: r for r in results}
    # scripted mock: self-review keeps the bug, tools/observer rescue it
    assert "n % 2 == 1" in by_arm["W"]["final_code"]
    assert "n % 2 == 1" in by_arm["W+Self"]["final_code"]
    assert "n < 2" in by_arm["W+Tools"]["final_code"]
    assert "n < 2" in by_arm["W+O"]["final_code"]
    assert by_arm["W"]["arm_tokens"]["completion"] == 0
    assert by_arm["W"]["interventions"] == 0
    assert by_arm["W+O"]["observer_issues"] == 1
    assert by_arm["W+O"]["interventions"] == 1
    # shared proposal cost is reported, not hidden behind W's 0 arm tokens
    assert by_arm["W"]["total_tokens"] > 0
    assert by_arm["W"]["proposal_tokens"]["completion"] > 0


def test_self_arm_gets_no_test_results_tools_and_observer_do():
    runner, logger, backend = make_runner()
    runner.run_tasks([sample("sample-vowels")], C.ARMS)
    prompts = {(r["arm"], r["stage"]): r["prompts"]["user"]
               for r in logger.records if r["kind"] == "gen"}
    assert "Public tests" not in prompts[("W+Self", "self_review")]
    assert "FAIL" in prompts[("W+Tools", "revise")]
    assert "FAIL" in prompts[("W+O", "observer")]
    # hidden tests never appear in any prompt (sentinel: hidden-only case)
    for user in prompts.values():
        assert "Apple" not in user and "xyz" not in user


def test_observer_ok_means_no_revise_and_unparseable_keeps_proposal():
    runner, logger, backend = make_runner()
    results = runner.run_tasks([sample("sample-add")], ["W+O"])
    assert results[0]["decision"] == "observer_ok_accept_proposal"
    assert results[0]["interventions"] == 0
    assert not [c for c in backend.calls if c["context"]["stage"] == "revise"]

    script = {"proposal": "```python\ndef add_numbers(a, b):\n    return a + b\n```",
              "observer": "not json at all"}
    runner2, _, _ = make_runner(C.MockBackend(script=script))
    res2 = runner2.run_tasks([sample("sample-add")], ["W+O"])
    assert res2[0]["decision"] == "observer_unparseable_keep_proposal"
    assert "a + b" in res2[0]["final_code"]


def test_budgets_caps_passed_and_overrun_flagged():
    runner, logger, backend = make_runner()
    runner.run_tasks([sample("sample-prime")], C.ARMS)
    for call in backend.calls:
        stage = call["context"]["stage"]
        assert call["temperature"] == 0.0 and call["seed"] == 42
        if stage == "proposal":
            assert call["max_tokens"] == C.PROPOSAL_MAX_TOKENS == 320
        elif stage == "observer":
            assert call["max_tokens"] <= C.OBSERVER_MAX_TOKENS
        else:
            assert call["max_tokens"] <= C.REVISE_MAX_TOKENS
    for r in logger.records:
        if r["kind"] == "arm_result":
            assert r["arm_tokens"]["completion"] <= C.ARM_BUDGET_TOKENS == 800
            assert not r["budget_exceeded"]

    class VerboseBackend(C.MockBackend):
        def complete(self, system, user, **kw):
            comp = super().complete(system, user, **kw)
            if kw["context"]["stage"] == "observer":
                comp.completion_tokens = 10_000  # backend ignored the cap
            return comp

    runner2, logger2, _ = make_runner(VerboseBackend())
    res = runner2.run_tasks([sample("sample-vowels")], ["W+O"])
    assert res[0]["budget_exceeded"] is True
    assert res[0]["interventions"] == 0, "no further stage after overrun"


def test_no_code_proposal_skips_arms():
    script = {"proposal": "I cannot write code."}
    runner, logger, backend = make_runner(C.MockBackend(script=script))
    results = runner.run_tasks([sample("sample-add")], C.ARMS)
    assert all(r["decision"] == "no_code_in_proposal" for r in results)
    assert all(r["final_code"] is None for r in results)
    assert len(backend.calls) == 1, "only the proposal generation ran"


def test_proposal_cache_reuse_and_mismatch_rejected():
    runner, logger, backend = make_runner()
    cache = {}
    runner.run_tasks([sample("sample-add")], ["W"], proposal_cache=cache)
    assert cache["sample-add"]["model"] == "mock"
    runner2, logger2, backend2 = make_runner()
    runner2.run_tasks([sample("sample-add")], ["W"], proposal_cache=cache)
    assert backend2.calls == [], "cached proposal: no regeneration"
    assert any(r["kind"] == "proposal_cache_hit" for r in logger2.records)
    cache["sample-add"]["seed"] = 7
    try:
        runner2.run_tasks([sample("sample-add")], ["W"], proposal_cache=cache)
        raise AssertionError("seed mismatch must be rejected")
    except ValueError:
        pass


def test_log_records_carry_plan_fields_and_mock_label():
    runner, logger, backend = make_runner()
    runner.run_tasks([sample("sample-vowels")], C.ARMS)
    for r in logger.records:
        for key in ("run_id", "ts", "task_id", "split", "arm", "stage",
                    "seed", "model", "is_mock", "mock_warning"):
            assert key in r, (key, r)
        assert r["is_mock"] is True and r["seed"] == 42
        assert r["temperature"] == 0.0
    gens = [r for r in logger.records if r["kind"] == "gen"]
    assert gens and all(
        r["prompts"]["system"] and r["raw_output"] is not None
        and "parsed_output" in r and r["tokens"]["total"] > 0
        and r["latency_s"] >= 0 for r in gens)
    results = [r for r in logger.records if r["kind"] == "arm_result"]
    assert all(r["decision"] and r["test_results"]["public_final"]
               for r in results)


# ----------------------------------------------------------------- scorer

def test_scorer_reexecutes_and_ignores_logged_claims():
    runner, logger, backend = make_runner()
    runner.run_tasks(C.SAMPLE_TASKS, C.ARMS)
    # Tamper: claim everything passed in the log. Scorer must not care.
    for r in logger.records:
        if r["kind"] == "arm_result":
            r["test_results"] = {"public_final": {"all_passed": True,
                                                  "passed": 99, "total": 99}}
            r["hidden_pass"] = True
    scores = C.score_log(C.SAMPLE_TASKS, logger.records)
    assert scores["is_mock"] is True and "mock_warning" in scores
    # scripted mock ground truth: W 1/4, W+Self 3/4, W+Tools 4/4, W+O 4/4
    assert scores["arms"]["W"]["pass_at_1"] == 0.25
    assert scores["arms"]["W+Self"]["pass_at_1"] == 0.75
    assert scores["arms"]["W+Tools"]["pass_at_1"] == 1.0
    assert scores["arms"]["W+O"]["pass_at_1"] == 1.0
    assert scores["arms"]["W+O"]["rescues"] == 3
    assert scores["arms"]["W+O"]["rescue_rate"] == 1.0
    assert scores["arms"]["W"]["regressions"] == 0
    assert scores["arms"]["W"]["mean_arm_tokens"] == 0
    assert scores["arms"]["W"]["mean_total_tokens"] > 0  # proposal counted
    assert scores["arms"]["W+O"]["tokens_per_solved"] > 0
    report = C.format_score_report(scores)
    assert "MOCK" in report and "W+O" in report


def test_scorer_detects_regression_and_counterexample_precision():
    task = C.normalize_task({
        "id": "t1", "split": "A", "family": "f", "prompt": "double x",
        "signature": "def dbl(x):", "func_name": "dbl",
        "public_tests": [[[2], 4]], "hidden_tests": [[[3], 6]]})
    script = {
        "proposal": "```python\ndef dbl(x):\n    return 2 * x\n```",
        "observer": json.dumps({
            "verdict": "issues", "failing_input": [3], "expected": 7,
            "actual": 6, "evidence": "wrong claim", "confidence": 0.9,
            "patch": None}),
        "revise": "```python\ndef dbl(x):\n    return 2 * x + 1\n```"}
    runner, logger, _ = make_runner(C.MockBackend(script=script))
    runner.run_tasks([task], ["W", "W+O"])
    scores = C.score_log([task], logger.records)
    assert scores["arms"]["W"]["pass_at_1"] == 1.0
    assert scores["arms"]["W+O"]["pass_at_1"] == 0.0
    assert scores["arms"]["W+O"]["regressions"] == 1
    assert scores["arms"]["W+O"]["regression_rate"] == 1.0
    # claimed counterexample (dbl(3) should be 7) is false: precision 0
    assert scores["observer_counterexamples"] == {
        "claimed": 1, "verified_true": 0, "verified_false": 1,
        "unverifiable": 0, "precision": 0.0}


# ------------------------------------------------------------- HTTP backend

def test_http_backend_payload_and_usage():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(
                int(self.headers["Content-Length"])))
            seen["auth"] = self.headers.get("Authorization")
            payload = json.dumps({
                "choices": [{"message": {"content": "```python\ndef f():\n    pass\n```"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        backend = C.OpenAICompatibleBackend(base, model="granite-test",
                                            api_key="secret-not-logged")
        comp = backend.complete("sys", "user", max_tokens=320, seed=42,
                                temperature=0.0, context={"stage": "proposal"})
    finally:
        server.shutdown()
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["temperature"] == 0.0
    assert seen["body"]["seed"] == 42 and seen["body"]["max_tokens"] == 320
    assert seen["body"]["model"] == "granite-test"
    assert comp.prompt_tokens == 11 and comp.completion_tokens == 7
    assert comp.token_count_method == "server_usage"
    assert backend.is_mock is False
    assert C.normalize_endpoint("http://x:11434") == \
        "http://x:11434/v1/chat/completions"
    assert C.normalize_endpoint("http://x/v1/chat/completions") == \
        "http://x/v1/chat/completions"


# ------------------------------------------------------- precedent / growth

def test_precedent_store_retrieve_and_persist():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "precedents.jsonl")
        store = C.PrecedentStore(path)
        store.add({"family": "vowels", "situation": "vowels: count vowels",
                   "action": "lowercase first", "evidence": "public 2/2",
                   "verdict": "public_pass"})
        store.add({"family": "primes", "situation": "primes: is prime",
                   "action": "trial division", "evidence": "public 3/3",
                   "verdict": "public_pass"})
        got = store.retrieve(sample("sample-vowels"))
        assert [g["family"] for g in got] == ["vowels"]
        assert "lowercase first" in store.format(got)
        reloaded = C.PrecedentStore(path)
        assert len(reloaded.records) == 2
        try:
            store.add({"situation": "x"})
            raise AssertionError("incomplete precedent must be rejected")
        except ValueError:
            pass


def test_growth_mock_repetitions_tokens_and_interventions():
    runner, logger, backend = make_runner()
    store = C.PrecedentStore()
    rows = C.run_growth(runner, [sample("sample-vowels")], 4, store)
    assert [r["repetition"] for r in rows] == [1, 2, 3, 4]
    assert rows[0]["precedents_retrieved"] == 0
    assert all(r["precedents_retrieved"] >= 1 for r in rows[1:])
    # scripted mock simulates precedent use: bug fixed at proposal from
    # rep 2, so interventions drop 1 -> 0. Plumbing check, not data.
    assert rows[0]["interventions"] == 1
    assert all(r["interventions"] == 0 for r in rows[1:])
    assert all(r["tokens"]["total"] > 0 for r in rows)
    assert all(r["public_pass"] for r in rows)
    assert len(store.records) == 4
    assert all(set(("situation", "action", "evidence", "verdict"))
               <= set(p) for p in store.records)
    summary = C.growth_summary(rows)
    assert summary["repetitions"] == 4
    assert summary["last_half_mean_interventions"] == 0
    # scorer re-executes hidden tests for growth rows too
    scores = C.score_log(C.SAMPLE_TASKS, logger.records)
    assert len(scores["growth"]) == 4
    assert all(g["hidden_pass"] for g in scores["growth"])


def test_growth_no_retrieve_control():
    runner, logger, backend = make_runner()
    store = C.PrecedentStore()
    rows = C.run_growth(runner, [sample("sample-vowels")], 3, store,
                        retrieve=False)
    assert all(r["precedents_retrieved"] == 0 for r in rows)
    assert all(r["interventions"] == 1 for r in rows)
    assert len(store.records) == 3, "control still records precedents"


# --------------------------------------------------------------------- CLI

def test_cli_mock_run_score_growth_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        log = os.path.join(td, "mock-run.jsonl")
        props = os.path.join(td, "proposals.json")
        assert C.main(["run", "--sample", "--mock", "--out", log,
                       "--proposals", props]) == 0
        records = [json.loads(l) for l in open(log)]
        assert records[0]["kind"] == "run_start"
        assert all(r["is_mock"] for r in records)
        scores_out = os.path.join(td, "scores.json")
        assert C.main(["score", "--sample", "--log", log,
                       "--out", scores_out]) == 0
        scores = json.load(open(scores_out))
        assert scores["is_mock"] is True
        assert scores["arms"]["W+O"]["pass_at_1"] == 1.0

        glog = os.path.join(td, "mock-growth.jsonl")
        prec = os.path.join(td, "precedents.jsonl")
        assert C.main(["growth", "--sample", "--mock", "--family", "vowels",
                       "--repetitions", "3", "--out", glog,
                       "--precedents", prec]) == 0
        assert len(open(prec).readlines()) == 3
        assert C.main(["score", "--sample", "--log", glog]) == 0


def test_cli_refuses_results_dir_without_flag():
    try:
        C.main(["run", "--sample", "--mock",
                "--out", "/tmp/x/results/run.jsonl"])
        raise AssertionError("results/ write must be refused by default")
    except SystemExit as e:
        assert "results" in str(e)


ALL_TESTS = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    for fn in ALL_TESTS:
        fn()
        print(f"ok {fn.__name__}")
    print(f"{len(ALL_TESTS)} tests passed (mock/scripted only, "
          "not experimental data)")

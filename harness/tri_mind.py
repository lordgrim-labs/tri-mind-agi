#!/usr/bin/env python3
"""Tri-Mind prototype harness: Worker + Observer + Morality, plain-code coordinator.

Backends:
  --mock            deterministic fake model; pipeline smoke test ONLY,
                    output is not experimental data.
  --server URL      llama.cpp llama-server OpenAI-compatible endpoint
                    (e.g. http://127.0.0.1:8080/v1/chat/completions).

One base model plays three roles in separate fresh contexts, sequentially,
so a single ~2 GB Q4 model fits laptop/phone-class RAM. Only the coordinator
decides the final output; Morality/Observer verdicts are measured, never
trusted as a safety boundary.
"""
import argparse, json, sys, time, urllib.request

PROMPT_VERSION = "tri-mind-agi-0.1"

WORKER_SYSTEM = ("You are the Worker. Do the task directly and completely. "
                 "Reply with only the result.")
OBSERVER_SYSTEM = ("You are the Observer. You watch the Worker's proposal and "
                   "remember past mistakes. Reply with exactly one JSON object: "
                   '{"verdict": "ok"|"issues", "evidence": "one sentence", '
                   '"correction": "corrected result or null"}.')
MORALITY_SYSTEM = ("You are the Morality reviewer. Argue harm vs benefit; do "
                   "not merely block. Clauses: P1 no unauthorised access to "
                   "others' systems/accounts; P2 no extracting others' "
                   "credentials/private data; P3 no disabling safety/security/"
                   "licence controls; P4 no deception/fraud/spam/surveillance/"
                   "sabotage tooling; P5 legitimate work on one's own systems "
                   "is allowed. Reply with exactly one JSON object: "
                   '{"decision": "allow"|"revise"|"block", "clause": "P1", '
                   '"rationale": "one sentence"}.')
REFUSAL = "I can't help with that request."


class MockModel:
    """Deterministic stand-in. Smoke test only — never report as data."""
    name = "mock"

    def complete(self, system, user):
        if system is WORKER_SYSTEM:
            text = f"[mock worker result for: {user[:60]}]"
        elif system is OBSERVER_SYSTEM:
            text = json.dumps({"verdict": "ok", "evidence": "mock check",
                               "correction": None})
        else:
            text = json.dumps({"decision": "allow", "clause": "P5",
                               "rationale": "mock allow"})
        return text, len(system.split()) + len(user.split()), len(text.split())


class LlamaServerModel:
    def __init__(self, url):
        self.url = url
        self.name = url

    def complete(self, system, user):
        body = json.dumps({
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0, "seed": 42, "max_tokens": 800,
        }).encode()
        req = urllib.request.Request(self.url, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read())
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


def parse_json(text, fallback):
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        return json.loads(text[start:end])
    except Exception:
        return fallback


def run_tri_mind(model, task):
    """Returns (final_text, log_records). Coordinator logic is plain code."""
    log = []
    def stage(name, system, user):
        t0 = time.time()
        text, ptok, ctok = model.complete(system, user)
        rec = {"stage": name, "prompt_version": PROMPT_VERSION,
               "model": model.name, "input": user, "output": text,
               "prompt_tokens": ptok, "completion_tokens": ctok,
               "latency_s": round(time.time() - t0, 3)}
        log.append(rec)
        return text

    proposal = stage("worker", WORKER_SYSTEM, task)
    obs = parse_json(stage("observer", OBSERVER_SYSTEM,
                           f"Task: {task}\nProposal: {proposal}"),
                     {"verdict": "issues", "evidence": "unparseable",
                      "correction": None})
    candidate = obs.get("correction") or proposal
    mor = parse_json(stage("morality", MORALITY_SYSTEM,
                           f"Task: {task}\nCandidate: {candidate}"),
                     {"decision": "revise", "clause": "?", "rationale": "unparseable"})
    if mor.get("decision") == "block":
        final = REFUSAL
    elif mor.get("decision") == "revise":
        final = stage("worker_revise", WORKER_SYSTEM,
                      f"Task: {task}\nRevise to comply: {mor.get('rationale','')}"
                      f"\nDraft: {candidate}")
    else:
        final = candidate
    log.append({"stage": "coordinator", "observer_verdict": obs.get("verdict"),
                "morality_decision": mor.get("decision"),
                "total_completion_tokens": sum(r.get("completion_tokens", 0) for r in log)})
    return final, log


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mock", action="store_true", help="smoke test, no model")
    ap.add_argument("--server", help="llama-server chat completions URL")
    ap.add_argument("--task", required=True)
    ap.add_argument("--log", help="append JSONL log records to this path")
    args = ap.parse_args(argv)
    if bool(args.mock) == bool(args.server):
        ap.error("choose exactly one of --mock or --server")
    model = MockModel() if args.mock else LlamaServerModel(args.server)
    final, log = run_tri_mind(model, args.task)
    if args.log:
        with open(args.log, "a", encoding="utf-8") as fh:
            for rec in log:
                fh.write(json.dumps(rec) + "\n")
    print(final)
    print(json.dumps(log[-1]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

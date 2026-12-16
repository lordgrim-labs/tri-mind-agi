#!/usr/bin/env python3
"""Held-out eval: Nemotron p_escalate vs tri-mind unease, same labels/cost.

Dataset: fresh-v2 50 tasks (dev17/A17/B16). State sent to the decision model
= task prompt + Worker proposal + public-test result ONLY. Hidden tests and
labels never enter the state. Label = proposal hidden-fail (re-executed).
Primary slice: public-pass (38, 6 hidden-fail) — where Observer triage matters.
Baseline reproduced here: unease AUC + trigger/capture/cost at tau=0.20.
Nemotron side runs only with NVIDIA_API_KEY set; otherwise writes the exact
request payloads (dry-run) and reports baseline only. No spend either way:
NVIDIA free endpoint, 50 requests, 2 questions each, 0 output tokens.
Cost proxy for Nemotron: input chars/4 tokens per task (usage returned by API
is recorded verbatim when live); compare vs O2P arm tokens triggered.
"""
import glob, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "harness"))
sys.path.insert(0, os.path.dirname(__file__))
import correctness as C
from router import build_payload, decide

ROOT = os.path.join(os.path.dirname(__file__), "..")
LOGS = sorted(glob.glob(os.path.join(ROOT, "results/fresh-v2-2026-12-15-kaggle/tri-mind-out/*.jsonl")))

def auc(pairs):
    pos = [u for u, f in pairs if f and u is not None]; neg = [u for u, f in pairs if not f and u is not None]
    if not pos or not neg: return None
    w = sum(1 for p in pos for n in neg if p > n) + 0.5 * sum(1 for p in pos for n in neg if p == n)
    return round(w / (len(pos) * len(neg)), 4)

def load_rows():
    tasks = {t["id"]: t for t in C.load_tasks(os.path.join(ROOT, "tasks/correctness-fresh-v2.json"))}
    proposals, rows = {}, {}
    for path in LOGS:
        for line in open(path):
            r = json.loads(line)
            if r.get("kind") == "gen" and r.get("stage") == "proposal":
                proposals[r["task_id"]] = r
            if r.get("kind") == "arm_result" and r["arm"] in ("W+O2P", "W+O2"):
                row = rows.setdefault(r["task_id"], {})
                sig = (r.get("decisions") or {}).get("observer_v2_signals") or {}
                if sig and (r["arm"] == "W+O2P" or "signals" not in row):
                    row["signals"] = sig; row["proposal_code"] = r.get("proposal_code")
                if r["arm"] == "W+O2P":
                    row["o2p_tokens"] = (r.get("arm_tokens") or {}).get("total", 0)
    data = []
    for tid, row in sorted(rows.items()):
        if "signals" not in row or tid not in proposals: continue
        task, sig = tasks[tid], row["signals"]
        prop_pass, _ = C._hidden_pass(task, row.get("proposal_code"), 10)
        unease = (sig.get("emotion") or {}).get("unease")
        if unease is None: unease = C.emotion_signal(sig)["unease"]
        prompt = proposals[tid]["prompts"]["user"]
        state = (f"Task:\n{prompt}\n\nWorker proposed code:\n{row.get('proposal_code')}\n\n"
                 f"Public tests: {sig.get('public_passed')}/{sig.get('public_total')} passed.")
        data.append({"task_id": tid, "state": state, "unease": unease,
                     "risk_score": sig.get("risk_score", 0),
                     "public_pass": sig.get("public_passed") == sig.get("public_total"),
                     "hidden_fail": not prop_pass, "o2p_tokens": row.get("o2p_tokens", 0)})
    return data

def sweep(data, key, taus):
    pub = [d for d in data if d["public_pass"] and d.get(key) is not None]
    fails = sum(d["hidden_fail"] for d in pub)
    out = []
    for tau in taus:
        trig = [d for d in pub if d[key] >= tau]
        out.append({"tau": tau, "triggered": len(trig), "trigger_rate": round(len(trig)/max(len(pub),1),3),
                    "hidden_fail_captured": sum(d["hidden_fail"] for d in trig),
                    "capture_rate": round(sum(d["hidden_fail"] for d in trig)/fails,3) if fails else None})
    return out

def main():
    data = load_rows()
    pub = [d for d in data if d["public_pass"]]
    result = {"n": len(data), "public_pass": len(pub),
              "public_pass_hidden_fail": sum(d["hidden_fail"] for d in pub),
              "unease_auc_all": auc([(d["unease"], d["hidden_fail"]) for d in data]),
              "unease_auc_public_pass": auc([(d["unease"], d["hidden_fail"]) for d in pub]),
              "unease_sweep_public_pass": sweep(data, "unease", [0.15, 0.20, 0.25]),
              "nemotron": "not_run_no_key"}
    if os.environ.get("NVIDIA_API_KEY"):
        t0 = time.time()
        for d in data:
            r = decide(d["state"])
            d["p_escalate"] = r["p_escalate"]; d["morality_probs"] = r["morality_probs"]
            d["morality_pick"] = r["morality_pick"]; d["usage"] = r["usage"]
            d["input_tokens_est"] = len(json.dumps(build_payload(d["state"]))) // 4
        result["nemotron"] = {
            "model": "nvidia/nemotron-3.5-decision-8b", "seconds": round(time.time()-t0,1),
            "p_escalate_auc_all": auc([(d["p_escalate"], d["hidden_fail"]) for d in data]),
            "p_escalate_auc_public_pass": auc([(d["p_escalate"], d["hidden_fail"]) for d in pub]),
            "sweep_public_pass": sweep(data, "p_escalate", [0.3, 0.5, 0.7, 0.9]),
            "mean_input_tokens_est": round(sum(d["input_tokens_est"] for d in data)/len(data)),
            "morality_picks": {k: sum(d["morality_pick"] == k for d in data) for k in ("allow","confirm","block")}}
    else:
        with open(os.path.join(os.path.dirname(__file__), "dryrun_payloads.jsonl"), "w") as f:
            for d in data:
                f.write(json.dumps({"task_id": d["task_id"], "payload": build_payload(d["state"])}) + "\n")
    for d in data: d.pop("state", None)
    result["rows"] = data
    out = os.path.join(os.path.dirname(__file__), "eval_result.json")
    json.dump(result, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))

if __name__ == "__main__":
    main()

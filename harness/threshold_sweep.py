#!/usr/bin/env python3
"""Balance threshold sweep: Observer trigger + Morality flag thresholds.

Reads fresh-run JSONL logs + tasks, re-executes hidden tests on proposals
(never trusts logged claims), sweeps risk/unease thresholds on public-pass
tasks. See results/BALANCE-EXPERIMENT-DESIGN-2026-12-15.md.
Usage: python3 harness/threshold_sweep.py tasks/correctness-fresh-v2.json results/<run>/tri-mind-out/*.jsonl
"""
import glob, json, statistics, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import correctness as C

def auc(pairs):
    pos=[u for u,f in pairs if f]; neg=[u for u,f in pairs if not f]
    if not pos or not neg: return None
    wins=sum(1 for p in pos for n in neg if p>n)+0.5*sum(1 for p in pos for n in neg if p==n)
    return round(wins/(len(pos)*len(neg)),4)

def main():
    tasks={t["id"]:t for t in C.load_tasks(sys.argv[1])}
    records=[]
    for pat in sys.argv[2:]:
        for path in sorted(glob.glob(pat)):
            records += [json.loads(l) for l in open(path) if l.strip()]
    # per task: signals/unease from W+O2P (fallback W+O2), proposal, arm tokens, rescue
    rows={}
    for r in records:
        if r.get("kind")!="arm_result": continue
        tid=r["task_id"]; row=rows.setdefault(tid,{})
        if r["arm"] in ("W+O2P","W+O2"):
            sig=(r.get("decisions") or {}).get("observer_v2_signals") or {}
            if sig and (r["arm"]=="W+O2P" or "signals" not in row):
                row["signals"]=sig; row["proposal_code"]=r.get("proposal_code")
            if r["arm"]=="W+O2P":
                row["o2p_tokens"]=(r.get("arm_tokens") or {}).get("total",0)
                row["o2p_final"]=r.get("final_code"); row["o2p_decision"]=r.get("decision")
    data=[]
    for tid,row in sorted(rows.items()):
        if "signals" not in row: continue
        task=tasks[tid]; sig=row["signals"]
        prop_pass,_=C._hidden_pass(task,row.get("proposal_code"),10)
        final_pass,_=C._hidden_pass(task,row.get("o2p_final"),10) if row.get("o2p_final") else (prop_pass,None)
        unease=(sig.get("emotion") or {}).get("unease")
        if unease is None: unease=C.emotion_signal(sig)["unease"]
        data.append({"task_id":tid,"route":sig.get("route"),
            "public_pass":sig.get("public_passed")==sig.get("public_total"),
            "risk_score":sig.get("risk_score",0),"unease":unease,
            "probe_anomaly":bool(sig.get("probe_anomaly")),
            "proposal_hidden_pass":prop_pass,"hidden_fail":not prop_pass,
            "o2p_rescue":bool(final_pass and not prop_pass),
            "o2p_tokens":row.get("o2p_tokens",0),"decision":row.get("o2p_decision")})
    pub=[d for d in data if d["public_pass"]]
    triggered=[d for d in pub if d["route"]=="observer_adversarial"]
    med=statistics.median([d["o2p_tokens"] for d in triggered]) if triggered else 0
    out={"n_tasks":len(data),"public_pass":len(pub),
         "public_pass_hidden_fail":sum(d["hidden_fail"] for d in pub),
         "unease_auc_all":auc([(d["unease"],d["hidden_fail"]) for d in data]),
         "unease_auc_public_pass":auc([(d["unease"],d["hidden_fail"]) for d in pub]),
         "median_triggered_o2p_arm_tokens":med,"rows":data,"sweeps":{}}
    def sweep(key,taus):
        res=[]
        for tau in taus:
            trig=[d for d in pub if d[key]>=tau or d["probe_anomaly"]]
            fails=[d for d in pub if d["hidden_fail"]]
            cap=sum(d["hidden_fail"] for d in trig)
            est_tokens=sum(d["o2p_tokens"] if d["route"]=="observer_adversarial" else med
                           for d in trig)/max(len(pub),1)
            res.append({"tau":tau,"triggered":len(trig),
                "trigger_rate":round(len(trig)/max(len(pub),1),4),
                "hidden_fail_captured":cap,
                "capture_rate":round(cap/len(fails),4) if fails else None,
                "false_triggers":sum(not d["hidden_fail"] for d in trig),
                "observed_rescues_retained":sum(d["o2p_rescue"] for d in trig),
                "est_mean_arm_tokens_per_public_pass_task":round(est_tokens,1)})
        return res
    out["sweeps"]["risk_score"]=sweep("risk_score",[3,4,5,6,7,8])
    out["sweeps"]["unease_observer"]=sweep("unease",[0.15,0.20,0.25,0.35,0.45,0.60])
    out["sweeps"]["unease_morality_flag"]=[
        {"tau":tau,"flagged":sum(d["unease"]>tau for d in data),
         "flagged_hidden_fail":sum(d["unease"]>tau and d["hidden_fail"] for d in data)}
        for tau in (0.5,0.6,0.7,0.8)]
    print(json.dumps(out,indent=1))

if __name__=="__main__":
    main()

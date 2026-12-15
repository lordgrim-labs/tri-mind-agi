"""Essence memory: distill essence, discard dross. Bounded, portable JSONL."""
import json, time, hashlib
from pathlib import Path
class EssenceMemory:
    def __init__(self, path="essence_memory.jsonl", max_entries=2000):
        self.path=Path(path); self.max_entries=max_entries
    def add(self, situation, action, outcome, unease, verdict, lesson):
        e={"t":time.time(),"situation":situation[:300],"action":action[:300],"outcome":outcome[:300],
           "unease":round(float(unease),3),"verdict":verdict,"lesson":lesson[:300]}
        e["id"]=hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest()[:12]
        entries=self.all()
        if any(x["id"]==e["id"] for x in entries): return e
        entries.append(e)
        # selective forgetting: keep high-unease / recent / diverse lessons, bounded size
        entries=sorted(entries,key=lambda x:(abs(x["unease"]-0.5),x["t"]))[-self.max_entries:]
        self.path.write_text("\n".join(json.dumps(x) for x in entries)+"\n")
        return e
    def all(self):
        if not self.path.exists(): return []
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]
    def precedents(self, query, k=5):
        q=set(query.lower().split())
        scored=sorted(self.all(),key=lambda x:-len(q & set((x["situation"]+" "+x["lesson"]).lower().split())))
        return scored[:k]

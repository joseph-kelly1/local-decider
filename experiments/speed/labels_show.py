"""The same texts with Gemma's and with Opus's labels: the small model on people's labels, one number per seed."""
import json
from collections import defaultdict
from pathlib import Path
T = defaultdict(list)
for l in open(Path(__file__).parent / "data/fast.jsonl"):
    r = json.loads(l)
    if r.get("below") == 12 and r["epochs"] == 4: T[r["set"]].append(r["exam"])
for s in [s for s in T if "+" not in s]: print(f"{s:16} Gemma {T[s]}   Opus {T.get(s + '+opus')}")

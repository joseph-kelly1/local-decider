"""The training recipes side by side: right on people's labels, and seconds."""
import json
from collections import defaultdict
from pathlib import Path
T, S = defaultdict(lambda: defaultdict(list)), ["commands", "spam", "bank", "comments", "asks", "complaints"]
for l in open(Path(__file__).parent / "data/fast.jsonl"):
    r = json.loads(l)
    if r.get("room", 0) == 4096 or r["set"] not in S: T[",".join(f"{a}={r[a]}" for a in ("batch", "epochs", "rate", "most_options", "below", "model") if a in r) or "the app's recipe"][r["set"]].append((r["exam"], r["train_s"]))
print(f"{'':58}" + "".join(f"{s:>22}" for s in S))
for k, v in T.items(): print(f"{k:58}" + "".join(f"{' '.join(str(x[0]) for x in v[s]):>14} {sum(x[1] for x in v[s]) / max(1, len(v[s])):5.0f} s" for s in S))

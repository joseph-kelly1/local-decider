"""The training tests side by side, right on people's answers (average of the 3 rounds). python3 table.py <file> ..."""
import json, sys
from collections import defaultdict
T = defaultdict(dict); skip = {"set", "exam", "average", "own", "before_own", "n", "load_s", "cut", "blend", "last"}
for f in sys.argv[1:]:
    for l in open(f):
        if not l.startswith("{"): continue
        r = json.loads(l); t, way = r["set"].split("-", 1); T[way + "".join(f" {k}={r[k]}" for k in ("rows", "epochs", "keep", "rate", "batch", "seed", "most_options") if k in r)][t] = r["average"]
        if way == "base" and "rows" not in r and "epochs" not in r: T["(untrained own)"][t] = r["before_own"]
names = sorted({t for x in T.values() for t in x}); print(f"{'':34}" + "".join(f"{n[:9]:>10}" for n in names) + "   average  (all but cricket)")
for w, x in T.items(): v = list(x.values()); six = [y for t, y in x.items() if t != "cricket"]; print(f"{w[:33]:34}" + "".join(f"{x.get(n, ''):>10}" for n in names) + (f"{sum(v) / len(v):10.1f}" if len(v) == len(names) else " " * 10) + f"{sum(six) / max(1, len(six)):10.1f} ({len(six)})")

"""Full runs of the app on question types (../speed/app.py asks ..., with and without a check of the searched texts that is no longer in the app), scored on the corrected exam: the share right in all and for each answer. python3 asksfull.py <start of the names> ..."""
import json, sys
from collections import Counter, defaultdict
from fair import EX, JUDGE, read_json
P, J = EX / "speed/data/home" / "projects", JUDGE["asks"]
for start in sys.argv[1:]:
    for d in sorted(P.glob(f"{start}*")):
        if not (d / "people.json").exists(): continue
        rows = [json.loads(x) for x in open(d / "people.jsonl")]; said = [max(s := next(iter(g.values())), key=s.get) for g in read_json(d / "people.json")["rows"]]; ok = defaultdict(list)
        for x, a in zip(rows, said):
            t, T = next(iter(x["questions"].values()))["answer"], x["text"]; low = {str(f).lower() for f in (J[T]["fine"] if T in J else [t])}
            if low: ok[t.lower()].append(a.lower() in low)
        every = [y for v in ok.values() for y in v]; pr = [json.loads(x) for x in open(d / "practice.rows.jsonl")]; t = json.load(open(d / "task.json"))["questions"][0]
        print(f"{d.name:16} {100 * sum(every) / len(every):.1f}", {k: round(100 * sum(v) / len(v)) for k, v in ok.items()}, "found:", dict(Counter(next(iter(r["answers"].values())) for r in pr if "source" in r)), "|", next((o["meaning"] for o in t["options"] if o["name"].lower() == "thing"), "")[:70])

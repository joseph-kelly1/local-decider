"""Scores of the trained models (data/said.jsonl) on the corrected exams: a disputed text counts as right with every answer the judge accepts, and is left out if it fits nothing.
The tags' own score is beside it. python3 fair.py [only sets with this in their name ...]"""
import json, sys
from collections import defaultdict
from pathlib import Path
from judge import HERE, EX, read_json
JUDGE = {f.stem.split(".")[1]: read_json(f) for f in (HERE / "data").glob("judge.*.json")}
def score(name, texts, tags, said):
    j = JUDGE.get(name, {}); use = [(t, g, a) for t, g, a in zip(texts, tags, said) if t not in j or j[t]["fine"]]
    return 100 * sum(a in (j[t]["fine"] if t in j else [g]) for t, g, a in use) / len(use)
if __name__ == "__main__":
    T, O = defaultdict(dict), defaultdict(dict)
    for name in JUDGE:
        f = EX / "niche/data/home" / "projects" / f"{name}-base-1/answers.json"
        if f.exists():
            r = read_json(f)
            for who in ("people", "teacher", "small"): a = ([x["text"] for x in r], [x["people"] for x in r], [x[who] for x in r]); T[f"({who})"][name] = score(name, *a); O[f"({who})"][name] = 100 * sum(x == y for x, y in zip(a[1], a[2])) / len(r)
    for l in open(HERE / "data/said.jsonl") if (HERE / "data/said.jsonl").exists() else []:
        r = json.loads(l); name, way = r["set"].split("-", 1)
        if sys.argv[1:] and not any(x in way for x in sys.argv[1:]): continue
        rows = [json.loads(x) for x in open(HERE / r["exam"])]; tags = [next(iter(x["questions"].values()))["answer"] for x in rows]; w = way + "".join(f" {k}={v}" for k, v in r.items() if k in ("seed", "epochs", "keep", "rate", "batch", "folds"))
        T[w][name] = score(name, [x["text"] for x in rows], tags, r["said"]); O[w][name] = 100 * sum(a == b for a, b in zip(tags, r["said"])) / len(tags)
    names = sorted({n for x in T.values() for n in x}); mean = lambda x: sum(x.values()) / len(x)
    print(f"{'right on the corrected exam':40}" + "".join(f"{n[:9]:>10}" for n in names) + "   average   (by the tags)")
    for w, x in T.items(): print(f"{w[:39]:40}" + "".join(f"{x[n]:10.1f}" if n in x else " " * 10 for n in names) + f"{mean(x):10.1f} ({len(x)})   {mean(O[w]):.1f}")

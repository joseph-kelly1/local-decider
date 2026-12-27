"""What if several trained models vote? From the answers in data/said.jsonl, on the corrected exams. python3 together.py [way,way,way ...] (each argument is one group)"""
import itertools, json, sys
from collections import Counter, defaultdict
from fair import HERE, score
S = defaultdict(dict)
for l in open(HERE / "data/said.jsonl"):
    r = json.loads(l); n, w = r["set"].split("-", 1); S[w + (f"/{r['seed']}" if r["seed"] != 1 else "")][n] = r
def exam(n):
    f = next(HERE / r[n]["exam"] for r in S.values() if n in r); rows = [json.loads(x) for x in open(f)]; return [x["text"] for x in rows], [next(iter(x["questions"].values()))["answer"] for x in rows]
E = {n: exam(n) for n in {n for r in S.values() for n in r}}
def right(ways, n): return score(n, *E[n], [Counter(a).most_common(1)[0][0] for a in zip(*(S[w][n]["said"] for w in ways))])
if __name__ == "__main__":
    for g in [a.split(",") for a in sys.argv[1:]] or [["r2own", "r2random", "r2hard", "r2half", "r2fresh", "r2clean"]]:
        names = sorted(n for n in E if all(n in S[w] for w in g)); print(f"{len(g)} models: {', '.join(g)}\n{'':22}" + "".join(f"{n[:9]:>10}" for n in names) + "   average")
        def line(what, f): v = [f(n) for n in names]; print(f"{what:22}" + "".join(f"{x:10.1f}" for x in v) + f"{sum(v) / len(v):10.1f}")
        line("one alone, average", lambda n: sum(right([w], n) for w in g) / len(g))
        for k in (3, 5):
            if k < len(g): line(f"{k} vote, average", lambda n: sum(right(c, n) for c in itertools.combinations(g, k)) / len(list(itertools.combinations(g, k))))
        line("all vote", lambda n: right(g, n))

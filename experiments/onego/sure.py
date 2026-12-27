"""Is one way really better than another? The same texts, both ways, on the corrected exams: the difference and its 95% range. python3 sure.py <way> <way> [<way> <way> ...]"""
import random, sys
from fair import JUDGE
from together import S, E
def ok(w, n):
    j = JUDGE.get(n, {}); return [None if t in j and not j[t]["fine"] else a in (j[t]["fine"] if t in j else [g]) for t, g, a in zip(*E[n], S[w][n]["said"])]
for a, b in zip(sys.argv[1::2], sys.argv[2::2]):
    names = [n for n in E if n in S[a] and n in S[b]]; D = {n: [y - x for x, y in zip(ok(a, n), ok(b, n)) if x is not None] for n in names}; mean = lambda d: 100 * sum(sum(v) / len(v) for v in d.values()) / len(d); rng = random.Random(1)
    many = sorted(mean({n: rng.choices(v, k=len(v)) for n, v in D.items()}) for _ in range(1500)); print(f"{b} against {a}: {mean(D):+.1f} ({many[37]:+.1f} to {many[1462]:+.1f}), {len(names)} subjects, better on {sum(sum(v) > 0 for v in D.values())}, worse on {sum(sum(v) < 0 for v in D.values())}")

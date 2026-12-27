"""Counts the votes of data/labels*.jsonl: every way alone, and ways together, on the texts they share. python3 votes.py [least number of sets]"""
import json, sys, glob
from collections import defaultdict
from pathlib import Path
D = Path(__file__).resolve().parent / "data"; T = defaultdict(dict); P = {}
for l in open(D / "labels.jsonl"):
    r = json.loads(l); who = r["teacher"].split(":")[1][:7] + " " + r["way"]; T[who][r["set"]] = list(zip(r["said"], [s or {a: 1.} for s, a in zip(r["shares"], r["said"])]))
    if len(r["people"]) > len(P.get(r["set"], [])): P[r["set"]] = r["people"]
def vote(ways, s, n):
    out = []
    for i in range(n):
        c = defaultdict(float)
        for w in ways:
            for a, x in T[w][s][i][1].items(): c[a] += x
        out.append(max(c, key=c.get))
    return out
def show(groups):
    sets = [s for s in P if all(s in T[w] for g in groups for w in g)]; n = {s: min(len(T[w][s]) for g in groups for w in g) for s in sets}
    print(f"\n{'':40}" + "".join(f"{s[:9]:>10}" for s in sets) + "   average", n)
    for g in groups: v = [100 * sum(a == b for a, b in zip(vote(g, s, n[s]), P[s])) / n[s] for s in sets]; print(f"{' + '.join(g)[:39]:40}" + "".join(f"{x:10.1f}" for x in v) + f"{sum(v) / max(1, len(v)):10.1f}")
if __name__ == "__main__":
    L = [w for w in T if "lines" in w]; ways = list(T)
    show([[w] for w in ways if len(T[w]) >= 8] + [[w for w in L if len(T[w]) >= 8]])
    for w in ways:
        if w not in L: show([[L[0]], [w], [L[0], w]])

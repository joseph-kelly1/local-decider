"""The full runs on the KEPT subjects, two for each size, on the corrected exams: the averages, and the difference with its 95% range (texts drawn again, averaged over the two runs)."""
import random
from fair import EX, JUDGE, read_json
P, K = EX / "niche/data/home" / "projects", ("dnd", "bikes", "brewing", "photo", "garden", "outdoors")
def ok(n, run): j = JUDGE[n]; return {r["text"]: r["small"] in (j[r["text"]]["fine"] if r["text"] in j else [r["people"]]) for r in read_json(P / f"{n}-{run}/answers.json") if r["text"] not in j or j[r["text"]]["fine"]}
R = {n: {run: ok(n, run) for run in ("kept-before-1", "kept-after-1", "kept-after-2", "kept-900-1", "kept-900-2")} for n in K}
def mean(runs): return {n: 100 * sum(sum(R[n][r].values()) / len(R[n][r]) for r in runs) / len(runs) for n in K}
for name, runs in (("main, 450, one run", ["kept-before-1"]), ("450", ["kept-after-1", "kept-after-2"]), ("900", ["kept-900-1", "kept-900-2"])): m = mean(runs); print(f"{name:20}" + "".join(f"{n[:8]} {x:.1f}  " for n, x in m.items()) + f"average {sum(m.values()) / 6:.1f}", [round(sum(mean([r]).values()) / 6, 1) for r in runs])
def against(a, b):
    D = {n: [sum(R[n][r][t] for r in b) / len(b) - sum(R[n][r][t] for r in a) / len(a) for t in R[n][a[0]]] for n in K}; m = lambda d: 100 * sum(sum(v) / len(v) for v in d.values()) / 6; rng = random.Random(1); many = sorted(m({n: rng.choices(v, k=len(v)) for n, v in D.items()}) for _ in range(2000)); return f"{m(D):+.1f} ({many[50]:+.1f} to {many[1949]:+.1f})"
print("900 against 450:", against(["kept-after-1", "kept-after-2"], ["kept-900-1", "kept-900-2"])); print("900 against main:", against(["kept-before-1"], ["kept-900-1", "kept-900-2"]))

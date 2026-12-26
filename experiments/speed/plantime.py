"""How long does each part of planning and searching take with this teacher? python3 plantime.py <teacher> <sentence>"""
import sys, time
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
from local_decider import find, plan, teacher
T = teacher.connect(sys.argv[1]); s = sys.argv[2]; log = lambda x: None; t0 = time.time(); last = [t0]
def lap(w): n = time.time(); print(f"{n - last[0]:6.1f} s  {w}", flush=True); last[0] = n
d = plan.draft(T, s, 1, log); lap("draft"); _, task = plan.review(T, s, d, 2, log); lap("review"); q = task["questions"][0]; plan.describe(T, s, task, q, 3, log); lap("describe"); plan.variety(T, s, task, 4, log); lap("variety"); task["sentence"] = s
w = find.terms(T, task, s, 5, log); lap("search words"); f = find.search(w); lap(f"search: {len(f)}"); f = find.shortlist(T, task, f, False, 6, log); lap("shortlist")
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(12) as p: some = list(p.map(lambda x: find.sample(x["id"]), f)); lap("samples"); v = list(p.map(lambda i: some[i] and find.judge(T, task, f[i], some[i]["rows"], False, 10 + i, log), range(len(f)))); lap(f"judge all {len(f)} at once, kept {sum(map(bool, v))}")
print("total", round(time.time() - t0, 1))

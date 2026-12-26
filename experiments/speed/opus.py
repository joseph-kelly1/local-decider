"""How fast does an account write? python3 opus.py <teacher> <requests at once> <texts per request> <requests>"""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; EX = HERE.parent; sys.path[:0] = [str(EX.parent)]
from local_decider import examples, teacher
from local_decider.store import read_json, read_lines
name, n, examples.WRITE_BATCH, many = sys.argv[1], *map(int, sys.argv[2:5]); teacher.MOST_AT_ONCE = n
P = EX / "rules/data/home" / "projects/asks-by-gemma-1"; task, sit = read_json(P / "task.json"), read_lines(P / "situations.jsonl")
T = teacher.connect(name); T.at_once = n; bad, each = [], []; t = time.time()
def one(b): s = time.time(); x = examples.write_batch(T, task, examples.specs(task, sit, "practice", b, 77), 77 + b, bad.append); each.append(round(time.time() - s, 1)); return x
got = [x for _, x in teacher.ahead(T, one, range(many), lambda: n)]; s = time.time() - t
print(json.dumps({"teacher": name, "at_once": n, "per_request": examples.WRITE_BATCH, "texts": sum(map(len, got)), "seconds": round(s, 1), "texts_s": round(sum(map(len, got)) / s, 1), "each": sorted(each), "bad": bad[:3]})); print(got[0][:4])

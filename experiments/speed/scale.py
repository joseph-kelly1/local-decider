"""How many tokens a second does the teacher write with this many requests at once? python3 scale.py <address> <requests at once> <context of each> [texts per request]"""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; EX = HERE.parent; sys.path[:0] = [str(EX.parent)]
from local_decider import examples, teacher
import os
if os.environ.get("NUM_BATCH"):      # how many tokens the server reads at once
    plain = teacher._call
    def _call(url, path, body=None, timeout=900):
        if body and "options" in body: body["options"] |= {"num_batch": int(os.environ["NUM_BATCH"]), "draft_num_predict": 0}
        return plain(url, path, body, timeout)
    teacher._call = _call
from local_decider.store import read_json, read_lines
url, n, ctx = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); teacher.CONTEXT = ctx; teacher.MOST_AT_ONCE = n
if sys.argv[4:]: examples.WRITE_BATCH = int(sys.argv[4])
P = EX / "rules/data/home" / "projects/asks-by-gemma-1"; task, sit = read_json(P / "task.json"), read_lines(P / "situations.jsonl")
T = teacher.Ollama(sys.argv[5] if sys.argv[5:] else "gemma4:26b-a4b", url); T.at_once, T.waited = n, True; t = time.time()
T.ask("Say hi.", {"type": "object", "properties": {"a": {"type": "string", "maxLength": 9}}, "required": ["a"]}); load = time.time() - t
bad = []; T.tokens = 0; many = max(n, 160 // examples.WRITE_BATCH); t = time.time()
got = [x for _, x in teacher.ahead(T, lambda b: examples.write_batch(T, task, examples.specs(task, sit, "practice", b, 77), 77 + b, bad.append), range(many), lambda: n)]
s = time.time() - t; m = T.loaded()[0]
print(json.dumps({"at_once": n, "context": ctx, "texts": many * examples.WRITE_BATCH, "seconds": round(s, 1), "tokens_s": round(T.tokens / s), "texts_s": round(many * examples.WRITE_BATCH / s, 1), "empty": sum(not x for g in got for x in g), "bad": len(bad), "load_s": round(load, 1), "on_card": round(m["size_vram"] / m["size"], 2), "gb": round(m["size"] / 1e9, 1)}), flush=True)

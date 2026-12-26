"""Does the strict JSON format slow the server down? The same request with and without it, and with cheaper picking of the next token.
    python3 free.py <address> <teacher> <requests at once> ...        (called by server.sh)"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from local_decider.teacher import _call
url, model = sys.argv[1:3]
S = {"type": "object", "properties": {"texts": {"type": "array", "items": {"type": "string"}, "minItems": 10, "maxItems": 10}}, "required": ["texts"]}
P = "Write 10 different questions that people type into a search engine about %s, 8 to 20 words each."; ABOUT = "history sport cooking travel health animals music money law space weather cars films school gardens computers".split()
def one(i, way):
    greedy = {"top_k": 1} if way == "greedy" else {"top_k": 20} if way == "few" else {}
    r = _call(url, "/api/generate", {"model": model, "prompt": P % ABOUT[i % 16] + ("" if way == "json" else " One per line, nothing else."), **({"format": S} if way == "json" else {}), "stream": False, "think": False, "keep_alive": "10m", "options": {"num_ctx": 8192, "num_thread": 16, "num_batch": 2048, "temperature": .8, "seed": i, "num_predict": 300, **greedy}})
    return r["eval_count"], r["eval_duration"] / 1e9
one(0, "plain")
for n in map(int, sys.argv[3:]):
    for way in ("json", "plain", "few"):
        t = time.time()
        with ThreadPoolExecutor(n) as p: got = list(p.map(lambda i: one(i, way), range(max(16, n))))
        s = time.time() - t; print(json.dumps({"teacher": model, "at_once": n, "way": way, "tokens_s": round(sum(g[0] for g in got) / s), "seconds": round(s, 1), "tokens": sum(g[0] for g in got)}), flush=True)

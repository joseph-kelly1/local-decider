"""The smallest GPU memory that can train: three steps on short texts and on the longest allowed, with the card's memory capped.
    . ../m1/env.sh; python3 memory.py <gpu> <model:lean:cap> ...        several share the card, as long as they fit together"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from local_decider import engine
from local_decider.store import read_json, write_jsonl
gpu, jobs = int(sys.argv[1]), sys.argv[2:]; tmp = Path(tempfile.mkdtemp()); live = []
q = lambda n: {"q": {"ask": "What is this message about?", "options": {f"topic {i}": "The customer asks about a charge, a card or a transfer that they do not recognise." for i in range(n)}, "answer": "topic 1"}}
text = "I was charged twice for the same order and nobody answers the phone. "
write_jsonl(tmp / "data.jsonl", [{"text": text * (60 if i % 3 == 0 else 1), "questions": q(30 if i % 3 == 1 else 4)} for i in range(24)])
for j in jobs:
    m, lean, cap = j.split(":"); out = tmp / j
    a = {"data": str(tmp / "data.jsonl"), "out": str(out), "device": "cuda", "model": m, "epochs": 1, "rate": 2e-5, "room": 8192, "freeze": 1, "lean": int(lean), "cap_gb": float(cap), "most_options": 0, "seed": 1, "save_every": 600}
    live.append((j, out, subprocess.Popen([str(engine.engine_python()), engine.WORKER, "train", json.dumps(a)], stdout=open(tmp / f"{j}.log", "w"), stderr=subprocess.STDOUT, env=engine._environment(gpu))))
for j, out, p in live:
    ok = p.wait() == 0; log = (tmp / f"{j}.log").read_text(); info = read_json(out / "decider.json", {})
    rooms = [l[14:] for l in log.splitlines() if l.startswith("less")]
    print(f"{j:16} {'trains' if ok else 'fails: ' + log.strip().splitlines()[-1][:110]}", info.get("seconds"), "s, peak", info.get("peak_gb"), "GB, read at once", rooms[-1:] or 8192, flush=True)
shutil.rmtree(tmp)

"""Speed, memory and quality when the teacher gets several requests at once. Called by bench.sh.
    python3 bench.py <address> <requests at once, or 0 to let the app find out> <name of this round>
Every round does the same work through the app's own code: write 8 batches of practice questions, label them blind, and label
texts that people labelled too (293 questions, 100 long complaints)."""
import json, random, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent.parent), str(HERE.parent / "rules")]
from local_decider import examples, teacher
from local_decider.store import read_json, read_lines, write_json
from split import load, split
url, n, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]; OUT = HERE / "data"; PLANS = HERE.parent / "rules/data/home/projects"
T = teacher.Ollama("gemma4:26b-a4b", url); T.at_once, T.waited = (n, True) if n else (T.at_once, False)      # 0: the app finds out by itself; otherwise it stays at n
seen, paced = [], T.paced
def record(reply, sent, busy):       # what every reply says about its time; the app only acts on it if it may choose
    seen.append([sent, busy] + [round((reply.get(k) or 0) / 1e9, 3) for k in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")])
    if not n: paced(reply, sent, busy)
T.paced = record
began = time.time(); T.ask("Say hi.", {"type": "object", "properties": {"a": {"type": "string", "maxLength": 9}}, "required": ["a"]}); loading = time.time() - began
bad, peak, stop = [], [0], threading.Event()
def log(line):
    if "unusable" in line: bad.append(line.strip())
def watch():      # both cards together, in GB
    while not stop.wait(1):
        peak[0] = max(peak[0], sum(map(int, subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split())) / 1024)
threading.Thread(target=watch, daemon=True).start()
def timed(work):
    T.tokens, at = 0, time.perf_counter(); got = work(); return got, round(time.perf_counter() - at, 1), T.tokens
def labels(task, texts, tag):
    path = OUT / f"{name}.{tag}.votes.jsonl"; path.unlink(missing_ok=True)
    return [v[task["questions"][0]["id"]][0] for v in examples.label_all(T, task, texts, path, 1000, log, votes=1)]
asks, comp = PLANS / "asks-by-gemma-1", PLANS / "complaints-plain-1"; task, ctask = read_json(asks / "task.json"), read_json(comp / "task.json"); q = task["questions"][0]["id"]
sit = read_lines(asks / "situations.jsonl"); batches = [examples.specs(task, sit, "practice", b, 77) for b in range(8)]
out = {"at_once": n, "load_seconds": round(loading, 1), "in_gpu": [round(m["size_vram"] / m["size"], 3) for m in T.loaded()]}
got, s, k = timed(lambda: [t for _, t in teacher.ahead(T, lambda i: examples.write_batch(T, task, batches[i], 77 + i, log), range(8))])
flat = [(sp["answers"][q], t) for b, ts in zip(batches, got) for sp, t in zip(b, ts)]; good = [x for x in flat if x[1]]
new = examples.keep_new([{"text": t} for _, t in good], [])
out["write"] = {"seconds": s, "tokens": k, "usable": len(good), "different": len(new)}
if name.startswith("queue"): print(name, out, flush=True); sys.exit()      # only the writing, to see what waiting in line costs
v = labels(task, [t for _, t in good], "written"); out["write"]["label_fits_intent"] = sum(a == b for a, (b, _) in zip(v, good))
for tag, t, most in (("asks", task, None), ("complaints", ctask, 100)):
    rows, _ = load(tag); held = split(tag)[1]; held = held if most is None else sorted(random.Random(3).sample(held, most))
    v, s, k = timed(lambda: labels(t, [rows[i]["text"] for i in held], tag))
    out[tag] = {"seconds": s, "tokens": k, "of": len(held), "right": sum(a == rows[i]["label"] for a, i in zip(v, held)), "answers": v}
stop.set(); out |= {"ended_at": T.at_once, "peak_gb": round(peak[0], 1), "bad": bad, "total": round(out["write"]["seconds"] + out["asks"]["seconds"] + out["complaints"]["seconds"], 1)}
write_json(OUT / f"{name}.json", out); (OUT / f"{name}.times.json").write_text(json.dumps(seen)); (OUT / f"{name}.texts.json").write_text(json.dumps(flat, indent=1)); print(name, json.dumps({k: ({a: b for a, b in x.items() if a != "answers"} if isinstance(x, dict) else x) for k, x in out.items()}), flush=True)

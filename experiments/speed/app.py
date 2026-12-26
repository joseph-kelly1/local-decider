"""The app itself, from the sentence to the scorecard, then its model on people's labels.
    . ../m1/env.sh; python3 app.py <human set> <teacher> <name> [mode=fast lead= ollama=address size= search=1 warm=1 gpu=<GB of the card it may use> n=<examples> restore=1]        results: data/app.jsonl
The exam's own collection and texts are kept out of the search."""
import json, os, re, shutil, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; EX = HERE.parent; sys.path[:0] = [str(EX.parent)]; os.environ["LOCAL_DECIDER_HOME"] = str(HERE / "data/home")
from local_decider import engine, examples, run
from local_decider.store import read_json, read_lines, write_jsonl
from said import SAID, OWN
from local_decider import teacher
calls, plain_call, begun = [], teacher._call, time.time(); STEPS = {"draft", "review", "put_back_lost", "variety", "describe", "write_situations", "think", "terms", "_best", "judge", "alike", "fitting", "label", "write_batch", "hide_names"}
def _call(url, path, body=None, timeout=900):
    t = time.time(); r = plain_call(url, path, body, timeout)
    if body and "options" in body and "prompt" in body:
        f, by = sys._getframe(), "?"
        while f and f.f_code.co_name not in STEPS: f = f.f_back
        calls.append({"by": (f.f_code.co_name if f else "?") + (" strict" if "format" in body else ""), "at": t - begun, "took": time.time() - t, "read": r.get("prompt_eval_count", 0), "wrote": r.get("eval_count", 0)})
    return r
teacher._call = _call
human, who, name = sys.argv[1:4]; O = {"mode": "fast", "lead": "", "ollama": "", "size": "", "search": "1", "seed": "1", "warm": "1", "gpu": "", "n": "", "restore": ""} | dict(x.split("=") for x in sys.argv[4:])
exam = [r for r in read_lines(EX / f"deberta/data/fresh/human_{human}.jsonl") if len(r["text"]) <= 3000]; key = lambda t: " ".join(re.findall(r"\w+", t.lower())); texts = {key(r["text"]) for r in exam}; starts = {k[:60] for k in texts if len(k) > 20}
run.BLOCKED = (lambda d, some: bool(re.search(OWN[human], f"{d['id']} {d['about']}", re.I)) or any(key(t) in texts or key(t)[:60] in starts for t in some)), frozenset(texts)
shutil.rmtree(HERE / "data/home/projects" / name, ignore_errors=True)
if O["warm"] == "1" and ":" in who and not who.startswith(("claude:", "chatgpt:", "google:")): t = teacher.connect(who, O["ollama"] or None); teacher._call(t.url, "/api/generate", {"model": t.model, "keep_alive": "10m", "options": t.loading})      # in the app it is there already, from thinking of questions
start = begun = time.time()
folder = run.start(SAID[human], O["mode"], name, who, int(O["seed"]), lead=O["lead"] or None, size=O["size"] or None, no_search=O["search"] == "0", **({"overrides": {"practice": int(O["n"])}} if O["n"] else {}), **({"limits": {"gpu_gb": float(O["gpu"])}} if O["gpu"] else {}))
r = run.Run(folder, O["ollama"] or None, restore=O["restore"] == "1"); card = r.go(); total = time.time() - start; task = read_json(folder / "task.json"); q = task["questions"][0]; same = {o["name"].lower(): o["name"] for o in q["options"]}
write_jsonl(folder / "people.jsonl", [examples.record(task, x["text"], {q["id"]: same[x["label"].lower()]}) for x in exam]); model = folder / "model" if card["trained"] else card["size"]
engine.score(model, [(folder / "people.jsonl", folder / "people.json")], engine.gpus()[0][0] if engine.gpus() else None, folder / "engine.log")
got = read_json(folder / "people.json")["rows"]; right = sum(max(s[q["id"]], key=s[q["id"]].get) == same[x["label"].lower()] for x, s in zip(exam, got)) / len(exam)
line = {"set": human, "teacher": who, "mode": O["mode"], "name": name, "total_s": round(total, 1), "steps": {k: v["seconds"] for k, v in read_json(folder / "run.json")["done"].items()}, "n": card["practice"], "real": card["real"], "own": round(100 * card["exam"][q["id"]]["accuracy"], 1), "people": round(100 * right, 1)}
open(HERE / "data/app.jsonl", "a").write(json.dumps(line) + "\n"); print(json.dumps(line), flush=True)

by = {}
for c in calls: x = by.setdefault(c["by"], [0, 0, 0, 1e9, 0, 0]); x[0] += 1; x[1] += c["read"]; x[2] += c["wrote"]; x[3] = min(x[3], c["at"]); x[4] = max(x[4], c["at"] + c["took"]); x[5] += c["took"]
for k, (n, rd, wr, a, b, t) in sorted(by.items(), key=lambda x: x[1][3]): print(f"  {k:24} {n:4} requests, read {rd:7}, wrote {wr:6}, from {a:.0f} to {b:.0f} s, {t / n:.1f} s each")

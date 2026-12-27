"""The app on niche tasks, from the sentence to the finished model, checked with people's answers. Also asks the teacher the same questions with the same plan.
    . ../m1/env.sh; python3 run.py <task,task> <name of this version> [teacher= seed= search=1 n=]      results: data/runs.jsonl"""
import difflib, json, os, re, shutil, sys, time, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent; EX = HERE.parent; sys.path[:0] = [str(EX.parent), str(HERE)]; os.environ["LOCAL_DECIDER_HOME"] = str(HERE / "data/home")
from local_decider import engine, examples, run
from local_decider.store import read_json, read_lines, write_json, write_jsonl
from tasks import SAID, OWN
O = {"teacher": "gemma4:26b-a4b-it-qat", "seed": "1", "search": "1", "n": ""} | dict(x.split("=", 1) for x in sys.argv[3:]); key = lambda t: " ".join(re.findall(r"\w+", t.lower()))
import hashlib
from local_decider import find
web = find.get
def get(url, **query):       # the same answers for every version, and less work for Hugging Face
    f = HERE / "data/web" / (hashlib.sha1(json.dumps([url, query], sort_keys=True).encode()).hexdigest() + ".json"); f.parent.mkdir(exist_ok=True)
    if not f.exists():
        x = web(url, **query)
        if x is None: return None
        f.with_suffix(".part").write_text(json.dumps(x)); f.with_suffix(".part").rename(f)
    return json.loads(f.read_text())
find.get = get
def matched(names, labels):      # the plan may write an answer a little differently
    low = {n.lower(): n for n in names}; return {l: low.get(l.lower()) or low[(difflib.get_close_matches(l.lower(), low, 1, .5) or sys.exit(f"no answer like {l} in {names}"))[0]] for l in labels}
def one(task_name):
    name = f"{task_name}-{sys.argv[2]}-{O['seed']}"; exam = read_lines(HERE / f"data/{task_name}.jsonl"); texts = {key(r["text"]) for r in exam}; starts = {k[:50] for k in texts if len(k) > 20}
    run.BLOCKED = (lambda d, some: bool(re.search(OWN, f"{d['id']} {d['about']}", re.I)) or any(key(t)[:50] in starts for t in some)), frozenset(texts)
    shutil.rmtree(HERE / "data/home/projects" / name, ignore_errors=True); start = time.time()
    folder = run.start(SAID[task_name], "fast", name, O["teacher"], int(O["seed"]), no_search=O["search"] == "0", **({"overrides": {"practice": int(O["n"])}} if O["n"] else {}))
    r = run.Run(folder, restore=True); card = r.go(); total = time.time() - start; task = read_json(folder / "task.json"); q = task["questions"][0]; same = matched([o["name"] for o in q["options"]], sorted({x["label"] for x in exam}))
    write_jsonl(folder / "people.jsonl", [examples.record(task, x["text"], {q["id"]: same[x["label"]]}) for x in exam])
    engine.score(folder / "model" if card["trained"] else card["size"], [(folder / "people.jsonl", folder / "people.json")], engine.gpus()[0][0] if engine.gpus() else None, folder / "engine.log")
    small = [max(s[q["id"]], key=s[q["id"]].get) for s in read_json(folder / "people.json")["rows"]]; true = [same[x["label"]] for x in exam]
    path = folder / "teacher.votes.jsonl"; path.unlink(missing_ok=True); said = [v[q["id"]][0] for v in examples.label_all(r.teacher, {**task, "questions": [q]}, [x["text"] for x in exam], path, 99, lambda m: None, 1)]
    write_json(folder / "answers.json", [{"text": x["text"], "people": t, "teacher": a, "small": b} for x, t, a, b in zip(exam, true, said, small)]); share = lambda a, b: round(100 * sum(x == y for x, y in zip(a, b)) / len(a), 1)
    line = {"task": task_name, "way": sys.argv[2], **O, "total_s": round(total), "real": card["real"].get("practice", 0), "own": round(100 * card["exam"][q["id"]]["accuracy"], 1), "teacher_right": share(said, true), "small_right": share(small, true), "small_like_teacher": share(small, said), "answers": {l: round(100 * sum(a == t for a, t in zip(small, true) if t == l) / true.count(l)) for l in sorted(set(true))}}
    open(HERE / "data/runs.jsonl", "a").write(json.dumps(line) + "\n"); print("RESULT", json.dumps(line), flush=True)
for t in [] if __name__ != "__main__" else sys.argv[1].split(","):
    try: one(t)
    except (Exception, SystemExit): traceback.print_exc()

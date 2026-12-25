"""Does the trained model gain too? Makes a whole project from a plan of whole.py (plain) or the same plan plus the texts the person looked over
(shots24, from review.py), and scores the model on the "held" half. Both use the same texts found online; none of them is in the human set.
    . ../m1/env.sh; python3 trained.py <set> <plain or shots24> <plan's seed> [practice examples, instead of 300]"""
import json, os, re, shutil, sys, time
from pathlib import Path
HERE = Path(__file__).parent; D = HERE / "data"; os.environ["LOCAL_DECIDER_HOME"] = str(D / "home")
from local_decider import examples, find, run, teacher
from local_decider.store import append_line, read_json, write_json, write_jsonl
from split import load, split
teacher.CONTEXT = 32768       # the texts looked over make the requests longer
name, how, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); many = int((sys.argv[4:] or [300])[0]); rows, _ = load(name); held = split(name)[1]; t0 = time.time()
key = lambda t: " ".join(re.findall(r"\w+", t.lower())); exam = {key(r["text"]) for r in rows}; starts = {k[:60] for k in exam if len(k) > 20}; pool = find.pool
find.pool = lambda chosen, want, seed, texts: [r for r in pool(chosen, want, seed, texts) if key(r["text"]) not in exam and key(r["text"])[:60] not in starts]; run.BLOCKED = (lambda dataset, texts: False), exam
folder = run.projects_dir() / (f"{name}-{how}-{seed}" + (f"-{many}" if many != 300 else "")); other = run.projects_dir() / f"{name}-plain-{seed}"
if not (folder / "run.json").exists():
    folder.mkdir(parents=True); task = read_json(D / f"{name}.{'none' if how == 'plain' else how}.task.{seed}.json"); write_json(folder / "task.json", task)
    write_json(folder / "run.json", {"sentence": task["sentence"], "mode": "quick", "seed": 1, "teacher": "gemma4:26b-a4b", "options_change": False, "size": "large", "always_train": True, **({"overrides": {"practice": many}} if many != 300 else {}), "done": {"plan": {"seconds": 1}}})
    if folder != other:       # the same datasets; more examples need more texts from them
        for f in ("sources.json", "pool.jsonl")[:1 if many != 300 else 2]: shutil.copy(other / f, folder / f)
r = run.Run(folder); r.go(); r = run.Run(folder); task = r.task; q = task["questions"][0]; kept = sum(x.startswith("The person sorted") for x in task["rules"])
w = folder / "held.jsonl"; write_jsonl(w, [examples.record(task, rows[i]["text"], {q["id"]: rows[i]["label"]}) for i in held]); r.engine.score(folder / "model", [(w, folder / "held.json")], r.gpu()[0], folder / "engine.log")
picks = [max(s[q["id"]], key=s[q["id"]].get) for s in read_json(folder / "held.json")["rows"]]; right = [a == rows[i]["label"] for a, i in zip(picks, held)]; write_json(folder / "held.right.json", right); card = read_json(folder / "scorecard.json")
line = {"set": name, "how": how, "plan": seed, "examples": len(r.rows("practice")), "right": round(100 * sum(right) / len(right), 1), "own_score": round(100 * card["exam"][q["id"]]["accuracy"], 1), "real": card["real"], "looked_over": kept, "minutes": round((time.time() - t0) / 60)}
append_line(D / "trained.jsonl", line); r.put_back(); r.p.unlock(); print(json.dumps(line), flush=True)

"""Gemma or Opus 5.6 as the teacher: each plans, writes and labels every example by itself, with no texts from the internet. Same task, same settings,
same small model, scored on the "held" half. . ../m1/env.sh; python3 versus.py <set> <gemma or opus> <seed> [prepare]
"prepare" only makes the examples, which needs no graphics card when Opus does it. Opus uses the Claude account that is signed in: run it only when that was asked for."""
import json, os, re, sys, time
from pathlib import Path
D = Path(__file__).parent / "data"; os.environ["LOCAL_DECIDER_HOME"] = str(D / "home")
from local_decider import examples, run
from local_decider.store import append_line, read_json, write_json, write_jsonl
from split import load, split
name, who, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); rows, _ = load(name); held = split(name)[1]
said = {"complaints": "Sort complaints about financial companies into bank account, car loan, credit card, credit report, debt collection, money transfer, mortgage, personal loan and student loan.",
        "asks": "Decide what kind of answer a question wants: a person, a place, a number, a description, an abbreviation or a thing."}[name]
folder = run.start(said, "quick", f"{name}-by-{who}-{seed}", {"gemma": "gemma4:26b-a4b", "opus": "claude:claude-opus-5-6"}[who], seed, True, "large", True); state = read_json(folder / "run.json")
if "options_change" not in state: write_json(folder / "run.json", {**state, "options_change": False})
r = run.Run(folder)
if sys.argv[4:] == ["prepare"]:
    try:
        r.step("plan", "planning the task", r.plan); names = set(examples.names(r.task["questions"][0])); assert len(r.task["questions"]) == 1 and names >= {x["label"] for x in rows}, names
        r.step("real examples", "no search", r.look_for_real); r.step("tuning", "making the tuning set", lambda: r.make("tuning")); r.step("clarify", "checking the rules", r.clarify)
        r.step("exam set", "making the exam", lambda: r.make("exam")); r.step("practice", "making practice examples", lambda: r.make("practice"))
    finally: r.put_back(); r.p.unlock()
    print("prepared", folder.name, "tokens written:", r.teacher.tokens, {k: v["seconds"] for k, v in r.p.state["done"].items()}); sys.exit()
r.go(); r = run.Run(folder); task = r.task; q = task["questions"][0]; w = folder / "held.jsonl"; write_jsonl(w, [examples.record(task, rows[i]["text"], {q["id"]: rows[i]["label"]}) for i in held])
r.engine.score(folder / "model", [(w, folder / "held.json")], r.gpu()[0], folder / "engine.log"); picks = [max(s[q["id"]], key=s[q["id"]].get) for s in read_json(folder / "held.json")["rows"]]; right = [a == rows[i]["label"] for a, i in zip(picks, held)]
write_json(folder / "held.right.json", right); key = lambda t: " ".join(re.findall(r"\w+", t.lower())); exam = {key(x["text"]) for x in rows}
line = {"set": name, "teacher": who, "seed": seed, "right": round(100 * sum(right) / len(right), 1), "own_score": round(100 * read_json(folder / "scorecard.json")["exam"][q["id"]]["accuracy"], 1),
        "practice_texts_also_in_human_set": sum(key(x["text"]) in exam for x in r.rows("practice")), "steps": {k: round(v["seconds"] / 60, 1) for k, v in r.p.state["done"].items()}}
append_line(D / "versus.jsonl", line); r.put_back(); r.p.unlock(); print(json.dumps(line), flush=True)

"""Same texts and labels, other wording of the meanings: how much does what the small model reads matter? python3 swap.py <data/sprint folder> <plan of data/plans or 'names'> <new name>"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1]))
from local_decider import examples
from local_decider.store import read_json, read_lines, write_jsonl, write_json
src, by, new = HERE / "data/sprint" / sys.argv[1], sys.argv[2], HERE / "data/sprint" / sys.argv[3]; new.mkdir(exist_ok=True)
old = read_json(src / "task.json"); task = json.loads(json.dumps(old)); q = task["questions"][0]
def worded(by):
    """The plan's task with other words: names, same, or those of a plan in data/plans"""
    task = json.loads(json.dumps(old)); q = task["questions"][0]
    if by == "names": [o.update(meaning="") for o in q["options"]]
    elif by != "same":
        p = read_json(HERE / f"data/plans/{by}.json"); m = {o["name"].lower(): o["meaning"] for o in p["questions"][0]["options"]}; [o.update(meaning=m[o["name"].lower()]) for o in q["options"]]; q["instructions"] = p["questions"][0]["instructions"]; task["input_is"] = p["input_is"]
    return task
ways = [worded(w) for w in by.split("+")]; task = ways[0]; q = task["questions"][0]        # the first one is used in the exam, all of them in practice
rows = read_lines(src / "rows.jsonl"); ex = read_lines(src / "exam.jsonl"); k = next(iter(ex[0]["questions"])); human = read_lines(HERE.parent / f"deberta/data/fresh/human_{sys.argv[1].split('-')[0]}.jsonl"); same = {o["name"].lower(): o["name"] for o in q["options"]}
rec = lambda t, a, i=0: examples.record(ways[i % len(ways)], t, {q["id"]: a})
write_jsonl(new / "practice.jsonl", [rec(r["text"], r["answer"], i) for i, r in enumerate(rows)]); write_jsonl(new / "exam.jsonl", [rec(r["text"], same[r["label"].lower()]) for r in human if len(r["text"]) <= 3000]); write_json(new / "task.json", task); print(json.dumps(rec("x", rows[0]["answer"]))[:700])

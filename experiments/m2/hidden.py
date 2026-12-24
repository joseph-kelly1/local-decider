"""How far do the options alone give the answer away? Scores a model on the human questions with the story and question left out.
    . ../m1/env.sh; export LOCAL_DECIDER_HOME=$PWD/data/home; python3 hidden.py <model folder or "untrained"> <name>"""
import os, sys
from pathlib import Path
from local_decider import engine, examples, report
from local_decider.run import projects_dir
from local_decider.store import read_json, read_lines, write_jsonl
D = Path(__file__).parent / "data"
model, name = sys.argv[1:3]
task, rows = read_json(projects_dir() / "stories2" / "task.json"), read_lines(D / "human_cosmos.jsonl")
write_jsonl(D / f"hidden_{name}.jsonl", [examples.record(task, "(no input)", {"pick": r["label"]}, options=r["options"]) for r in rows])
engine.score(engine.START if model == "untrained" else Path(model), [(D / f"hidden_{name}.jsonl", D / f"hidden_{name}.json")], None, D / "hidden.log")
lines = report.judged(task, [{**r, "answers": {"pick": r["label"]}, "clear": {"pick": True}} for r in rows], read_json(D / f"hidden_{name}.json")["rows"])
print(name, "right with the story hidden:", round(report.share(lines), 3), "+-", round(report.margin(report.share(lines), len(lines)), 3))

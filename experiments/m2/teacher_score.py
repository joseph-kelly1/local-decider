"""How often does the teacher itself agree with people on the 600 Cosmos QA questions? Blind, one vote, with a project's own rules.
    . ../m1/env.sh; export LOCAL_DECIDER_HOME=$PWD/data/home; python3 teacher_score.py <project>"""
import json, sys
from pathlib import Path
from local_decider import examples, pick
from local_decider.run import projects_dir
from local_decider.store import read_json, read_lines
from local_decider.teacher import Ollama
folder, rows = projects_dir() / sys.argv[1], read_lines(Path(__file__).parent / "data" / "human_cosmos.jsonl")
votes = examples.label_all(Ollama("gemma4:26b-a4b"), read_json(folder / "task.json"), [r["text"] for r in rows], folder / "cosmos.votes.jsonl", 77, print, votes=1, options=[r["options"] for r in rows])
print(sum(v["pick"][0] == r["label"] for v, r in zip(votes, rows)), "of", len(rows))

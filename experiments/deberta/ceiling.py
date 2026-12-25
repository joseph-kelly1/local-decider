"""How often does the teacher itself agree with people on a fresh set? One blind vote per text, with the project's own rules.
    . ../m1/env.sh; export LOCAL_DECIDER_HOME=$PWD/data/home; python3 ceiling.py <project> <human set>"""
import json, sys
from pathlib import Path
from local_decider import examples
from local_decider.run import projects_dir
from local_decider.store import append_line, read_json, read_lines
from local_decider.teacher import Ollama
name, human = sys.argv[1:3]; D = Path(__file__).parent / "data"; f = projects_dir() / name; task = read_json(f / "task.json"); q = task["questions"][0]
rows = [r for r in read_lines(D / f"fresh/human_{human}.jsonl") if len(r["text"]) <= 3000]
v = [x[q["id"]][0] for x in examples.label_all(Ollama("gemma4:26b-a4b"), task, [r["text"] for r in rows], D / f"{name}.ceiling.jsonl", 77, lambda m: None, votes=1)]
if q["type"] == "scale":
    def ranks(x):
        s = sorted(x); return [(s.index(a) + len(s) - 1 - s[::-1].index(a)) / 2 for a in x]
    a, b = ranks([examples.names(q).index(x) for x in v]), ranks([r["label"] for r in rows]); m = (len(a) - 1) / 2
    score = round(sum((x - m) * (y - m) for x, y in zip(a, b)) / (sum((x - m) ** 2 for x in a) * sum((y - m) ** 2 for y in b)) ** .5, 3)
else: score = round(100 * sum(x == r["label"] for x, r in zip(v, rows)) / len(rows), 1)
line = {"project": name, "set": human, "engine": "the teacher itself", "score": score}; append_line(D / "fresh.jsonl", line); print(json.dumps(line), flush=True)

"""How often does a teacher agree with people on the "held" half when it follows a given plan? python3 label.py <set> <project with the plan> <gemma or opus>"""
import json, sys
from pathlib import Path
from local_decider import examples, teacher
from local_decider.store import read_json, write_json
from split import load, split
name, plan, who = sys.argv[1:4]; D = Path(__file__).parent / "data"; rows, _ = load(name); held = split(name)[1]; teacher.CONTEXT = 32768; t = read_json(D / f"home/projects/{plan}/task.json"); T = teacher.connect({"gemma": "gemma4:26b-a4b", "opus": "claude:claude-opus-5-6"}[who])
v = [x[t["questions"][0]["id"]][0] for x in examples.label_all(T, t, [rows[i]["text"] for i in held], D / f"{plan}.labels.{who}.jsonl", 1000, lambda m: None, votes=1)]
right = [a == rows[i]["label"] for a, i in zip(v, held)]; write_json(D / f"{plan}.labels.{who}.json", {"votes": v, "right": right}); print(f"{who} labels with the plan of {plan}: {100 * sum(right) / len(right):.1f}%", flush=True)

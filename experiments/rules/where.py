"""Where does the gain get lost: in the answers, or when the plan is made from them? Same held half as whole.py.
    . ../m1/env.sh; python3 where.py <set> <hand-plan, hand-added or real-added> <seed>
hand-plan: the hand-written answers go through the app's planning. *-added: the answers are only added to the rules of the plan made without questions."""
import json, sys, time
from pathlib import Path
from local_decider import ask, examples, plan, teacher
from local_decider.store import read_json, write_json
from rules import ANSWERS
from split import load, split
teacher.CONTEXT = 32768; name, how, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); D = Path(__file__).parent / "data"; T = teacher.Ollama("gemma4:26b-a4b"); q = lambda m: None; t0 = time.time()
rows, _ = load(name); held = split(name)[1]; base = read_json(D / f"{name}.none.task.{seed}.json"); said = base["sentence"]
if how == "hand-plan":
    wanted = said + "\n\nThe same person then explained:\n" + "\n".join("- " + a for a in ANSWERS[name]); task = plan.make_plan(T, wanted, seed + 1, q); task.update(sentence=said, request=wanted)
else:
    more = ANSWERS[name] if how == "hand-added" else [f"{a['question'].removeprefix('Where do these belong: ').rstrip('?').capitalize()}: \"{a['answer']}\"." for a in read_json(D / f"{name}.real.answers.0.json")]
    task = {**base, "rules": base["rules"] + more}
write_json(D / f"{name}.{how}.task.{seed}.json", task)
v = [x[task["questions"][0]["id"]][0] for x in examples.label_all(T, task, [rows[i]["text"] for i in held], D / f"{name}.{how}.whole.{seed}.jsonl", 1000 * seed, q, votes=1)]
right = [a == rows[i]["label"] for a, i in zip(v, held)]; write_json(D / f"{name}.{how}.whole.{seed}.json", {"votes": v, "right": right}); print(f"{name} {how} {seed}: {100 * sum(right) / len(right):.1f}% ({time.time() - t0:.0f} s)", flush=True)

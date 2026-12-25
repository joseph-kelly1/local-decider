"""Does asking about close calls give a better plan? A stand-in person answers from people's labels in the "look" half; the teacher then follows
the new plan on the "held" half. . ../m1/env.sh; python3 whole.py <complaints or asks> <none, imagined or real> <seed>
none: no questions. imagined: the close calls the teacher makes up from the sentence. real: those find_close.py found in real texts."""
import json, sys, time
from collections import Counter
from pathlib import Path
from local_decider import ask, examples, plan, teacher
from local_decider.store import read_json, write_json
from split import load, split
teacher.CONTEXT = 32768; quiet = lambda m: None
name, how, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); D = Path(__file__).parent / "data"; T = teacher.Ollama("gemma4:26b-a4b"); t0 = time.time()
rows, _ = load(name); look, held = split(name); draft = read_json(D / f"{name}.draft.json"); said, options = draft["sentence"], examples.names(draft["questions"][0])
def person(q):
    """What people's labels say about the kind of input in this question, or the app's own guess if there are too few of them."""
    listed = [o for o in options if any(o.lower() in a.lower() for a in q["answers"])]
    if len(listed) < 2: return q["answers"][0], 0
    some = [i for i in look if rows[i]["label"] in listed]; votes = Counter()
    for g in examples.label_groups([rows[i]["text"] for i in some]):
        keys = [str(n + 1) for n in range(len(g))]
        prompt = f"Someone was asked: \"{q['question']}{' For example: ' + q['example'] if q.get('example') else ''}\"\n\nWhich of the inputs below are of exactly the kind that the question is about? Most are not.\n" + "\n".join(f"[{k}] {' '.join(rows[some[i]]['text'].split())}" for k, i in zip(keys, g)) + "\n\nFor each number true or false."
        got = teacher.ask_checked(T, prompt, plan.obj(**{k: {"type": "boolean"} for k in keys}), lambda a: a, 3, .1, quiet, tries=2, otherwise={}); votes.update(rows[some[i]]["label"] for k, i in zip(keys, g) if got.get(k))
    return (votes.most_common(1)[0][0], dict(votes)) if sum(votes.values()) >= 2 else (q["answers"][0], dict(votes))
qs = [] if how == "none" else read_json(D / f"{name}.questions.json") if how == "real" else ask.questions(T, said, False, seed + 60, quiet)
f = D / f"{name}.{how}.answers.{seed if how == 'imagined' else 0}.json"; answers = read_json(f)
if answers is None:
    answers = []
    for q in qs: a, votes = person(q); answers.append({"question": q["question"], "answer": a, "votes": votes, **({"example": q["example"]} if q.get("example") else {})})
    write_json(f, answers)
    for a in answers: print("   ", a["question"], "->", a["answer"], a["votes"], flush=True)
task = plan.make_plan(T, ask.request(said, answers), seed + 1, quiet); task.update(sentence=said, request=ask.request(said, answers)); write_json(D / f"{name}.{how}.task.{seed}.json", task)
assert set(examples.names(task["questions"][0])) >= {r["label"] for r in rows}, examples.names(task["questions"][0])
v = [x[task["questions"][0]["id"]][0] for x in examples.label_all(T, task, [rows[i]["text"] for i in held], D / f"{name}.{how}.whole.{seed}.jsonl", 1000 * seed, quiet, votes=1)]
right = [a == rows[i]["label"] for a, i in zip(v, held)]; write_json(D / f"{name}.{how}.whole.{seed}.json", {"votes": v, "right": right})
print(f"{name} {how} {seed}: {100 * sum(right) / len(right):.1f}%  ({time.time() - t0:.0f} s)", flush=True)

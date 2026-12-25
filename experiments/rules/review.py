"""Would it help if the person looked over a few real texts with the teacher's answer filled in, and corrected the wrong ones?
Simulated: the texts come from the "look" half and people's labels are the corrections. The teacher turns those into rules, which are ADDED to
the plan made without questions; "held" is scored. . ../m1/env.sh; python3 review.py <set> <texts shown> <seed> [shots]
"shots": no rules are written; the texts the person looked over go along as examples whenever the teacher labels."""
import json, random, sys, time
from pathlib import Path
from local_decider import examples, plan, teacher
from close import doubts
from local_decider.store import read_json, write_json
from split import load, split
teacher.CONTEXT = 32768; name, many, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D = Path(__file__).parent / "data"; T = teacher.Ollama("gemma4:26b-a4b"); q = lambda m: None; t0 = time.time()
rows, _ = load(name); look, held = split(name); base = read_json(D / f"{name}.none.task.{seed}.json"); Q = base["questions"][0]; names = examples.names(Q)
ids = random.Random(seed).sample(look, 100); texts = [rows[i]["text"] for i in ids]; people = {rows[i]["text"]: rows[i]["label"] for i in ids}
f = D / f"{name}.review.doubts.{seed}.json"; found = read_json(f)
if found is None: found = doubts(T, base, texts, 5, q); write_json(f, found)
# the doubtful ones, one from every mixed-up pair in turn
groups = {}
for d in found: groups.setdefault((d["most"], d["others"]), []).append(d)
order = sorted(groups.values(), key=lambda g: -len(g)); shown = [g[n] for n in range(max(map(len, order))) for g in order if len(g) > n][:many]
said = [{**d, "person": people[d["text"]]} for d in shown]; wrong = [d for d in said if d["person"] != d["most"]]
prompt = f"""These are the rules for sorting inputs:
Task: "{base['sentence']}"
{plan.questions_text(base)}

The person who wants this looked at some real inputs and the answers we had given. They corrected some:
""" + "\n\n".join(f"[{n}] {' '.join(d['text'].split())[:500]}\n   we said: {d['most']}; the person says: {d['person']}" + ("" if d["person"] == d["most"] else "  <- CORRECTED") for n, d in enumerate(said, 1)) + f"""

Work out what the person means by each answer, so that we also get other inputs of the same sort right. For every correction, write one rule: which sort of input gets which answer. Name concrete things (companies, products, situations, kinds of names) and widen it to everything of the same sort, but not so far that it contradicts an answer they left as it was. Merge corrections with the same cause into one rule. Each rule names exactly one of the answers and is at most 35 words."""
shots = sys.argv[4:] == ["shots"]; tag = f"{'shots' if shots else 'review'}{many}"
new = [f"The person sorted this one: \"{' '.join(d['text'].split())[:300]}\" is {d['person']}." for d in said] if shots else teacher.ask_checked(T, prompt, plan.obj(rules=plan.listing(plan.TEXT, 1, max(1, len(wrong)))), lambda a: a["rules"], seed, .2, q) if wrong else []
print(f"   {len(found)} doubtful of 100; shown {len(shown)}, corrected {len(wrong)}", *([] if shots else new), sep="\n     - ", flush=True)
task = {**base, "rules": base["rules"] + new}; write_json(D / f"{name}.{tag}.task.{seed}.json", task)
v = [x[Q["id"]][0] for x in examples.label_all(T, task, [rows[i]["text"] for i in held], D / f"{name}.{tag}.whole.{seed}.jsonl", 1000 * seed, q, votes=1)]
right = [a == rows[i]["label"] for a, i in zip(v, held)]; write_json(D / f"{name}.{tag}.whole.{seed}.json", {"votes": v, "right": right}); before = read_json(D / f"{name}.none.whole.{seed}.json")["right"]
print(f"{name} {tag} {seed}: {100 * sum(right) / len(right):.1f}%, was {100 * sum(before) / len(before):.1f}%  ({time.time() - t0:.0f} s)", flush=True)

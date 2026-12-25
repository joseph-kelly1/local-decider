"""A strong model leads and a cheaper one helps: how many requests does each get, and how good is the result? Local models only.
    . ../m1/env.sh; export LOCAL_DECIDER_HOME=$PWD/../deberta/data/home; python3 team.py <new project> <lead> <helper> "<sentence>"
Then score it on people's labels with ../deberta/fresh.py. The search is on and nothing is kept out, so leave texts of the exam that it found out of that score."""
import json, sys, time
from local_decider import run, teacher
name, lead, helper, sentence = sys.argv[1:5]
count, real = {}, teacher.Ollama.ask


def ask(self, prompt, schema, *a, **k):
    start = time.time(); mine = count.setdefault(self.model, {"requests": 0, "seconds": 0, "letters": 0})
    try: return real(self, prompt, schema, *a, **k)
    finally: mine["requests"] += 1; mine["seconds"] += time.time() - start; mine["letters"] += len(prompt)


teacher.Ollama.ask = ask
folder = run.start(sentence, "quick", name, helper, lead=lead, size="large", always_train=True)
card = run.Run(folder, restore=False).go()
print(json.dumps({"team": name, "lead": lead, "helper": helper, "minutes": round(card["minutes"], 1), "real": card["real"], "helper_agrees": card["helper_agrees"], "lead_labels": card["lead_labels"], "verdict": card["verdict"],
                  "own": {k: round(m["accuracy"], 3) for k, m in card["exam"].items()}, "count": {k: {a: round(b) for a, b in v.items()} for k, v in count.items()}}))

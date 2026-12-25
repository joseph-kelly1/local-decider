"""What close calls does the teacher find by itself in real texts? . ../m1/env.sh; python3 find_close.py <complaints or asks>"""
import json, sys, time
from collections import Counter
from pathlib import Path
from local_decider import find, plan, teacher
import close
from local_decider.store import read_lines, write_json, write_jsonl
from split import F, load
teacher.CONTEXT = 32768
D = Path(__file__).parent / "data"; name = sys.argv[1]; T = teacher.Ollama("gemma4:26b-a4b"); t0 = time.time()
said = {"complaints": "Sort complaints about financial companies into bank account, car loan, credit card, credit report, debt collection, money transfer, mortgage, personal loan and student loan.",
        "asks": "Decide what kind of answer a question wants: a person, a place, a number, a description, an abbreviation or a thing."}[name]
key = find_key = lambda t: " ".join(__import__("re").findall(r"\w+", t.lower())); exam = {key(r["text"]) for r in load(name)[0]}
def lap(what): print(f"{time.time() - t0:5.0f} s  {what}", flush=True)
f = D / f"{name}.draft.json"
if not f.exists(): t = plan.draft(T, said, 1, print); t["sentence"] = said; write_json(f, t); lap("draft")
task = json.loads(f.read_text()); assert close.suits(task, said)
p = D / f"{name}.pool.jsonl"
if not p.exists():
    if name == "complaints": rows = read_lines(F / "home/projects/complaints-same/pool.jsonl")
    else: s = find.sources(T, task, said, 7, print); lap("sources"); rows = find.pool(s, 60, 7, exam); lap("pool")
    write_jsonl(p, [r for r in rows if key(r["text"]) not in exam])
texts = [r["text"] for r in read_lines(p)][:close.LOOK_AT]; print(len(texts), Counter(r["source"] for r in read_lines(p)[:close.LOOK_AT]))
g = D / f"{name}.doubts.json"; found = json.loads(g.read_text()) if g.exists() else close.doubts(T, task, texts, 5, print); write_json(g, found); lap("doubts")
print(len(found), "doubtful"); None
qs = close.questions(T, task, found, 50, print); write_json(D / f"{name}.questions{(sys.argv[2:] or [''])[0]}.json", qs)
for q in qs: print(q["answers"], "|", q["sort"], "|", q["example"][:140])
lap("questions")

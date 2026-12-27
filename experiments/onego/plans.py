"""How much depends on the plan? Gemma answers the corrected exam with the plans of several runs of the app: its own score is what a small model could learn from it at best.
    python3 plans.py [cover]      cover: also after a repair, in which Gemma sees searched texts (never the exam's) that none of the answers fitted or on which it changed its mind, and rewrites the meanings and rules so that every input has one place"""
import json, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from fair import EX, HERE, score
from labels import exam
from local_decider import examples, find, teacher
from local_decider.plan import TEXT, listing, obj
from local_decider.store import read_json, read_lines, write_json
T = teacher.Ollama("gemma4:26b-a4b-it-qat"); T.at_once, T.waited = 8, True
S, W = EX / "speed/data/home" / "projects", EX / "niche/data/home" / "projects"
RUNS = {"asks": [S / f"suits{v}-asks-{s}" for v in (1, 0) for s in (1, 2, 3)] + [S / "main-asks2"], **{n: [W / f"{n}-base-1"] for n in ("minecraft", "chess", "cooking", "fitness", "whichgame", "whichsport")}}
def spread(f, texts, most=20):
    groups = list(examples.label_groups(texts, most)); out = [None] * len(texts)
    with ThreadPoolExecutor(8) as ex:
        for g, a in zip(groups, ex.map(f, groups)):
            for i, x in zip(g, a): out[i] = x
    return out
def right(name, task, seed=5):
    rows = exam(name, 600); q = task["questions"][0]; texts = [r["text"] for r in rows]; said = spread(lambda g: examples.label(T, task, q, [texts[i] for i in g], seed + g[0], print), texts); same = {o["name"].lower(): o["name"] for o in q["options"]}
    low = lambda x: x.lower(); from fair import JUDGE; j = JUDGE[name]; use = [(r, low(a)) for r, a in zip(rows, said) if r["text"] not in j or j[r["text"]]["fine"]]
    return 100 * sum(a in ({low(x) for x in j[r["text"]]["fine"]} if r["text"] in j else {low(r["label"])}) for r, a in use) / len(use)
def cover(task, texts, seed=9):
    """The repaired plan, and how many texts were trouble"""
    q = task["questions"][0]; one, two = (spread(lambda g: find.fitting(T, task, [texts[i] for i in g], s + g[0], print), texts) for s in (seed, seed + 5000)); trouble = [(t, a, b) for t, a, b in zip(texts, one, two) if a != b or a == find.NONE]
    trouble = random.Random(2).sample(trouble, min(40, len(trouble))); prompt = f"""A classifier sorts inputs for this task: "{examples.wish(task)}"
Each input is: {task['input_is']}. Question: {q['instructions']}
The answers, as they are defined now:
{chr(10).join(f"- {o['name']}: {o['meaning']}" for o in q['options'])}
Rules:
{chr(10).join('- ' + r for r in task['rules'])}

With these definitions, somebody couldn't place the real texts below, or placed them differently the second time. Some simply have nothing to do with the task: ignore those. The others show where a definition is too narrow, or where two overlap.
{chr(10).join(f"- {' '.join(t.split())[:200]}   ({' / '.join(sorted({a, b}))})" for t, a, b in trouble)}

Write better definitions and rules. The person's own words decide what an answer means; take each in its widest ordinary sense, so that together they cover every input that belongs to the task, and nothing falls between them. For each pair that is easily confused, one rule says how to tell them apart, by what decides and not by single words. Keep the names. Don't quote the texts."""
    names = [o["name"] for o in q["options"]]; got = json.loads(json.dumps(teacher.ask_checked(T, prompt, obj(meanings=obj(**{n: {**TEXT, "maxLength": 250} for n in names}), rules=listing({**TEXT, "maxLength": 250}, 3, 10)), lambda a: a, seed, .2, print, tries=2)))
    return {**task, "rules": got["rules"], "questions": [{**q, "options": [{**o, "meaning": got["meanings"][o["name"]]} for o in q["options"]]}, *task["questions"][1:]]}, len(trouble)
if __name__ == "__main__":
    out = {}
    for name, folders in RUNS.items():
        for d in folders:
            t = time.time(); task = read_json(d / "task.json"); line = f"{d.name:18} as it is {right(name, task):.1f}"
            if "cover" in sys.argv:
                pool = list(dict.fromkeys(r["text"] for r in read_lines(d / "pool.jsonl"))) if (d / "pool.jsonl").exists() else []
                if len(pool) < 40: print(line, "no searched texts"); continue
                new, many = cover(task, random.Random(1).sample(pool, min(160, len(pool)))); out[d.name] = new; line += f"   repaired {right(name, new):.1f}   ({many} hard texts)"
            print(line, f"{time.time() - t:.0f} s", flush=True)
    write_json(HERE / "data/plans.json", out)

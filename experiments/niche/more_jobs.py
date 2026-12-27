"""The lists of trainings for the last comparisons, with two seeds each -> data/j4.json: every variant; data/j5.json: mixes of them. Makes the mixes in data/try too"""
import json
from pathlib import Path
J = []; T = Path("data/try"); B = Path("data/home/projects"); TASKS = "whichgame", "minecraft", "chess", "cooking", "fitness", "whichsport"
def read(f): return [json.loads(l) for l in open(f)]
def save(f, rows): f.write_text("".join(json.dumps(r) + "\n" for r in rows))
def plain(f):       # without the words
    rows = read(f)
    for r in rows:
        for q in r["questions"].values(): q["options"] = {k: m.split(" Typical words: ")[0] for k, m in q["options"].items()}
    return rows
for seed in (1, 2):
    for t in TASKS:
        base, words = B / f"{t}-base-1/people.jsonl", f"data/try/{t}.words12.exam.jsonl"
        for v in ("goo", "two"):
            if (T / f"{t}.{v}words.jsonl").exists(): save(T / f"{t}.{v}.jsonl", plain(T / f"{t}.{v}words.jsonl"))
        for name, practice, exam in [("base", B / f"{t}-base-1/practice.jsonl", base), ("words", T / f"{t}.words12.jsonl", words), ("goo", T / f"{t}.goo.jsonl", base), ("goowords", T / f"{t}.goowords.jsonl", words), ("two", T / f"{t}.two.jsonl", base), ("twowords", T / f"{t}.twowords.jsonl", words)]:
            if Path(practice).exists(): J.append({"name": f"{t}-{name}", "practice": str(practice), "exam": str(exam), "cut": 96, "last": 0, "seed": seed})
            else: print("missing", practice)
json.dump(J, open("data/j4.json", "w")); print(len(J))

# allwords: all the GooAQ questions that aren't in the base, then the two-subject ones, then the app's own, up to 450. thirdswords: up to 150 of each of the first two
J = []; save(T / "cricket.two.jsonl", plain(T / "cricket.twowords.jsonl"))
def job(name, practice, exam): J.append({"name": name, "practice": str(practice), "exam": str(exam), "cut": 96, "last": 0, "seed": seed})
for seed in (1, 2):
    for t in TASKS:
        base = {r["text"] for r in read(B / f"{t}-base-1/practice.jsonl")}; goo, two = [[r for r in read(T / f"{t}.{v}words.jsonl") if r["text"] not in base] for v in ("goo", "two")]; own = read(T / f"{t}.words12.jsonl")
        some = goo if len(goo) < 150 else [goo[i * len(goo) // 150] for i in range(150)]
        save(T / f"{t}.allwords.jsonl", (goo + two + own)[:450]); save(T / f"{t}.thirdswords.jsonl", some + two[:150] + own[:450 - len(some) - min(150, len(two))])
        for v in ("allwords", "thirdswords"): job(f"{t}-{v}", T / f"{t}.{v}.jsonl", T / f"{t}.words12.exam.jsonl")
    job("cricket-twowords", T / "cricket.twowords.jsonl", T / "cricket.words12.exam.jsonl"); job("cricket-two", T / "cricket.two.jsonl", B / "cricket-base-1/people.jsonl")
json.dump(J, open("data/j5.json", "w")); print(len(J))

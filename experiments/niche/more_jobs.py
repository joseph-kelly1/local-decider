"""The list of trainings for the last comparison -> data/j4.json: every variant with two seeds"""
import json
from pathlib import Path
J = []; T = Path("data/try")
for seed in (1, 2):
    for t in ("whichgame", "minecraft", "chess", "cooking", "fitness", "whichsport"):
        base, words = Path("data/home/projects") / f"{t}-base-1/people.jsonl", f"data/try/{t}.words12.exam.jsonl"
        for v in ("goo", "two"):      # the same without the words
            if (T / f"{t}.{v}words.jsonl").exists():
                rows = [json.loads(l) for l in open(T / f"{t}.{v}words.jsonl")]
                for r in rows:
                    for q in r["questions"].values(): q["options"] = {k: m.split(" Typical words: ")[0] for k, m in q["options"].items()}
                (T / f"{t}.{v}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        for name, practice, exam in [("base", Path("data/home/projects") / f"{t}-base-1/practice.jsonl", base), ("words", T / f"{t}.words12.jsonl", words), ("goo", T / f"{t}.goo.jsonl", base), ("goowords", T / f"{t}.goowords.jsonl", words), ("two", T / f"{t}.two.jsonl", base), ("twowords", T / f"{t}.twowords.jsonl", words)]:
            if Path(practice).exists(): J.append({"name": f"{t}-{name}", "practice": str(practice), "exam": str(exam), "cut": 96, "last": 0, "seed": seed})
            else: print("missing", practice)
json.dump(J, open("data/j4.json", "w")); print(len(J))

"""Prepare 600 questions from Cosmos QA (CC BY 4.0): everyday stories, each with a question and its own four answers, written
and labelled by people. Kev's model card doesn't list it as training data. Download (see README) goes in data/."""
import csv, json, random
from pathlib import Path
D = Path(__file__).parent / "data"
rows = [r for r in csv.DictReader(open(D / "cosmos.csv", encoding="utf-8"))]
random.Random(0).shuffle(rows)
out = []
for r in rows:
    options = [" ".join(r[f"answer{i}"].split()) for i in range(4)]
    if len({o.lower() for o in options}) == 4 and len(out) < 600:
        out.append({"text": f"{r['context'].strip()}\n\nQuestion: {r['question'].strip()}", "options": options, "label": options[int(r["label"])]})
(D / "human_cosmos.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
print(len(out), "words per input:", sorted(len(r["text"].split()) for r in out)[len(out) // 2])

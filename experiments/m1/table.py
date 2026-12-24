"""Prints the results of checked projects as a table.   python3 table.py final-commands final-spam ..."""
import json, sys
from pathlib import Path
D = Path(__file__).parent / "data"
p = lambda x: "none" if x is None else f"{100 * x:.1f}%"
print("| Project | Before | After | Own score | Decides alone | Right when alone | Names only | Minutes |\n|---|---|---|---|---|---|---|---|")
for name in sys.argv[1:]:
    for f in D.glob(f"check_{name}_*.json"):
        c = json.loads(f.read_text()); done = json.loads((D / f"home/projects/{name}/run.json").read_text())["done"]
        minutes = round(sum(s["seconds"] for s in done.values()) / 60); a, b = c["untrained"], c["trained"]
        if "accuracy" not in a:
            k = "rank_agreement_with_people"; print(f"| {name} | {a[k]} | {b[k]} | | | | | {minutes} |"); continue
        print(f"| {name} | {p(a['accuracy'])} | {p(b['accuracy'])} | {p(b['own_exam_accuracy'])} | {p(b['alone_share'])} | {p(b['alone_accuracy'])} | {p(c.get('short', {}).get('accuracy'))} | {minutes} |")

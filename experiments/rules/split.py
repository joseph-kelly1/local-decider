"""Splits a human set in two: rules may be written while looking at "look"; "held" is only ever scored.
Texts that were already printed while working out the idea are forced into "look"."""
import json, random
from pathlib import Path
F = Path(__file__).parent.parent / "deberta/data"
SETS = {"complaints": ("complaints", [("money transfer", "bank account"), ("debt collection", "credit report")]),
        "asks": ("decide-what-kind-of-answer-a-question-wa", [("thing", "description"), ("place", "thing"), ("person", "thing")])}
lines = lambda p: [json.loads(x) for x in open(p) if x.strip()]
def load(name):
    rows = [r for r in lines(F / f"fresh/human_{name}.jsonl") if len(r["text"]) <= 3000]; old = {}
    for r in lines(F / f"{SETS[name][0]}.ceiling.jsonl"):
        for i, a in enumerate(r["answers"]): old[r["first"] + i] = a
    return rows, [old[i] for i in range(len(rows))]
def split(name):
    rows, old = load(name); seen = set()
    for a, b in SETS[name][1]: seen |= set([i for i, r in enumerate(rows) if r["label"] == a and old[i] == b][:7])
    seen |= {0}
    look, held = [], []
    for label in sorted({r["label"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r["label"] == label]; random.Random(5).shuffle(ids)
        ids.sort(key=lambda i: i not in seen); half = max(len(ids) // 2, sum(i in seen for i in ids)); look += ids[:half]; held += ids[half:]
    assert not seen & set(held); return sorted(look), sorted(held)
if __name__ == "__main__":
    from collections import Counter
    for n in SETS:
        rows, old = load(n); look, held = split(n); print(f"\n#### {n}: look {len(look)}, held {len(held)}")
        groups = {}
        for i in look:
            if rows[i]["label"] != old[i]: groups.setdefault((rows[i]["label"], old[i]), []).append(rows[i]["text"][:260])
        for (a, b), t in sorted(groups.items(), key=lambda x: -len(x[1]))[:9]:
            print(f"\n== people {a} | Gemma {b}: {len(t)}"); [print(" -", x) for x in t[:9]]

"""Which answers get mixed up, and is the teacher's plan or the small model to blame? python3 mistakes.py <folder in data/sprint> ..."""
import json, sys
from collections import Counter
from pathlib import Path
D = Path(__file__).parent / "data/sprint"
for n in sys.argv[1:]:
    ex = [json.loads(l) for l in open(D / n / "exam.jsonl")]; got = json.load(open(D / n / "exam.json")); c, of = Counter(), Counter()
    for r, s in zip(ex, got):
        for k, q in r["questions"].items(): of[q["answer"]] += 1; p = max(s[k], key=s[k].get); c[q["answer"], p] += p != q["answer"]
    print(n, "wrong", sum(c.values()), "of", len(ex), [(f"{a} -> {b}", x) for (a, b), x in c.most_common(9) if x])

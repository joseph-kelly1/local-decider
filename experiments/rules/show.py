"""Results on the held half, all finished seeds together, with a 95% interval for the change (texts resampled, seeds kept together)."""
import json, random
from pathlib import Path
from split import load, split
D = Path(__file__).parent / "data"
for name in ("complaints", "asks"):
    rows, _ = load(name); held = split(name)[1]; got = {}
    for how in ("before", "answers", "rewritten"):
        runs = [json.loads(f.read_text()) for f in sorted(D.glob(f"{name}.{how}.?.json"))]
        got[how] = [sum(r["right"][i] for r in runs) / len(runs) for i in range(len(held))]
        line = f"{name:11}{how:10} {100 * sum(got[how]) / len(held):.1f}%  runs {[round(100 * sum(r['right']) / len(held), 1) for r in runs]}"
        if how != "before":
            d = [a - b for a, b in zip(got[how], got["before"])]; R = random.Random(0)
            b = sorted(100 * sum(R.choices(d, k=len(d))) / len(d) for _ in range(4000)); line += f"  change {100 * sum(d) / len(d):+.1f} ({b[100]:+.1f} to {b[-100]:+.1f})"
        print(line)
    for k in sorted({rows[i]["label"] for i in held}):
        ids = [n for n, i in enumerate(held) if rows[i]["label"] == k]; print(f"    {k:15}", *(f"{100 * sum(got[h][n] for n in ids) / len(ids):4.0f}" for h in got))

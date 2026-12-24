"""Compare rules for the 'decide alone' cutoff on finished projects: what each allows on people's examples (aim: 95% right)."""
import json, math
from local_decider import report
from local_decider.run import projects_dir
from local_decider.store import read_json, read_lines


def fit(lines, slack, least):
    ranked, best, right = sorted(lines, key=lambda j: -j["sure"]), None, 0
    for n, j in enumerate(ranked, 1):
        right += j["right"]; p = right / (n + 1)
        if n >= least and p - slack * math.sqrt(p * (1 - p) / n) >= .95: best = j["sure"]
    return best


for name, human in (("commands-quick", "commands"), ("commands-quick-v2", "commands"), ("commands-full", "commands"), ("spam-quick", "spam"), ("spam-quick-v2", "spam"), ("bank-full", "bank")):
    f = projects_dir() / name; task = read_json(f / "task.json"); q = task["questions"][0]["id"]
    people = [{"text": r["text"], "answers": {q: r["label"]}, "clear": {q: True}} for r in map(json.loads, open(f"experiments/m1/data/human_{human}.jsonl"))]
    sets = {"tuning": read_lines(f / "tuning.rows.jsonl"), "exam": read_lines(f / "exam.rows.jsonl"), "human": people}
    files = {"tuning": "tuning", "exam": "exam", "human": f"human_{human}"}
    raw = {k: read_json(f / f"{files[k]}.trained.json")["rows"] for k in sets}
    t = report.fit_temperature(task, sets["tuning"], raw["tuning"])
    lines = {k: report.judged(task, sets[k], raw[k], t) for k in sets}
    print(f"{name:18} n={len(sets['tuning'])}", end="")
    for slack in (0, 1, 1.64):
        c = fit(lines["tuning"], slack, 20); print(f" | slack {slack}:", end="")
        for k in ("exam", "human"):
            a = [j for j in lines[k] if c is not None and j["sure"] >= c]
            print(f" {k} alone {len(a)/len(lines[k]):.0%} right {report.pct(report.share(a))}", end="")
    print()

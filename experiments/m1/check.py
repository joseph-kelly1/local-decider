"""How close is a project's own score to the real one? Scores its models on human-labelled examples.
    . ./env.sh; python3 check.py <project> <human set> [gpu]        human set: spam, commands, formality or bank"""
import json, random, sys
from pathlib import Path
from local_decider import engine, examples, report
from local_decider.run import projects_dir
from local_decider.store import read_json, write_json, write_jsonl

name, human = sys.argv[1:3]
gpu = int(sys.argv[3]) if len(sys.argv) > 3 else 1
D = Path(__file__).parent / "data"
folder = projects_dir() / name
task, choice, card = (read_json(folder / f"{f}.json") for f in ("task", "choice", "scorecard"))
q = task["questions"][0]
rows = [json.loads(l) for l in open(D / f"human_{human}.jsonl")]
ordinal = human == "formality"
if not ordinal:
    lost = {r["label"] for r in rows} - set(examples.names(q))
    assert not lost, f"the plan lacks these human labels: {lost}"
write_jsonl(folder / f"human_{human}.jsonl", [examples.record(task, r["text"], None if ordinal else {q["id"]: r["label"]}) for r in rows])


def ranks(x):
    order, out = sorted(range(len(x)), key=x.__getitem__), [0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]: j += 1
        for k in order[i:j + 1]: out[k] = (i + j) / 2
        i = j + 1
    return out


def spearman(a, b):
    a, b = ranks(a), ranks(b); m = (len(a) - 1) / 2
    return sum((x - m) * (y - m) for x, y in zip(a, b)) / (sum((x - m) ** 2 for x in a) * sum((y - m) ** 2 for y in b)) ** .5


models = [m for m in ("untrained", "trained", "short") if m in choice["all"]]
out, hits = {"project": name, "human": human, "n": len(rows)}, {}
for m in models:
    scores = folder / f"human_{human}.{m}.json"
    if not scores.exists():
        source = folder / f"human_{human}.jsonl"
        if m == "short":     # option names only
            source = folder / f"human_{human}.short.jsonl"
            write_jsonl(source, [examples.shorten(json.loads(l)) for l in open(folder / f"human_{human}.jsonl")])
        engine.score(engine.START if m == "untrained" else folder / "model", [(source, scores)], gpu, folder / "engine.log")
    s, c = read_json(scores)["rows"], choice["all"][m]
    if ordinal:
        level = [sum(i * v for i, v in enumerate(report.softmax(report.by_name(q, x[q["id"]]), c["temperature"]).values())) for x in s]
        out[m] = {"rank_agreement_with_people": round(spearman(level, [r["label"] for r in rows]), 3)}
        continue
    lines = report.judged(task, [{"text": r["text"], "answers": {q["id"]: r["label"]}, "clear": {q["id"]: True}} for r in rows], s, c["temperature"])
    x = report.measure(lines, c["cutoffs"][q["id"]])
    hits[m] = [j["right"] for j in lines]
    out[m] = {k: round(x[k], 3) for k in ("accuracy", "margin", "alone_share", "calibration_error")} | {"alone_accuracy": x["alone_accuracy"] and round(x["alone_accuracy"], 3),
              "calibration_error_T1": round(report.calibration_error(report.judged(task, [{"text": r["text"], "answers": {q["id"]: r["label"]}, "clear": {q["id"]: True}} for r in rows], s, 1.0)), 3), "temperature": round(c["temperature"], 2)}
    out[m]["by_label"] = {l: round(sum(j["right"] for j in lines if j["answer"] == l) / sum(j["answer"] == l for j in lines), 2) for l in examples.names(q)}
    own = report.measure(report.judged(task, [json.loads(l) for l in open(folder / "exam.rows.jsonl")], read_json(folder / f"exam.{m}.json")["rows"], c["temperature"]), c["cutoffs"][q["id"]])
    out[m]["own_exam_accuracy"], out[m]["own_exam_alone_accuracy"], out[m]["own_tuning_accuracy"] = round(own["accuracy"], 3), own["alone_accuracy"] and round(own["alone_accuracy"], 3), round(c["accuracy"], 3)
if len(hits) >= 2:
    d = [a - b for a, b in zip(hits["trained"], hits["untrained"])]; R = random.Random(0)
    b = sorted(sum(R.choices(d, k=len(d))) / len(d) for _ in range(2000)); out["gain"] = [round(x, 3) for x in (sum(d) / len(d), b[50], b[1949])]
write_json(D / f"check_{name}_{human}.json", out); print(json.dumps(out))

"""Does training with option names only make a model that is as good with short input, which is faster without a GPU?
    . ./env.sh; python3 short.py <project> <human set> <names|mixed> <gpu>
names: every practice example has names only. mixed: half have names only, half keep their descriptions."""
import json, random, sys
from pathlib import Path
from local_decider import engine, report
from local_decider.run import MODES, projects_dir
from local_decider.store import read_json, write_json, write_jsonl

name, human, kind, gpu = sys.argv[1:4] + [int(sys.argv[4])]
folder, D = projects_dir() / name, Path(__file__).parent / "data"
task, q = read_json(folder / "task.json"), read_json(folder / "task.json")["questions"][0]
load = lambda f: [json.loads(l) for l in open(f)]
out = folder / f"short_{kind}"; out.mkdir(exist_ok=True)


def short(r):
    qs = {k: {**v, "criteria": dict.fromkeys(v["criteria"])} for k, v in r["questions"].items()}
    return {**r, "questions": qs}


R = random.Random(0)
write_jsonl(out / "practice.jsonl", [short(r) if kind == "names" or R.random() < .5 else r for r in load(folder / "practice.jsonl")])
sets = {"tuning_short": [short(r) for r in load(folder / "tuning.jsonl")], "human_short": [short(r) for r in load(folder / f"human_{human}.jsonl")],
        "tuning_long": load(folder / "tuning.jsonl"), "human_long": load(folder / f"human_{human}.jsonl")}
for k, rows in sets.items(): write_jsonl(out / f"{k}.jsonl", rows)
if not (out / "model").exists():
    s = MODES[read_json(folder / "run.json")["mode"]]
    engine.train(out / "practice.jsonl", out / "model", gpu, 16, s["epochs"], s["rate"], 1, out / "engine.log", print)
engine.score(out / "model", [(out / f"{k}.jsonl", out / f"{k}.new.json") for k in sets], gpu, out / "engine.log")
engine.score(folder / "model", [(out / f"{k}.jsonl", out / f"{k}.usual.json") for k in sets], gpu, out / "engine.log")
hits, result = {}, {"project": name, "trained_with": kind}
for m in ("usual", "new"):
    for length in ("short", "long"):
        rows = sets[f"human_{length}"]
        got = read_json(out / f"human_{length}.{m}.json")["rows"]
        hits[m, length] = [max(g[q["id"]], key=g[q["id"]].get) == r["questions"][q["id"]]["label"] for g, r in zip(got, rows)]
        result[f"{m} model, {length} input"] = round(sum(hits[m, length]) / len(rows), 4)
for a, b in ((("new", "short"), ("usual", "long")), (("new", "short"), ("usual", "short"))):
    d = [x - y for x, y in zip(hits[a], hits[b])]; boot = sorted(sum(R.choices(d, k=len(d))) / len(d) for _ in range(2000))
    result[f"{a} minus {b}"] = [round(x, 4) for x in (sum(d) / len(d), boot[50], boot[1949])]
write_json(D / f"short_{name}_{kind}.json", result); print(json.dumps(result))

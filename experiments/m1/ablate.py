"""Retrain on the saved examples of a project in different ways, to see what a change did.
    . ./env.sh; python3 ablate.py <gpu> <human set> <project>:<long|mixed|both>:<seed> ...
long: full descriptions. mixed: every second example has option names only. both: every example in both forms."""
import json, sys
from pathlib import Path
from local_decider import engine, examples, report
from local_decider.run import MODES, projects_dir
from local_decider.store import read_json, read_lines, write_jsonl

gpu, human = int(sys.argv[1]), sys.argv[2]
log = Path(__file__).parent / "data" / "ablate.jsonl"
for job in sys.argv[3:]:
    name, form, seed = job.split(":")
    folder = projects_dir() / name
    out = folder / f"ablate_{form}_{seed}"; out.mkdir(exist_ok=True)
    task = read_json(folder / "task.json"); q = task["questions"][0]
    s = {**MODES[read_json(folder / "run.json")["mode"]]}
    full = [examples.record(task, r["text"], r["answers"], r["shares"]) for r in read_lines(folder / "practice.rows.jsonl")]
    rows = {"long": full, "mixed": [examples.shorten(r) if i % 2 else r for i, r in enumerate(full)], "both": full + [examples.shorten(r) for r in full]}[form]
    write_jsonl(out / "practice.jsonl", rows)
    people = [json.loads(l) for l in open(folder / f"human_{human}.jsonl")]
    exam = [examples.record(task, r["text"], r["answers"]) for r in read_lines(folder / "exam.rows.jsonl")]
    sets = {"human": people, "human_short": [examples.shorten(r) for r in people], "exam": exam}
    for k, v in sets.items(): write_jsonl(out / f"{k}.jsonl", v)
    if not (out / "model").exists():
        engine.train(out / "practice.jsonl", out / "model", gpu, 16, s["epochs"], s["rate"], int(seed), out / "engine.log", lambda m: None)
    engine.score(out / "model", [(out / f"{k}.jsonl", out / f"{k}.json") for k in sets], gpu, out / "engine.log")
    result = {"project": name, "form": form, "seed": int(seed)}
    for k, v in sets.items():
        got = read_json(out / f"{k}.json")["rows"]
        hits = [max(g[q["id"]], key=g[q["id"]].get) == (str(r["questions"][q["id"]]["label"]).lower() if q["type"] == "yes_no" else r["questions"][q["id"]]["label"]) for g, r in zip(got, v)]
        result[k] = round(sum(hits) / len(hits), 4)
    with open(log, "a") as f: f.write(json.dumps(result) + "\n")
    print(json.dumps(result), flush=True)

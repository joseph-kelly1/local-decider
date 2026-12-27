"""Check a project whose options come with each input.
    . ../m1/env.sh; export LOCAL_DECIDER_HOME=$PWD/data/home; python3 check.py <project> <set> [gpu]
Sets: cosmos (600 questions answered by people), minecraft12 (12 hand-written situations, three option orders each, of which situation 9 has the same one twice), and
always blind: the project's own exam with the input left out, which shows how far the options alone give the answer away."""
import json, sys
from pathlib import Path
from local_decider import engine, examples, report
from local_decider.run import projects_dir
from local_decider.store import read_json, read_lines, write_json, write_jsonl

name, which = sys.argv[1:3]
gpu = int(sys.argv[3]) if len(sys.argv) > 3 else 1
D = Path(__file__).parent
folder = projects_dir() / name
task, choice = read_json(folder / "task.json"), read_json(folder / "choice.json")
if which == "cosmos":
    rows = [{**r, "right": [r["label"]]} for r in read_lines(D / "data" / "human_cosmos.jsonl")]
else:
    rows = read_json(D / "minecraft12.json")
exam = read_lines(folder / "exam.rows.jsonl")
sets = {which: rows, "blind": [{"text": "(no input)", "options": r["options"], "right": [r["answers"]["pick"]]} for r in exam]}
for s, rs in sets.items():
    write_jsonl(folder / f"check_{s}.jsonl", [examples.record(task, r["text"], {"pick": r["right"][0]}, options=r["options"]) for r in rs])
out = {"project": name}
for m in [m for m in ("untrained", "trained") if m in choice["all"]]:
    engine.score(engine.START if m == "untrained" else folder / "model", [(folder / f"check_{s}.jsonl", folder / f"check_{s}.{m}.json") for s in sets], gpu, folder / "engine.log")
    c = choice["all"][m]
    for s, rs in sets.items():
        lines = report.judged(task, [{**r, "answers": {"pick": r["right"][0]}, "clear": {"pick": True}} for r in rs], read_json(folder / f"check_{s}.{m}.json")["rows"], c["temperature"])
        for j, r in zip(lines, rs): j["right"] = j["pick"] in r["right"]
        x = report.measure(lines, c["cutoffs"]["pick"])
        out[f"{s} {m}"] = {k: x[k] and round(x[k], 3) for k in ("n", "accuracy", "margin", "most_common", "alone_share", "alone_accuracy", "calibration_error")}
        if s == "minecraft12": out[f"{s} {m}"]["cases"] = {str(n): sum(j["right"] for j, r in zip(lines, rs) if r["case"] == n) for n in range(1, 13)}
write_json(D / "data" / f"check_{name}_{which}.json", out); print(json.dumps(out, indent=1))

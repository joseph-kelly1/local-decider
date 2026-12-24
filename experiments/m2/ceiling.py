"""Is the small model or the teacher's examples the limit? Trains on questions from Cosmos QA's training half, written and
answered by people, and scores the result on the same 600 as check.py. No story appears in both.
    . ../m1/env.sh; export LOCAL_DECIDER_HOME=$PWD/data/home; python3 ceiling.py <how many> <gpu>"""
import csv, json, random, sys, time
from pathlib import Path
from local_decider import engine, examples, report
from local_decider.run import projects_dir
from local_decider.store import read_json, read_lines, write_jsonl
n, gpu = int(sys.argv[1]), int(sys.argv[2])
D = Path(__file__).parent / "data"
out = D / "ceiling"; out.mkdir(exist_ok=True)
task = read_json(projects_dir() / "stories2" / "task.json")      # the same question wording as the project's
used = {r["context"].strip() for r in csv.DictReader(open(D / "cosmos.csv", encoding="utf-8"))}
rows = [r for r in csv.DictReader(open(D / "cosmos_train.csv", encoding="utf-8")) if r["context"].strip() not in used]
random.Random(1).shuffle(rows)
recs = []
for r in rows:
    options = [" ".join(r[f"answer{i}"].split()) for i in range(4)]
    if len({o.lower() for o in options}) == 4 and len(recs) < n:
        recs.append(examples.record(task, f"{r['context'].strip()}\n\nQuestion: {r['question'].strip()}", {"pick": options[int(r["label"])]}, options=options))
write_jsonl(out / f"train{n}.jsonl", recs)
start = time.time()
engine.train(out / f"train{n}.jsonl", out / f"model{n}", gpu, 16, 2, 6e-5, 1, out / f"{n}.log", print)
human = read_lines(D / "human_cosmos.jsonl")
write_jsonl(out / f"exam{n}.jsonl", [examples.record(task, r["text"], {"pick": r["label"]}, options=r["options"]) for r in human])
engine.score(out / f"model{n}", [(out / f"exam{n}.jsonl", out / f"scores{n}.json")], gpu, out / f"{n}.log")
lines = report.judged(task, [{**r, "answers": {"pick": r["label"]}, "clear": {"pick": True}} for r in human], read_json(out / f"scores{n}.json")["rows"])
print(json.dumps({"trained on": n, "right": round(report.share(lines), 3), "margin": round(report.margin(report.share(lines), len(lines)), 3), "minutes": round((time.time() - start) / 60)}))

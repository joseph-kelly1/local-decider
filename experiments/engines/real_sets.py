"""Practice sets made of real messages for bench.py: 300 per task, none of them in the exam. "<task>-people" has people's
answers. "<task>-real" has Gemma's answers to the same messages (three votes), which is what an owner's own unlabelled messages would give.
    . ../m1/env.sh; python3 real_sets.py [people]            # "people": only the first kind, which needs no teacher"""
import json, random, sys, tarfile, zipfile
from pathlib import Path
from local_decider import examples
from local_decider.run import Run
from local_decider.store import read_json, read_lines, write_jsonl
from local_decider.teacher import Ollama
HERE = Path(__file__).parent; EX = HERE.parent; PROJECTS = EX / "m1" / "data" / "home" / "projects"; R = random.Random(5)
NAMES = {"alarm": "alarms", "calendar": "calendar", "email": "email", "lists": "lists", "music": "music", "news": "news", "iot": "smart home", "takeaway": "takeaway", "transport": "transport", "weather": "weather"}
clinc = json.load(open(EX / "m0/data/clinc.json"))["train"]
massive = [json.loads(l) for l in tarfile.open(EX / "m1/data/massive.tar.gz").extractfile("1.0/data/en-US.jsonl")]
sms = [l.split("\t", 1) for l in zipfile.ZipFile(EX / "m1/data/sms.zip").read("SMSSpamCollection").decode("utf-8").splitlines()]
pools = {"bank": [(t, l.replace("_", " ")) for t, l in clinc], "commands": [(r["utt"], NAMES[r["scenario"]]) for r in massive if r["partition"] == "train" and r["scenario"] in NAMES],
         "spam": [(t, "yes" if l == "spam" else "no") for l, t in sms]}
t = Ollama("gemma4:26b-a4b")
for name, pool in pools.items():
    p = PROJECTS / f"final-{name}"; task = read_json(p / "task.json"); exam = {r["text"].lower() for r in read_lines(EX / f"m1/data/human_{name}.jsonl")}
    qid = task["questions"][0]["id"]; known = examples.names(task["questions"][0])
    pool = sorted({(x, l) for x, l in pool if x.lower() not in exam and l in known}); R.shuffle(pool)
    rows = pool[:300] if name != "spam" else [r for l in ("yes", "no") for r in [x for x in pool if x[1] == l][:150]]
    R.shuffle(rows); write_jsonl(HERE / f"data/{name}-people.jsonl", [examples.record(task, x, {qid: l}) for x, l in rows])
    print(name, len(rows), "of", len(pool), "options", len(known), flush=True)
    if sys.argv[1:] == ["people"]: continue
    votes = examples.label_all(t, task, [x for x, _ in rows], HERE / f"data/{name}.votes.jsonl", 21, lambda m: None)
    got = [Run.settled(task, v) for v in votes]; write_jsonl(HERE / f"data/{name}-real.jsonl", [examples.record(task, x, s["answers"], s["shares"]) for (x, _), s in zip(rows, got)])
    print("  Gemma same as people", round(sum(s["answers"][qid] == l for (_, l), s in zip(rows, got)) / len(rows), 3), flush=True)

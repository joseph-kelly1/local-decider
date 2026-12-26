"""Is it the practice examples or the small model that holds complaints back? Practice on real complaints with the topic their writers chose.
    python3 complaints.py build ; . ../m1/env.sh; python3 complaints.py <examples> <gpu>
Texts that share 40% of their words or more with an exam text are left out: many people send the same template letter."""
import json, random, sys
from collections import Counter
from pathlib import Path
from local_decider import engine, examples
from local_decider.store import read_json, read_lines, write_json, write_jsonl
D = Path(__file__).parent / "data"; W = D / "complaints-people"; W.mkdir(exist_ok=True); EACH = 111
exam = [r for r in read_lines(D / "fresh/human_complaints.jsonl") if len(r["text"]) <= 3000]
if sys.argv[1] == "build":
    ns = {"__file__": __file__}; exec(open(Path(__file__).parent / "humans.py").read().split('save("complaints"')[0], ns)      # its names and helpers, without its work
    pool = sorted({(ns["clean"](r["Consumer complaint narrative"]), ns["NAMES"][r["Product"]]) for r in ns["table"](D / "fresh/cfpb/2025.zip") if r["Product"] in ns["NAMES"]})
    all_exam = [examples.tokens(r["text"]) for r in read_lines(D / "fresh/human_complaints.jsonl")]; labels = {}
    for t, l in pool: labels.setdefault(t, set()).add(l)
    pool = [(t, l) for t, l in pool if len(labels[t]) == 1 and 5 < len(t.split()) and len(t) <= 3000]; random.Random(11).shuffle(pool); rows, seen, near = [], [], 0
    for name in sorted(ns["NAMES"].values()):
        have = 0
        for t, l in pool:
            if l != name: continue
            w = examples.tokens(t)
            if examples.is_copy(w, all_exam, .4): near += 1; continue
            if examples.is_copy(w, seen): continue
            seen.append(w); rows.append({"text": t, "label": l, "place": have}); have += 1
            if have == EACH: break
    write_jsonl(W / "pool.jsonl", rows); print(len(rows), Counter(r["label"] for r in rows), "left out as near-copies of the exam:", near, "characters:", sum(len(r["text"]) for r in rows) // len(rows)); sys.exit()
many, gpu = int(sys.argv[1]), int(sys.argv[2]); w = W / str(many); w.mkdir(exist_ok=True); task = read_json(D / "home/projects/complaints/task.json"); q = task["questions"][0]["id"]
rows = [r for r in read_lines(W / "pool.jsonl") if r["place"] < many // 9]; random.Random(4).shuffle(rows); rec = lambda r: examples.record(task, r["text"], {q: r["label"]})
write_jsonl(w / "practice.jsonl", [examples.shorten(rec(r)) if i % 2 and examples.can_be_short(task) else rec(r) for i, r in enumerate(rows)]); write_jsonl(w / "exam.jsonl", [rec(r) for r in exam])
if not (w / "model").exists(): engine.train(w / "practice.jsonl", w / "model", gpu, 15, "large", engine.epochs(len(rows)), 1, w / "log.txt", print)
engine.score(w / "model", [(w / "exam.jsonl", w / "exam.json")], gpu, w / "log.txt")
picks = [max(s[q], key=s[q].get) for s in read_json(w / "exam.json")["rows"]]; right = [a == r["label"] for a, r in zip(picks, exam)]; write_json(w / "right.json", right); write_json(w / "picks.json", picks)
print(json.dumps({"examples": len(rows), "right": round(100 * sum(right) / len(right), 1), "of": len(right), "train_s": read_json(w / "model/decider.json")["seconds"]}), flush=True)

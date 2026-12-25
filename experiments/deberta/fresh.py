"""Both engines on the same practice examples, checked on fresh sets labelled by people (humans.py).
    . ../m1/env.sh; export LOCAL_DECIDER_HOME=$PWD/data/home; python3 fresh.py <project> <human set> <deberta or kev> <gpu>
"deberta" scores the project's own finished model. "kev" trains the old engine (its code at commit efeb081, unpacked in data/kev-app) on
the project's practice set, with that version's settings, and scores it. SEED=2 or SIZE=base trains again instead of using the finished model. Sets: complaints, comments, politeness, stories."""
import json, os, sys, time
from pathlib import Path
name, human, kind, gpu = sys.argv[1:4] + [int(sys.argv[4])]; HERE = Path(__file__).parent; D = HERE / "data"
if kind == "kev": sys.path.insert(0, str(D / "kev-app"))
from local_decider import engine, examples, report
from local_decider.run import projects_dir
from local_decider.store import append_line, read_json, read_lines, write_jsonl
folder = projects_dir() / name; task = read_json(folder / "task.json"); q = task["questions"][0]; seed, size = int(os.environ.get("SEED", 1)), os.environ.get("SIZE", "large"); again = seed > 1 or size != "large"; w = D / (f"{name}-{kind}" + (f"-{seed}{size}" if again else "")); w.mkdir(exist_ok=True); log = w / "log.txt"
rows = read_lines(D / f"fresh/human_{human}.jsonl"); scale = q["type"] == "scale"; out = {"project": name, "set": human, "engine": kind, "seed": seed, "size": size, "n": len(rows)}
rows = [r for r in rows if len(r["text"]) <= 3000]; out["too_long_left_out"] = out["n"] - len(rows)       # both engines refuse texts over 1,024 tokens
picking = q["type"] == "pick"
if not scale and not picking: assert not {r["label"] for r in rows} - set(examples.names(q)), "the plan lacks some of people's answers"
tune, practice = read_lines(folder / "tuning.rows.jsonl"), read_lines(folder / "practice.rows.jsonl"); rec = lambda rs, soft=False: [examples.record(task, r["text"], r["answers"], r["shares"] if soft else None, *([r["options"]] if picking else [])) for r in rs]
write_jsonl(w / "human.jsonl", [examples.record(task, r["text"], None if scale else {q["id"]: r["label"]}, None, *([r["options"]] if picking else [])) for r in rows])
if kind == "kev":
    p = rec(practice, True); p += [examples.shorten(r) for r in p] if examples.can_be_short(task) else []
    write_jsonl(w / "practice.jsonl", p); write_jsonl(w / "tune.jsonl", rec(tune)); start = time.time()
    if not (w / "model").exists(): engine.train(w / "practice.jsonl", w / "model", gpu, 16, 2, 6e-5, seed, log, print); out["train_s"] = round(time.time() - start)
    engine.score(w / "model", [(w / "tune.jsonl", w / "tune.json"), (w / "human.jsonl", w / "human.json")], gpu, log); tuned = read_json(w / "tune.json")["rows"]; untrained = engine.START
elif again:
    write_jsonl(w / "practice.jsonl", [examples.shorten(r) if i % 2 and examples.can_be_short(task) else r for i, r in enumerate(rec(practice, True))]); write_jsonl(w / "tune.jsonl", rec(tune))
    engine.train(w / "practice.jsonl", w / "model", gpu, 16, size, engine.epochs(len(practice)), seed, log, print); out["train_s"] = read_json(w / "model/decider.json")["seconds"]
    engine.score(w / "model", [(w / "tune.jsonl", w / "tune.json"), (w / "human.jsonl", w / "human.json")], gpu, log); tuned = read_json(w / "tune.json")["rows"]; untrained = size
    import shutil; shutil.rmtree(w / "model")
else:
    engine.score(folder / "model", [(w / "human.jsonl", w / "human.json")], gpu, log); tuned = read_json(folder / "tuning.trained.json")["rows"]; untrained = read_json(folder / "run.json")["size"]; out["train_s"] = read_json(folder / "model/decider.json")["seconds"]
engine.score(untrained, [(w / "human.jsonl", w / "before.json")], gpu, log)


def ranks(x):
    order, r, i = sorted(range(len(x)), key=x.__getitem__), [0] * len(x), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]: j += 1
        for k in order[i:j + 1]: r[k] = (i + j) / 2
        i = j + 1
    return r


def agree(a, b):
    a, b = ranks(a), ranks(b); m = (len(a) - 1) / 2
    return round(sum((x - m) * (y - m) for x, y in zip(a, b)) / (sum((x - m) ** 2 for x in a) * sum((y - m) ** 2 for y in b)) ** .5, 3)


t = report.fit_temperature(task, tune, tuned); by = getattr(report, "by_name", lambda q, s: s); human_rows = [{"text": r["text"], "answers": {q["id"]: r["label"]}, "clear": {q["id"]: True}, **({"options": r["options"]} if picking else {})} for r in rows]
for when, scores in (("before", read_json(w / "before.json")["rows"]), ("after", read_json(w / "human.json")["rows"])):
    if scale:
        out[when] = {"agreement": agree([sum(i * p for i, p in enumerate(report.softmax(by(q, s[q["id"]]), t).values())) for s in scores], [r["label"] for r in rows])}; continue
    lines = report.judged(task, human_rows, scores, t); cut = report.fit_cutoff(report.judged(task, tune, tuned, t)); m = report.measure(lines, cut)
    out[when] = {"right": round(100 * m["accuracy"], 1), "margin": round(100 * m["margin"], 1)} | ({"alone": round(100 * m["alone_share"], 1), "alone_right": m["alone_accuracy"] and round(100 * m["alone_accuracy"], 1), "calibration": round(100 * m["calibration_error"], 1)} if when == "after" else {})
    if when == "after": write_jsonl(w / "hits.jsonl", [{"right": j["right"], "sure": j["sure"]} for j in lines])
append_line(D / "fresh.jsonl", out); print(json.dumps(out), flush=True)

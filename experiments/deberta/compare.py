"""Train DeBERTa on exactly the practice sets Kev had, and score it on answers from people.
    . ../m1/env.sh; python3 compare.py <set> <gpu or cpu> [name=value ...]
sets: commands, spam, bank, cosmos300 and others, <task>-real, <task>-people. Results are added to data/results.jsonl."""
import json, shutil, subprocess, sys, time
from pathlib import Path
from local_decider import engine, report
from local_decider.store import append_line, read_json, read_lines, write_jsonl
HERE = Path(__file__).parent; D = HERE / "data"; EX = HERE.parent; P = EX / "m1/data/home/projects"; C = EX / "m2/data/ceiling"
DEFAULTS = {"model": "large", "epochs": 0, "rate": 0., "room": 8192, "freeze": 1, "lean": 0, "cap_gb": 0., "most_options": 0, "seed": 1, "save_every": 600, "n": 300, "keep": 0, "bare": 0, "exam": ""}


def rows(path, n=None):
    """Kev's examples in the new format."""
    out = []
    for r in read_lines(path)[:n]:
        if "text" in r: out.append(r); continue
        (qid, q), = r["questions"].items(); word = {"true": "yes", "false": "no"} if q["type"] == "noul" else {}; w = lambda k: word.get(k, k)
        new = {"ask": q["instructions"], "options": {w(k): v for k, v in q["criteria"].items()}, "answer": w(str(q["label"]).lower() if q["type"] == "noul" else q["label"])}
        if isinstance(q.get("target"), dict): new["target"] = {w(k): v for k, v in q["target"].items()}
        out.append({"text": r["state"], "questions": {qid: new}})
    return out


def data(name, n):
    if name.startswith("cosmos"):
        return rows(C / (f"train{name[6:]}.jsonl" if name[6:].isdigit() else name[7:] + ".jsonl")), rows(C / "dev.jsonl"), rows(C / "exam300.jsonl")
    name, _, kind = name.partition("-"); p = P / f"final-{name}"
    return rows(EX / f"engines/data/{name}-{kind}.jsonl" if kind else p / "practice.jsonl", n), rows(p / "tuning.jsonl"), rows(p / f"human_{name}.jsonl")


def judged(rs, scores, t):
    out = []
    for r, s in zip(rs, scores):
        (qid, q), = r["questions"].items(); p = report.softmax(s[qid], t); k = max(p, key=p.get)
        out.append({"p": p, "answer": q["answer"], "sure": p[k], "right": k == q["answer"]})
    return out


def sums(tune, st, exam, se):
    t = min((t for t in report.GRID if t >= .999), key=lambda t: report.log_loss(judged(tune, st, t)))
    a, b = judged(tune, st, t), judged(exam, se, t); cut = report.fit_cutoff(a); alone = [j for j in b if cut is not None and j["sure"] >= cut]; pc = lambda x: x and round(100 * x, 1)
    return {"right": pc(report.share(b)), "tuning": pc(report.share(a)), "alone": pc(len(alone) / len(b)), "alone_right": pc(report.share(alone)), "loss": round(report.log_loss(b), 3), "calibration": pc(report.calibration_error(b)), "temp": round(t, 2)}


def bare(rs): return [{**r, "questions": {k: {**q, "options": dict.fromkeys(q["options"])} for k, q in r["questions"].items()}} for r in rs]


if __name__ == "__main__":
    name, where = sys.argv[1:3]; a = dict(DEFAULTS); a |= {k: type(a[k])(v) for k, v in (x.split("=") for x in sys.argv[3:])}
    practice, tune, exam = data(name, a["n"])
    if a["exam"]:       # fresh questions (humans.py)
        exam = [{"text": r["text"], "questions": {"pick": {"ask": exam[0]["questions"]["pick"]["ask"], "options": dict.fromkeys(r["options"]), "answer": r["label"]}}} for r in read_lines(D / f"fresh/human_{a['exam']}.jsonl")]
    gpu = None if where == "cpu" else int(where); options = max(len(q["options"]) for r in practice for q in r["questions"].values())
    a["epochs"] = a["epochs"] or (4 if len(practice) > 600 or options > 20 else 8); a["rate"] = a["rate"] or (2e-5 if a["model"] == "large" else 3e-5)
    if a["bare"]: practice = [r if i % 2 else bare([r])[0] for i, r in enumerate(practice)]
    tag = f"{name}-" + "_".join(f"{k}{v}" for k, v in a.items() if v != DEFAULTS[k]); w = D / tag; w.mkdir(parents=True, exist_ok=True)
    for n, rs in (("practice", practice), ("tune", tune), ("exam", exam)): write_jsonl(w / f"{n}.jsonl", rs)
    start = time.time(); run = lambda *x: engine._run([engine.WORKER, *map(str, x)], gpu, w / "log.txt"); dev = "cpu" if gpu is None else "cuda"; line = {"set": name, "device": dev, **a}
    try:
        run("train", json.dumps({"data": str(w / "practice.jsonl"), "out": str(w / "model"), "device": dev, **{k: a[k] for k in ("model", "epochs", "rate", "room", "freeze", "lean", "cap_gb", "most_options", "seed", "save_every")}}))
        info = read_json(w / "model/decider.json"); line |= {"train_s": info["seconds"], "peak_gb": info["peak_gb"]}
        sets = [("tune", tune), ("exam", exam)]
        if a["bare"]:
            for n, rs in list(sets): write_jsonl(w / f"{n}.bare.jsonl", bare(rs)); sets.append((n + ".bare", bare(rs)))
        run("score", w / "model", dev, *[x for n, _ in sets for x in (w / f"{n}.jsonl", w / f"{n}.json")])
        got = [read_json(w / f"{n}.json")["rows"] for n, _ in sets]; line |= sums(tune, got[0], exam, got[1]) | {"ms": round(read_json(w / "exam.json")["ms_each"])}
        if a["bare"]: line["names_only"] = sums(tune, got[2], exam, got[3])
    except engine.EngineError as e: line["failed"] = f"{type(e).__name__}: {str(e)[:150]}"
    if not a["keep"]: shutil.rmtree(w / "model", ignore_errors=True)
    append_line(D / "results.jsonl", line); print(json.dumps({k: v for k, v in line.items() if k not in DEFAULTS or v != DEFAULTS[k]}), flush=True)

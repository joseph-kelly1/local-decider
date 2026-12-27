"""Tries cheaper ways to train the small model, scored on people's labels. Loads the model once for each run.
    . ../m1/env.sh; CUDA_VISIBLE_DEVICES=0 $LOCAL_DECIDER_ENGINE fast.py <sets> <name=value,...> [<name=value,...> ...]      results: data/fast.jsonl"""
import json, random, sys, time
from pathlib import Path
HERE = Path(__file__).parent; EX = HERE.parent; sys.path.insert(0, str(EX.parent / "local_decider"))
import torch, engine_worker as w
from attention import library, quick
B = EX / "deberta/data"; P = B / "home/projects"
def folder(d): return d / "practice.jsonl", d / "tune.jsonl", d / "exam.jsonl"
SETS = {"commands": folder(B / "commands-epochs8_rate2e-05"), "spam": folder(B / "spam-epochs8_rate2e-05"), "bank": folder(B / "bank-epochs8_rate2e-05_most_options10"),
        "bankreal": folder(B / "bank-real-epochs4_rate2e-05_most_options10"),
        "comments": (P / "comments2/practice.jsonl", P / "comments2/tuning.jsonl", B / "comments2-deberta/human.jsonl"), "complaints": (P / "complaints/practice.jsonl", P / "complaints/tuning.jsonl", B / "complaints-deberta/human.jsonl"),
        "asks": (EX / "rules/data/home" / "projects/asks-plain-1/practice.jsonl", EX / "rules/data/home" / "projects/asks-plain-1/tuning.jsonl", EX / "rules/data/home" / "projects/asks-plain-1/held.jsonl"),
        "asks1200": (EX / "rules/data/home" / "projects/asks-plain-1-1200/practice.jsonl", EX / "rules/data/home" / "projects/asks-plain-1-1200/tuning.jsonl", EX / "rules/data/home" / "projects/asks-plain-1/held.jsonl")}
SETS |= {"asks1200": (SETS["asks1200"][0], SETS["asks"][1], SETS["asks"][2]), "complaintsreal": (P / "complaints-same/practice.jsonl", *SETS["complaints"][1:]), "commentsfound": (P / "comments2-found/practice.jsonl", *SETS["comments"][1:]),
         "commandsreal": (B / "commands-real-epochs8_rate2e-05_most_options10/practice.jsonl", *SETS["commands"][1:]), "spamreal": (B / "spam-real-epochs8_rate2e-05/practice.jsonl", *SETS["spam"][1:])}
SETS |= {f"{k}+opus": (HERE / f"data/relabel/{k}.jsonl", *v[1:]) for k, v in SETS.items()}
BASE = {"model": "large", "device": "cuda", "epochs": 8, "rate": 2e-5, "seed": 1, "room": 8192, "freeze": True, "lean": False, "cap_gb": 0, "most_options": 10, "batch": 8, "quick": 0, "half": 0, "nodrop": 0, "below": 0, "hard": 0}


def right(m, rs):
    pairs = [m.pairs(r) for r in rs]; flat = iter(m.scores([p for ps in pairs for p in ps])); ok = []
    for r, ps in zip(rs, pairs):
        for q, s in zip(r["questions"].values(), w.by_question(r, [next(flat) for _ in ps]).values()): ok.append(max(s, key=s.get) == q["answer"])
    return round(100 * sum(ok) / len(ok), 1)


def run(name, given):
    a = BASE | given; rs, tune, exam = [w.read(p) for p in SETS[name]]; random.seed(a["seed"]); torch.manual_seed(a["seed"]); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    began = time.time(); m = w.Model(a["model"], "cuda"); loaded = time.time() - began
    quick(m.net, torch, bool(a["half"])) if a["quick"] else library(m.net)
    before = right(m, exam) if a.get("before") else None
    m.net.train(); start = time.time()
    if a["nodrop"]:
        for x in m.net.modules():
            if type(x).__name__ == "DisentangledSelfAttention": x.dropout.p = 0.
    tr = w.Trainer(m, a)
    if a["below"]:      # the lowest layers stay as they are
        for x in m.net.deberta.encoder.layer[:a["below"]]: x.requires_grad_(False)
        tr.params = [p for p in m.net.parameters() if p.requires_grad]; tr.opt = torch.optim.AdamW(tr.params, lr=0., weight_decay=.01, fused=True)
    ids = [m.pairs(r) for r in rs]; per = -(-len(rs) // a["batch"]); steps = a["epochs"] * per; m_pairs, m.pairs = m.pairs, lambda r: ids[r["n"]]
    for i, r in enumerate(rs): r["n"] = i
    for n in range(steps):
        e, at = divmod(n, per); order = random.Random(f"{a['seed']}/{e}").sample(range(len(rs)), len(rs))[at * a["batch"]:(at + 1) * a["batch"]]; rng = random.Random(f"{a['seed']}/{n}")
        tr.step([w.prepared(ids[i], rs[i], rng, a["most_options"]) for i in order], a["rate"] * min((n + 1) / max(1, .1 * steps), (steps - n) / (.9 * steps)))
    torch.cuda.synchronize(); took = time.time() - start; m.pairs = m_pairs; m.net.eval(); t = time.time()
    out = {"set": name, **given, "train_s": round(took, 1), "exam": right(m, exam), "tune": right(m, tune), "score_s": round(time.time() - t, 1), "load_s": round(loaded, 1), "gb": round(torch.cuda.max_memory_reserved() / 2**30, 1), "room_end": tr.room, "steps": steps}
    if before: out["before"] = before
    with open(HERE / "data/fast.jsonl", "a") as f: f.write(json.dumps(out) + "\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    for text in sys.argv[2:]:
        given = {k: type(BASE.get(k, 0))(float(v)) if k != "model" else v for k, v in (x.split("=") for x in text.split(",") if x)}
        for name in sys.argv[1].split(","): run(name, given)

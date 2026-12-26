"""The training half of sprint.py, started right away so that the model is loaded by the time the examples are there.
Reads one line of JSON: {"rows": file, "out": folder, "exam": file or null, ...settings of rotate.py}. Prints what happens and when."""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parents[1] / "local_decider"), str(HERE)]
import random, torch, engine_worker as w, rotate as r
from collections import Counter
say = lambda **x: print(json.dumps({"at": round(time.time(), 1), **x}), flush=True)
m = w.Model("large", "cuda")
for x in m.net.modules():
    if type(x).__name__ == "DisentangledSelfAttention": x.dropout.p = 0.
say(ready=True); a = json.loads(sys.stdin.readline()); a = r.A | a; rows = w.read(a["rows"]); h = r.Halves(m, a["keep"]); ids = [[r.shorter(p, m.tok.sep_token_id, a['cut']) for p in m.pairs(x)] for x in rows]
it = iter(h.lower([p for ps in ids for p in ps], a["score"])); kept = [[next(it) for _ in ps] for ps in ids]; say(lower=True); first = [p.detach().clone() for p in h.params]; mean = [torch.zeros_like(p) for p in h.params]; m.net.train()
order = random.Random(a["seed"]).sample(range(len(rows)), len(rows)); own = [None] * len(rows)
def again():
    with torch.no_grad(): [p.copy_(f) for p, f in zip(h.params, first)]
for f in range(a["folds"]):
    away = order[f::a["folds"]]; gone = set(away); stay = [i for i in order if i not in gone]; again(); r.fit(h, [rows[i] for i in stay], [kept[i] for i in stay], a, a["seed"])
    with torch.no_grad(): [x.add_(p, alpha=1 / a["folds"]) for x, p in zip(mean, h.params)]
    got = iter(h.scores([p for i in away for p in kept[i]], a["score"]))
    for i in away: own[i] = {k: {n: next(got) for n in q["options"]} for k, q in rows[i]["questions"].items()}
say(tested=True)
with torch.no_grad(): [p.copy_(x) for p, x in zip(h.params, mean)]      # the average of the rotation's models is as good as another one trained on everything
del kept; m.net.eval(); out = Path(a["out"]); out.mkdir(parents=True, exist_ok=True)
json.dump(own, open(out / "own.json", "w")); m.net.half().save_pretrained(out / "model"); m.tok.save_pretrained(out / "model"); say(model=True)
if a.get("exam"):
    m.net.float(); ex = w.read(a["exam"]); ps = [m.pairs(x) for x in ex]; it = iter(h.scores(h.lower([p for x in ps for p in x], a["score"]), a["score"])); picks = [{k: {n: next(it) for n in q["options"]} for k, q in x["questions"].items()} for x in ex]; json.dump(picks, open(out / "exam.json", "w"))
    say(exam=True, gb=round(torch.cuda.max_memory_reserved() / 2**30, 1))

"""Many trainings, one model. Trains the usual rotation several times with other seeds, then compares on people's answers: one rotation (the app today), the average of the weights of all of
them, all of them voting (needs them all, so only to compare), and one model that learned from the group's answers on the whole pool, where Gemma's labels are too few or shaky.
    CUDA_VISIBLE_DEVICES=0 $LOCAL_DECIDER_ENGINE group.py <practice variant> <rotations> <this one of> <how many> <set,set>      -> data/said.jsonl"""
import json, random, sys, time
import train
from train import rotate, w, HERE
import torch
# <practice variant> "pool": see there
variant, rounds, me, of, names = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(",")[int(sys.argv[3])::int(sys.argv[4])]
a = rotate.A | {"cut": 96, "last": 0}


def go(name):
    t0 = time.time(); rows, exam = w.read(HERE / f"data/mix/{name}.{variant}.jsonl"), w.read(HERE / f"data/mix/{name}.exam.jsonl"); pool = w.read(HERE / f"data/mix/{name}.pool.jsonl"); m = w.Model("large", "cuda")
    for x in m.net.modules():
        if type(x).__name__ == "DisentangledSelfAttention": x.dropout.p = 0.
    h = rotate.Halves(m, a["keep"]); m.net.train(); first = [p.detach().clone() for p in h.params]
    def low(rs, cut=0):
        ids = [[rotate.shorter(p, m.tok.sep_token_id, cut) for p in m.pairs(r)] for r in rs]; it = iter(h.lower([p for ps in ids for p in ps], a["score"])); return [[next(it).cpu() for _ in ps] for ps in ids]
    def up(kept):       # the lower half's results wait in ordinary memory
        return [x.cuda(non_blocking=True) for x in kept]
    def put(values):
        with torch.no_grad(): [p.copy_(x) for p, x in zip(h.params, values)]
    def shares(rs, kept):       # each option's probability
        out, i = [], 0
        while i < len(rs):
            some = kept[i:i + 64]; flat = iter(h.scores(up([x for ks in some for x in ks]), a["score"]))
            for r, ks in zip(rs[i:i + 64], some): out.append(torch.tensor([next(flat) for _ in ks]).softmax(-1))
            i += 64
        return out
    options = [list(next(iter(r["questions"].values()))["options"]) for r in (exam[0],)][0]
    def note(way, ps):
        said = [options[int(p.argmax())] for p in ps]; json.dump({"set": f"{name}-{variant}-{way}", "seed": 1, "exam": f"data/mix/{name}.exam.jsonl", "said": said}, f := open(HERE / "data/said.jsonl", "a")); f.write("\n"); f.close()
        tags = [next(iter(r["questions"].values()))["answer"] for r in exam]; print(name, way, f"{100 * sum(x == y for x, y in zip(said, tags)) / len(tags):.1f} by the tags, {time.time() - t0:.0f} s", flush=True)
    class Lazy(list):      # fit() takes the texts of one batch at a time
        def __getitem__(self, i): return up(super().__getitem__(i))
    def rotation(rs, kept, seed, **more):
        mean = [torch.zeros_like(p) for p in h.params]; order = random.Random(seed).sample(range(len(rs)), len(rs))
        for f in range(3):
            away = set(order[f::3]); stay = [i for i in order if i not in away]; put(first); rotate.fit(h, [rs[i] for i in stay], Lazy(kept[i] for i in stay), a | more, seed)
            with torch.no_grad(): [x.add_(p, alpha=1 / 3) for x, p in zip(mean, h.params)]
        return mean
    kept, ke, kp = low(rows, a["cut"]), low(exam), low(pool, a["cut"]); torch.cuda.empty_cache()
    if variant == "pool":      # every member practises on other texts: "parts", each on its own quarter; "halves", each on another half
        order = random.Random(7).sample(range(len(pool)), len(pool)); some = lambda k, s: random.Random(s).sample(order, len(order) // 2)
        for way, lists in (("parts", [order[k::4] for k in range(4)]), ("halves", [some(k, 100 + k) for k in range(rounds)])):
            whole, votes, teach = [torch.zeros_like(p, device="cpu") for p in h.params], [0] * len(exam), [0] * len(pool); seen = [0] * len(pool)
            for k, which in enumerate(lists):
                put(first); rotate.fit(h, [pool[i] for i in which], Lazy(kp[i] for i in which), a, k + 1); e = shares(exam, ke); votes = [v + x for v, x in zip(votes, e)]; mine = set(which)
                if k == 0: note(f"{way}-one", e)
                for i, x in enumerate(shares(pool, kp)):       # only members that didn't practise on a text say what it is
                    if i not in mine: teach[i] = teach[i] + x; seen[i] += 1
                with torch.no_grad(): [x.add_(p.cpu(), alpha=1 / len(lists)) for x, p in zip(whole, h.params)]
            put(whole); note(f"{way}-weights", shares(exam, ke)); note(f"{way}-voting", votes); new = []
            for r, v, n in zip(pool, teach, seen):
                k, q = next(iter(r["questions"].items())); g = {o: (.5 * float(v[i]) / n if n else 0) + (.5 if n else 1) * (o == q["answer"]) for i, o in enumerate(q["options"])}; new.append({**r, "questions": {k: {**q, "target": g}}})
            put(rotation(new, kp, 1, most_options=0)); note(f"{way}-taught", shares(exam, ke))
        return
    whole = [torch.zeros_like(p, device="cpu") for p in h.params]; votes = [0] * len(exam); teach = [0] * len(pool)
    for s in range(1, rounds + 1):
        mean = rotation(rows, kept, s); put(mean); e = shares(exam, ke); votes = [v + x for v, x in zip(votes, e)]; teach = [v + x for v, x in zip(teach, shares(pool, kp))]
        with torch.no_grad(): [x.add_(p.cpu()) for x, p in zip(whole, mean)]
        if s in (1, 2, rounds):
            if s == 1: note("one", e)
            else: put([x / s for x in whole]); note(f"weights{s}", shares(exam, ke)); note(f"voting{s}", votes)
    # one model that learns from the group: its answers and, half and half, Gemma's
    new = []
    for r, v in zip(pool, teach):
        k, q = next(iter(r["questions"].items())); g = {o: .5 * float(x) / rounds + .5 * (o == q["answer"]) for o, x in zip(q["options"], v)}; new.append({**r, "questions": {k: {**q, "target": g}}})
    put(rotation(new, kp, 1, most_options=0)); note("taught", shares(exam, ke))


for name in names:
    try: go(name)
    except Exception as e: print("FAILED", name, repr(e)[:400], flush=True)
    torch.cuda.empty_cache()

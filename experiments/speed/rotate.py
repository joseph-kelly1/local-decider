"""The fast way as a whole: work out the lower layers once, then train and test in rotation, then train the final model on everything.
    . ../m1/env.sh; CUDA_VISIBLE_DEVICES=0 $LOCAL_DECIDER_ENGINE rotate.py <sets of fast.py> <name=value,...> ...        results: data/rotate.jsonl
"own" is the score from the rotation (every example is judged by a model that never saw it), "exam" is people's labels."""
import copy, json, random, sys, time
from pathlib import Path
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parents[1] / "local_decider")); sys.path.insert(0, str(HERE))
import torch, engine_worker as w
from fast import SETS
SETS |= {d.name: (d / "practice.jsonl", d / "exam.jsonl", d / "exam.jsonl") for d in (HERE / "data/sprint").glob("*") if (d / "exam.jsonl").exists()}       # what sprint.py made, trained again
A = {"keep": 12, "folds": 3, "epochs": 3, "batch": 32, "rate": 5e-5, "most_options": 4, "seed": 1, "room": 6144, "score": 16384, "cut": 0, "rows": 0, "last": 1}      # last=0: leave out the final model on everything, which the app doesn't make


class Halves:
    """The network cut in two: the lower layers stay as they are, so their result is kept; the upper ones learn."""
    def __init__(self, m, keep):
        self.m, self.net, self.keep = m, m.net, keep; e = m.net.deberta.encoder
        for x in (m.net.deberta.embeddings, e.rel_embeddings, e.LayerNorm, *e.layer[:keep]): x.requires_grad_(False)
        self.top = [*e.layer[keep:], m.net.pooler, m.net.classifier]; self.params = [p for x in self.top for p in x.parameters()]
        with torch.no_grad(), torch.autocast("cuda", torch.float16): self.rel = e.get_rel_embedding()

    def layers(self, x, mask, some):
        for l in some: x, _ = l(x, mask, relative_pos=self.none, rel_embeddings=self.rel)
        return x
    none = None

    def mask(self, sizes, n): m = torch.arange(n, device="cuda")[None] < torch.tensor(sizes, device="cuda")[:, None]; return (m[:, None, None] & m[:, None, :, None]), m

    @torch.no_grad()
    def lower(self, pairs, room):
        order, out, at = sorted(range(len(pairs)), key=lambda i: -len(pairs[i])), [None] * len(pairs), 0
        with torch.autocast("cuda", torch.float16):
            while at < len(order):
                part = order[at:at + max(1, room // len(pairs[order[at]]))]; n = len(pairs[part[0]]); sizes = [len(pairs[i]) for i in part]
                ids = torch.tensor([pairs[i] + [0] * (n - len(pairs[i])) for i in part], device="cuda"); full, m = self.mask(sizes, n)
                x = self.layers(self.net.deberta.embeddings(input_ids=ids, token_type_ids=torch.zeros_like(ids), mask=m), full, self.net.deberta.encoder.layer[:self.keep]).half()
                for i, row, s in zip(part, x, sizes): out[i] = row[:s].clone()
                at += len(part)
        return out

    def upper(self, some):
        n = max(map(len, some)); full, _ = self.mask([len(s) for s in some], n)
        with torch.autocast("cuda", torch.float16):
            z = self.net.classifier(self.net.dropout(self.net.pooler(self.layers(torch.nn.utils.rnn.pad_sequence(some, batch_first=True).float(), full, self.net.deberta.encoder.layer[self.keep:]))))
        return z[:, self.m.yes].float() - z[:, self.m.no].float()

    @torch.no_grad()
    def scores(self, some, room):
        self.net.eval(); order, out, at = sorted(range(len(some)), key=lambda i: -len(some[i])), [0.] * len(some), 0
        while at < len(order):
            part = order[at:at + max(1, room // len(some[order[at]]))]
            for i, z in zip(part, self.upper([some[i] for i in part]).tolist()): out[i] = z
            at += len(part)
        self.net.train(); return out


def fit(h, rows, kept, a, seed):
    """rows: [(names, shares)], kept: [the lower layers' result for every option]"""
    torch.manual_seed(seed); opt = torch.optim.AdamW(h.params, lr=0., weight_decay=.01, fused=True); scaler = torch.amp.GradScaler("cuda"); per = -(-len(rows) // a["batch"]); steps = a["epochs"] * per; losses = []
    for n in range(steps):
        e, at = divmod(n, per); order = random.Random(f"{seed}/{e}").sample(range(len(rows)), len(rows))[at * a["batch"]:(at + 1) * a["batch"]]; rng = random.Random(f"{seed}/{n}"); got = [w.prepared(kept[i], rows[i], rng, a["most_options"]) for i in order]
        groups, size = [], 0
        for g in sorted(got, key=lambda g: max(map(len, g[0]))):
            need = max(map(len, g[0]))
            if groups and need * (size + len(g[0])) <= a["room"]: groups[-1].append(g); size += len(g[0])
            else: groups.append([g]); size = len(g[0])
        for g in groups:
            z = h.upper([p for x in g for p in x[0]]); sizes = [s for x in g for s in x[1]]; goal = torch.zeros(len(sizes), max(sizes)); 
            for r, t in enumerate(t for x in g for t in x[2]): goal[r, :len(t)] = torch.tensor(t)
            table = torch.nn.utils.rnn.pad_sequence(z.split(sizes), batch_first=True, padding_value=-1e4)
            scaler.scale(-(goal.to(z.device) * table.log_softmax(-1)).sum() / len(got)).backward()
        for x in opt.param_groups: x["lr"] = a["rate"] * min((n + 1) / max(1, .1 * steps), (steps - n) / (.9 * steps))
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(h.params, 1.); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)


def shorter(p, sep, most):
    """Only the first `most` tokens of the text itself; the question and the option stay whole."""
    end = p.index(sep); return p if not most or end <= most else p[:most] + p[end:]


def right(rows, flat):
    flat = iter(flat); ok = []
    for r in rows:
        for q in r["questions"].values(): s = {n: next(flat) for n in q["options"]}; ok.append(max(s, key=s.get) == q["answer"])
    return ok


def run(name, given):
    a = A | given; rows, tune, exam = [w.read(p) for p in SETS[name]]; rows = rows[:a["rows"] or None]; torch.cuda.reset_peak_memory_stats(); t0 = time.time(); m = w.Model("large", "cuda"); load = time.time() - t0
    for x in m.net.modules():
        if type(x).__name__ == "DisentangledSelfAttention": x.dropout.p = 0.
    t = time.time(); h = Halves(m, a["keep"]); ids = [[shorter(p, m.tok.sep_token_id, a['cut']) for p in m.pairs(r)] for r in rows]; flat = h.lower([p for ps in ids for p in ps], a["score"]); it = iter(flat); kept = [[next(it) for _ in ps] for ps in ids]; torch.cuda.synchronize(); lower = time.time() - t
    first = [p.detach().clone() for p in h.params]; mean = [torch.zeros_like(p) for p in h.params]; m.net.train(); t = time.time(); own = {}; order = random.Random(a["seed"]).sample(range(len(rows)), len(rows))
    before = sum(right(rows, h.scores([p for ps in kept for p in ps], a["score"]))) / len(rows)
    def again():
        with torch.no_grad(): [p.copy_(f) for p, f in zip(h.params, first)]
    for f in range(a["folds"]):
        away = order[f::a["folds"]]; stay = [i for i in order if i not in set(away)]; again(); fit(h, [rows[i] for i in stay], [kept[i] for i in stay], a, a["seed"])
        with torch.no_grad(): [x.add_(p, alpha=1 / a["folds"]) for x, p in zip(mean, h.params)]
        for i, ok in zip(away, right([rows[i] for i in away], h.scores([p for i in away for p in kept[i]], a["score"]))): own[i] = ok
    torch.cuda.synchronize(); rot = time.time() - t; t = time.time(); again(); a["last"] and fit(h, rows, kept, a, a["seed"]); torch.cuda.synchronize(); final = time.time() - t; del kept, flat
    ex = [m.pairs(r) for r in exam]; low = h.lower([p for ps in ex for p in ps], a["score"]); got = right(exam, h.scores(low, a["score"]))
    with torch.no_grad(): [p.copy_(x) for p, x in zip(h.params, mean)]
    both = right(exam, h.scores(low, a["score"])); blend = {}
    for much in (0, .25, .5, .75, 1.25):      # the weights this far from the untrained ones to the trained ones
        with torch.no_grad(): [p.copy_(f + much * (x - f)) for p, f, x in zip(h.params, first, mean)]
        blend[much] = round(100 * sum(right(exam, h.scores(low, a["score"]))) / len(exam), 1)
    del low
    out = {"set": name, **given, "exam": round(100 * sum(got) / len(got), 1), "average": round(100 * sum(both) / len(both), 1), "own": round(100 * sum(own.values()) / max(1, len(own)), 1), "before_own": round(100 * before, 1), "blend": blend, "n": len(rows), "load_s": round(load, 1), "lower_s": round(lower, 1), "rotate_s": round(rot, 1), "final_s": round(final, 1), "gb": round(torch.cuda.max_memory_reserved() / 2**30, 1)}
    with open(HERE / "data/rotate.jsonl", "a") as f: f.write(json.dumps(out) + "\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    for text in sys.argv[2:]:
        for name in sys.argv[1].split(","): run(name, {k: type(A[k])(float(v)) for k, v in (x.split("=") for x in text.split(",") if x)})

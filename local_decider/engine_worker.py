"""Runs inside the engine's own Python environment (PyTorch and transformers), started by engine.py.

    python engine_worker.py score <model> <device> <in.jsonl> <out.json> [<in> <out> ...]
    python engine_worker.py decide <model> <device>       one JSON record per line in, its raw scores out
    python engine_worker.py train <settings as JSON>      with "held" in rotation, see rotate()

<model> is a finished model's folder, or "large" or "base" for an untrained one.

How it decides: the model reads the text together with ONE option and gives a single number for how well they fit. That is
repeated for every option, and the numbers are compared. Nothing in it can produce text.

A record: {"text": ..., "questions": {id: {"ask": ..., "options": {name: meaning or null}, "answer": name, "target": {name: share}}}}
Only training needs "answer"; "target" replaces it when the teacher was split.
"""
import json
import os
import random
import signal
import sys
import threading
import time
import types

SIZES = {"large": ("MoritzLaurer/deberta-v3-large-zeroshot-v2.0-c", "b2730f16019076bb0009481121efbe4705e0e378"),
         "base": ("MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c", "bddf8c5411c34ac3565e16e04384fd68b2618dda")}
MAX_INPUT = 1024          # tokens in the text, the question and one option together. Longer is an error, never cut
SCORE_TOKENS = {"cuda": 16384, "cpu": 2048}       # how much is read at once when scoring
STOP = []                 # filled when somebody asked to stop


class TooLong(ValueError):
    pass


class Model:
    def __init__(self, source, device):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        where = {"pretrained_model_name_or_path": source} if source not in SIZES else dict(zip(("pretrained_model_name_or_path", "revision"), SIZES[source]))
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(**where)
        self.tok.model_max_length = 10**6       # this model knows only distances between words, so nothing ends at 512; pairs() checks the length
        # 32-bit: the saved weights are 16-bit, and training those directly doesn't work
        self.net = AutoModelForSequenceClassification.from_pretrained(**where, dtype=torch.float32).to(device).eval()
        labels = {name: i for i, name in self.net.config.id2label.items()}
        self.yes, self.no = labels["entailment"], labels["not_entailment"]
        quicker(self.net, torch)
        self.room = SCORE_TOKENS[device]

    def pairs(self, record):
        """Token ids for every option of every question, in order."""
        out = []
        for q in record["questions"].values():
            for name, meaning in q["options"].items():
                ids = self.tok(record["text"], f"{q['ask']} {name}: {meaning}" if meaning else f"{q['ask']} {name}")["input_ids"]
                if len(ids) > MAX_INPUT:
                    raise TooLong(f"the text is too long: with one option it is {len(ids)} tokens, and the most is {MAX_INPUT} (about {MAX_INPUT * 3 // 4} words)")
                out.append(ids)
        return out

    def forward(self, pairs):
        t, longest = self.torch, max(map(len, pairs))
        ids = t.tensor([p + [self.tok.pad_token_id] * (longest - len(p)) for p in pairs], device=self.device)
        mask = t.tensor([[1] * len(p) + [0] * (longest - len(p)) for p in pairs], device=self.device)
        with t.autocast("cuda", t.float16, enabled=self.device == "cuda"):
            z = self.net(input_ids=ids, attention_mask=mask).logits
        return z[:, self.yes].float() - z[:, self.no].float()

    def scores(self, pairs):
        """One number per pair. Pairs of about the same length are read together, as many as fit."""
        t, order, out, at = self.torch, sorted(range(len(pairs)), key=lambda i: -len(pairs[i])), [0.0] * len(pairs), 0
        with t.inference_mode():
            while at < len(order):
                part = order[at:at + max(1, self.room // len(pairs[order[at]]))]
                try:
                    got = self.forward([pairs[i] for i in part]).tolist()
                except (t.OutOfMemoryError, RuntimeError, MemoryError) as error:
                    if len(part) == 1 or not full(error):
                        raise
                    t.cuda.empty_cache()
                    self.room //= 2
                    continue
                for i, z in zip(part, got):
                    out[i] = z
                at += len(part)
        return out


def quicker(net, torch):
    """Work out the attention in a cheaper way with the same result. The library compares every word with all 512 relative
    positions, twice in each layer, though a text of 60 words only has 119 of them. This compares with those alone. It also keeps
    less for learning, so that long texts fit (experiments/speed)."""
    from transformers.models.deberta_v2 import modeling_deberta_v2 as library
    known = {}

    @torch.inference_mode(False)      # what is kept here is used for learning too
    def places(n, layer, device):
        """Which relative positions a text of n tokens has, and which one belongs to each pair of tokens. Both ways round."""
        if n not in known:
            if len(known) > 300:
                known.clear()
            one = torch.empty(1, n, 1, device=device)
            apart, most = library.build_relative_position(one, one, layer.position_buckets, layer.max_relative_positions)[0], layer.pos_ebd_size
            known[n] = [(x + most).clamp(0, 2 * most - 1).unique(return_inverse=True) for x in (apart, -apart)]
        return known[n]

    def forward(self, hidden_states, attention_mask, output_attentions=False, query_states=None, relative_pos=None, rel_embeddings=None):
        b, n, _ = hidden_states.shape
        heads, d = self.num_attention_heads, self.attention_head_size
        split = lambda x: x.view(*x.shape[:-1], heads, d).transpose(-3, -2)
        q, k, v = split(self.query_proj(hidden_states if query_states is None else query_states)), split(self.key_proj(hidden_states)), split(self.value_proj(hidden_states))
        (there, to), (back, fro) = places(n, self, hidden_states.device)
        apart, scale = self.pos_dropout(rel_embeddings), (3 * d) ** .5
        fit = q @ (k / scale).transpose(-1, -2)
        fit = fit + (q @ (split(self.key_proj(apart[there])) / scale).transpose(-1, -2)).gather(-1, to.expand(b, heads, n, n))
        fit = fit + (k @ (split(self.query_proj(apart[back])) / scale).transpose(-1, -2)).gather(-1, fro.expand(b, heads, n, n)).transpose(-1, -2)
        fit = fit.masked_fill(~attention_mask.bool(), torch.finfo(fit.dtype).min)
        with torch.autocast(fit.device.type, enabled=False):      # stays in 16 bits on a graphics card
            share = self.dropout(torch.softmax(fit, -1))
        return (share @ v).transpose(1, 2).reshape(b, n, heads * d), share if output_attentions else None
    for part in net.modules():
        if isinstance(part, library.DisentangledSelfAttention) and part.share_att_key and part.relative_attention and set(part.pos_att_type) == {"c2p", "p2c"}:
            part.forward = types.MethodType(forward, part)


def full(error):
    """Was this because there is no more memory, on the graphics card or in the computer?"""
    return isinstance(error, MemoryError) or "out of memory" in str(error).lower() or "allocate memory" in str(error).lower() or "bad_alloc" in str(error) or "could not create a primitive" in str(error)


def by_question(record, scores):
    scores = iter(scores)
    return {qid: {name: next(scores) for name in q["options"]} for qid, q in record["questions"].items()}


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def score_file(model, source, target):
    records, start = read(source), time.perf_counter()
    pairs = [model.pairs(r) for r in records]
    flat = iter(model.scores([p for ps in pairs for p in ps]))
    rows = [by_question(r, [next(flat) for _ in ps]) for r, ps in zip(records, pairs)]
    seconds, single = time.perf_counter() - start, []
    for i in sorted(range(len(records)), key=lambda i: len(pairs[i][0]))[:: max(1, len(records) // 10)][:10]:     # one at a time, the way it is used
        began = time.perf_counter()
        model.scores(pairs[i])
        single.append(1000 * (time.perf_counter() - began))
    keep_scores(target, rows, seconds, sorted(single)[len(single) // 2])


def keep_scores(target, rows, seconds, ms):
    with open(target + ".part", "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "ms_each": ms, "seconds": round(seconds, 1)}, f)
    os.replace(target + ".part", target)


# --- training -----------------------------------------------------------------------------------------------------------

def lean_adam(torch, params, decay):
    """AdamW that keeps its notes in ordinary memory and brings them to the GPU one layer at a time. Saves two thirds of what
    training needs besides the model itself, for a little time."""
    class Lean(torch.optim.Optimizer):
        @torch.no_grad()
        def step(self, closure=None):
            for g in self.param_groups:
                for p in (p for p in g["params"] if p.grad is not None):
                    s = self.state[p]
                    if not s:
                        s["n"], s["m"], s["v"] = 0, torch.zeros_like(p, device="cpu").pin_memory(), torch.zeros_like(p, device="cpu").pin_memory()
                    s["n"] += 1
                    m, v = s["m"].to(p.device, non_blocking=True), s["v"].to(p.device, non_blocking=True)
                    m.lerp_(p.grad, .1)
                    v.mul_(.999).addcmul_(p.grad, p.grad, value=.001)
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                    p.addcdiv_(m / (1 - .9 ** s["n"]), (v / (1 - .999 ** s["n"])).sqrt_().add_(1e-8), value=-g["lr"])
                    s["m"].copy_(m)
                    s["v"].copy_(v)
    return Lean(params, {"lr": 0.0, "weight_decay": decay})


def grouped(batch, room):
    """Whole examples that fit in memory together. One that doesn't fit alone gets a group of its own."""
    out, size = [], 0
    for g in sorted(batch, key=lambda g: max(map(len, g[0]))):
        need = max(map(len, g[0]))      # sorted, so this is the longest so far
        if out and need * (size + len(g[0])) <= room:
            out[-1].append(g)
            size += len(g[0])
        else:
            out.append([g])
            size = len(g[0])
    return out


class Trainer:
    def __init__(self, model, a):
        self.m, self.t, self.a, t = model, model.torch, a, model.torch
        if a["cap_gb"]:       # pretend to be a smaller card
            t.cuda.set_per_process_memory_fraction(a["cap_gb"] / (t.cuda.get_device_properties(0).total_memory / 2**30))
        if a["freeze"]:       # the word list is a third of the model and hardly changes, so leave it alone
            model.net.deberta.embeddings.requires_grad_(False)
        self.params = [p for p in model.net.parameters() if p.requires_grad]
        self.opt = lean_adam(t, self.params, .01) if a["lean"] else t.optim.AdamW(self.params, lr=0.0, weight_decay=.01, fused=model.device == "cuda")
        self.scaler = t.amp.GradScaler("cuda", enabled=model.device == "cuda")
        self.room, self.redo = a["room"], False
        if a.get("redo"):
            self.recompute()

    def recompute(self):
        """Keep only each layer's result and work the rest out again when learning from it. Slower, but long texts need far less memory."""
        self.redo = True
        self.m.net.gradient_checkpointing_enable({"use_reentrant": False})

    def take_over(self, kept):
        """The optimizer's notes from a stopped training. The free memory may have changed since, so they can come from the other optimizer, which uses other names."""
        lean, names = self.a["lean"], {"step": "n", "exp_avg": "m", "exp_avg_sq": "v"}
        names = names if lean else {v: k for k, v in names.items()}
        state = {i: {names.get(k, k): x for k, x in s.items()} for i, s in kept["state"].items()}
        if lean:        # not with load_state_dict, which would move them to the graphics card
            self.opt.state.update({self.params[i]: {**s, "n": int(s["n"])} for i, s in state.items()})
        else:
            self.opt.load_state_dict({"state": {i: {**s, "step": self.t.tensor(float(s["step"]))} for i, s in state.items()}, "param_groups": self.opt.state_dict()["param_groups"]})

    def loss(self, scores, sizes, targets, total):
        """Compare the options of each question with each other."""
        out, at = 0, 0
        for size, target in zip(sizes, targets):
            out = out - (self.t.tensor(target, device=scores.device) * self.t.log_softmax(scores[at:at + size], -1)).sum() / total
            at += size
        return out

    def learn(self, group, total):
        """Add one group of examples to the gradient. Returns its loss."""
        pairs, sizes, targets = [p for g in group for p in g[0]], [s for g in group for s in g[1]], [x for g in group for x in g[2]]
        fits = max(1, self.room // max(map(len, pairs)))
        if len(pairs) <= fits:
            loss = self.loss(self.m.forward(pairs), sizes, targets, total)
            self.scaler.scale(loss).backward()
            return float(loss.detach())
        # Too many options to hold at once. Score them in parts, work out what each score should change by, then go
        # through the parts again to learn from that. The second pass repeats the first one's random choices.
        t, order = self.t, sorted(range(len(pairs)), key=lambda i: -len(pairs[i]))
        parts, states, scores = [order[i:i + fits] for i in range(0, len(order), fits)], [], [None] * len(pairs)
        with t.no_grad():
            for part in parts:
                states.append(t.cuda.get_rng_state() if self.m.device == "cuda" else t.get_rng_state())
                for i, z in zip(part, self.m.forward([pairs[i] for i in part])):
                    scores[i] = z
        scores = t.stack(scores).requires_grad_()
        loss = self.loss(scores, sizes, targets, total)
        loss.backward()
        for part, state in zip(parts, states):
            t.cuda.set_rng_state(state) if self.m.device == "cuda" else t.set_rng_state(state)
            self.scaler.scale((self.m.forward([pairs[i] for i in part]) * scores.grad[part]).sum()).backward()
        return float(loss.detach())

    def step(self, batch, rate):
        t = self.t
        while True:
            try:
                loss = sum(self.learn(g, len(batch)) for g in grouped(batch, self.room))
                break
            except (t.OutOfMemoryError, RuntimeError, MemoryError) as error:
                if not full(error):
                    raise
                self.opt.zero_grad(set_to_none=True)
                if self.room <= 256 and self.redo:
                    raise
            t.cuda.empty_cache()
            if self.room <= 512 and not self.redo:
                self.recompute()
                self.room = 4096
            self.room //= 2
            print(f"less at once: {self.room}{' (recomputing)' if self.redo else ''}", flush=True)
        for g in self.opt.param_groups:
            g["lr"] = rate
        self.scaler.unscale_(self.opt)
        t.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad(set_to_none=True)
        return loss


def prepared(pairs, record, rng, most):
    """(pairs, options per question, targets). With `most`, an example practises on its right answer and some of the others."""
    pairs, out, sizes, targets = iter(pairs), [], [], []
    for q in record["questions"].values():
        names, share = list(q["options"]), q.get("target") or {q["answer"]: 1.0}
        own = [next(pairs) for _ in names]
        keep = [i for i, n in enumerate(names) if n in share]
        others = [i for i in range(len(names)) if i not in keep]
        if most and len(names) > most:
            others = rng.sample(others, max(1, most - len(keep)))
        keep = sorted(keep + others)
        total = sum(share.values())
        out += [own[i] for i in keep]
        sizes.append(len(keep))
        targets.append([share.get(names[i], 0.0) / total for i in keep])
    return out, sizes, targets


def train(a):
    import torch
    records, saved, start = read(a["data"]), os.path.join(a["out"], "stopped.pt"), time.time()
    os.makedirs(a["out"], exist_ok=True)
    if os.path.exists(os.path.join(a["out"], "decider.json")):      # stopped after the training itself
        model = Model(a["out"], a["device"])
        return [score_file(model, source, target) for source, target in a.get("after", [])]
    random.seed(a["seed"])
    torch.manual_seed(a["seed"])
    model = Model(a["model"], a["device"])
    pairs = [model.pairs(r) for r in records]      # now, so that a text that is too long says so at once and not halfway
    model.net.train()
    for part in model.net.modules():        # forgetting parts of the attention at random costs a lot of memory and gained nothing
        if type(part).__name__ == "DisentangledSelfAttention":
            part.dropout.p = 0.0
    trainer = Trainer(model, a)
    batch = a.get("batch", 8)       # examples per step
    per_epoch = -(-len(records) // batch)
    steps, first, before = a["epochs"] * per_epoch, 0, 0.0
    if os.path.exists(saved):
        s = torch.load(saved, map_location="cpu", weights_only=True)
        model.net.load_state_dict(s["net"])
        trainer.take_over(s["opt"])
        trainer.scaler.load_state_dict(s["scaler"])
        torch.set_rng_state(s["rng"])
        if a["device"] == "cuda":
            torch.cuda.set_rng_state(s["cuda"])
        first, before, trainer.room = s["step"], s["seconds"], min(s["room"], a["room"])
        if s["redo"]:
            trainer.recompute()
        del s
        print(f"continuing at step {first}/{steps}", flush=True)
    kept, asked = time.time(), STOP
    for kind in (signal.SIGTERM, signal.SIGINT):        # asked to stop: save after this step, then end
        signal.signal(kind, lambda *_: asked.append(1))
    for n in range(first, steps):
        epoch, at = divmod(n, per_epoch)
        order = random.Random(f"{a['seed']}/{epoch}").sample(range(len(records)), len(records))[at * batch:(at + 1) * batch]
        rng = random.Random(f"{a['seed']}/{n}")
        loss = trainer.step([prepared(pairs[i], records[i], rng, a["most_options"]) for i in order], a["rate"] * min((n + 1) / (.1 * steps), (steps - n) / (.9 * steps)))
        try:
            print(f"step {n + 1}/{steps} loss {loss:.4f} seconds {before + time.time() - start:.0f}", flush=True)
        except OSError:     # nobody is listening any more: the program that started this one was killed
            asked.append(1)
        if (time.time() - kept > a["save_every"] or asked) and n + 1 < steps:
            torch.save({"net": model.net.state_dict(), "opt": trainer.opt.state_dict(), "scaler": trainer.scaler.state_dict(), "rng": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state() if a["device"] == "cuda" else None, "step": n + 1, "seconds": before + time.time() - start, "room": trainer.room, "redo": trainer.redo}, saved + ".part")
            os.replace(saved + ".part", saved)
            kept = time.time()
            if asked:
                sys.exit("paused; everything so far is saved")
    peak, ram = torch.cuda.max_memory_reserved() / 2**30 if a["device"] == "cuda" else 0, most_memory()
    room = trainer.room
    model.net.half().save_pretrained(a["out"])
    model.tok.save_pretrained(a["out"])
    if os.path.exists(saved):
        os.remove(saved)
    with open(os.path.join(a["out"], "decider.json"), "w", encoding="utf-8") as f:
        json.dump({"base": SIZES.get(a["model"], [a["model"]]), "seconds": round(before + time.time() - start, 1), "peak_gb": round(peak, 2), "peak_ram_gb": round(ram, 2), "settings": {k: v for k, v in a.items() if k not in ("data", "out", "after")}}, f, indent=1)
    if a.get("after"):      # the model is here already, so score it before it goes
        trainer = None
        model.net.float().eval()
        if a["device"] == "cuda":
            torch.cuda.empty_cache()
        for source, target in a["after"]:
            score_file(model, source, target)
    print(json.dumps({"trained": True, "peak_gb": round(peak, 2), "peak_ram_gb": round(ram, 2), "room": room}), flush=True)


# --- the fast way: in rotation, with the lower half kept as it is --------------------------------------------------------

class Halves:
    """The network cut in two. The lower half stays as it came, so what it makes of each text is worked out once and kept; only the
    upper half learns. In our tests that was as good as training everything (experiments/speed)."""

    def __init__(self, model, room):
        self.m, self.t, self.net, self.room = model, model.torch, model.net, room
        body = self.net.deberta.encoder
        half = len(body.layer) // 2
        for part in (self.net.deberta.embeddings, body.rel_embeddings, body.LayerNorm, *body.layer[:half]):
            part.requires_grad_(False)
        self.low, self.high = body.layer[:half], body.layer[half:]
        self.params = [p for part in (*self.high, self.net.pooler, self.net.classifier) for p in part.parameters()]
        with self.t.no_grad(), self.auto():
            self.near = body.get_rel_embedding()

    def auto(self):
        return self.t.autocast("cuda", self.t.float16, enabled=self.m.device == "cuda")

    def through(self, layers, x, sizes):
        inside = self.t.arange(x.shape[1], device=x.device)[None] < self.t.tensor(sizes, device=x.device)[:, None]
        mask = inside[:, None, None] & inside[:, None, :, None]
        for layer in layers:
            x, _ = layer(x, mask, relative_pos=None, rel_embeddings=self.near)
        return x

    def in_parts(self, items, room, work):
        """work(some items) -> one result for each. Longest first, about the same length together, fewer at once if memory runs out."""
        order, out, at = sorted(range(len(items)), key=lambda i: -len(items[i])), [None] * len(items), 0
        while at < len(order):
            part = order[at:at + max(1, room // len(items[order[at]]))]
            try:
                got = work([items[i] for i in part])
            except (self.t.OutOfMemoryError, RuntimeError, MemoryError) as error:
                if len(part) == 1 or not full(error):
                    raise
                self.t.cuda.empty_cache()
                room //= 2
                continue
            for i, x in zip(part, got):
                out[i] = x
            at += len(part)
        return out

    def lower(self, pairs):
        """What the lower half makes of each pair. Kept on the graphics card while there is plenty of room, else in ordinary memory."""
        def work(some):
            longest, sizes = len(some[0]), [len(p) for p in some]
            ids = self.t.tensor([p + [self.m.tok.pad_token_id] * (longest - len(p)) for p in some], device=self.m.device)
            with self.t.no_grad(), self.auto():
                inside = self.t.arange(longest, device=ids.device)[None] < self.t.tensor(sizes, device=ids.device)[:, None]
                x = self.through(self.low, self.net.deberta.embeddings(input_ids=ids, token_type_ids=self.t.zeros_like(ids), mask=inside), sizes).half()
            here = self.m.device == "cuda" and self.t.cuda.mem_get_info()[0] > self.keep_free
            return [(row[:n].clone() if here else row[:n].to("cpu", copy=True)) for row, n in zip(x, sizes)]
        return self.in_parts(pairs, self.m.room, work)
    keep_free = 9 * 2**30

    def upper(self, some):
        x = self.t.nn.utils.rnn.pad_sequence([s.to(self.m.device) for s in some], batch_first=True).float()
        with self.auto():
            z = self.net.classifier(self.net.dropout(self.net.pooler(self.through(self.high, x, [len(s) for s in some]))))
        return z[:, self.m.yes].float() - z[:, self.m.no].float()

    def scores(self, kept):
        def work(some):
            with self.t.no_grad():
                return self.upper(some).tolist()
        self.net.eval()
        try:
            return self.in_parts(kept, self.m.room, work)
        finally:
            self.net.train()

    def reset(self, values):
        with self.t.no_grad():
            for p, v in zip(self.params, values):
                p.copy_(v)

    def learn(self, records, kept, a, tell, stopped=None):
        """One training. kept: the lower half's results for every option of every record. stopped: where an earlier try got to."""
        t, cuda = self.t, self.m.device == "cuda"
        t.manual_seed(a["seed"])
        opt, scaler = t.optim.AdamW(self.params, lr=0.0, weight_decay=.01, fused=cuda), t.amp.GradScaler("cuda", enabled=cuda)
        per = -(-len(records) // a["batch"])
        steps = a["epochs"] * per
        if stopped:
            self.reset(stopped["net"])
            opt.load_state_dict(stopped["opt"])
            scaler.load_state_dict(stopped["scaler"])
            t.set_rng_state(stopped["rng"].cpu())
            if cuda:
                t.cuda.set_rng_state(stopped["cuda"].cpu())
        now = lambda n: {"net": [p.detach() for p in self.params], "opt": opt.state_dict(), "scaler": scaler.state_dict(), "rng": t.get_rng_state(), "cuda": t.cuda.get_rng_state() if cuda else None, "step": n}
        for n in range(stopped["step"] if stopped else 0, steps):
            epoch, at = divmod(n, per)
            order = random.Random(f"{a['seed']}/{epoch}").sample(range(len(records)), len(records))[at * a["batch"]:(at + 1) * a["batch"]]
            rng = random.Random(f"{a['seed']}/{n}")
            batch = [prepared(kept[i], records[i], rng, a["most_options"]) for i in order]
            while True:
                try:
                    loss = sum(self.group(g, len(batch), scaler) for g in grouped(batch, self.room))
                    break
                except (t.OutOfMemoryError, RuntimeError, MemoryError) as error:
                    if not full(error) or self.room <= 256:
                        raise
                opt.zero_grad(set_to_none=True)
                t.cuda.empty_cache()
                self.room //= 2
                print(f"less at once: {self.room}", flush=True)
            for g in opt.param_groups:
                g["lr"] = a["rate"] * min((n + 1) / max(1, .1 * steps), (steps - n) / (.9 * steps))
            scaler.unscale_(opt)
            t.nn.utils.clip_grad_norm_(self.params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            tell(n + 1, steps, loss, now)

    def group(self, group, total, scaler):
        scores, sizes, targets = self.upper([p for g in group for p in g[0]]), [s for g in group for s in g[1]], [x for g in group for x in g[2]]
        goal = self.t.nn.utils.rnn.pad_sequence([self.t.tensor(x) for x in targets], batch_first=True).to(scores.device)
        table = self.t.nn.utils.rnn.pad_sequence(scores.split(sizes), batch_first=True, padding_value=-1e4)
        loss = -(goal * table.log_softmax(-1)).sum() / total
        scaler.scale(loss).backward()
        return float(loss.detach())


def cut(pair, end, most):
    """Only the first `most` tokens of the text; the question and the option stay whole."""
    at = pair.index(end)
    return pair[:most] + pair[at:] if at > most else pair


def rotate(a):
    """Train on two thirds of the examples and answer the other third, three times over. So every example is answered by a model that
    never saw it, and none has to be set apart for the exam. The finished model is the average of the three, which was as good as
    training once more on everything.
    held: [[examples, scores of the untrained model, scores by the models that didn't see them]], the same examples in the same order as `data`."""
    if all(map(os.path.exists, [os.path.join(a["out"], "decider.json"), *(x for _, *scores in a["held"] for x in scores)])):      # stopped after the training itself
        return
    import torch
    saved, start = os.path.join(a["out"], "stopped.pt"), time.time()
    os.makedirs(a["out"], exist_ok=True)
    if a["cap_gb"]:
        torch.cuda.set_per_process_memory_fraction(a["cap_gb"] / (torch.cuda.get_device_properties(0).total_memory / 2**30))
    model = Model(a["model"], a["device"])
    for part in model.net.modules():
        if type(part).__name__ == "DisentangledSelfAttention":
            part.dropout.p = 0.0
    while not os.path.exists(a["data"]):        # started early, so that loading costs no time once the examples are there
        if STOP:
            sys.exit("stopped before there was anything to do")
        time.sleep(.1)
    records = read(a["data"])
    halves, flat = Halves(model, a["room"]), lambda lists: [x for some in lists for x in some]

    known = {}

    def lower(pairs):       # most texts are short enough to be the same in practice and in the exam
        new = [p for p in {tuple(p) for some in pairs for p in some} if p not in known]
        known.update(zip(new, halves.lower([list(p) for p in new])))
        return [[known[tuple(p)] for p in some] for some in pairs]
    pairs = [[cut(p, model.tok.sep_token_id, a["cut"]) for p in model.pairs(r)] for r in records]
    print("reading the examples", flush=True)
    asked = [(read(source), before, after) for source, before, after in a["held"]]
    held = [(rows, lower([model.pairs(r) for r in rows]), before, after) for rows, before, after in asked]
    kept = lower(pairs)
    answer = lambda rows, kept: (lambda got: [by_question(r, [next(got) for _ in ks]) for r, ks in zip(rows, kept)])(iter(halves.scores(flat(kept))))
    untrained = [answer(rows, ks) for rows, ks, _, _ in held]
    first, mean, own, begin, within, again, order = [p.detach().clone() for p in halves.params], None, [[None] * len(records) for _ in held], 0, None, False, random.Random(a["seed"]).sample(range(len(records)), len(records))
    if os.path.exists(saved):
        s = torch.load(saved, map_location=a["device"], weights_only=True)
        mean, own, begin, halves.room, within = s["mean"], s["own"], s["round"], s["room"], s["within"]
        del s
        again = True
    mean, kept_at = mean or [torch.zeros_like(p) for p in halves.params], [time.time()]

    def keep(round_, within=None):
        torch.save({"mean": mean, "own": own, "round": round_, "room": halves.room, "within": within}, saved + ".part")
        os.replace(saved + ".part", saved)
        kept_at[0] = time.time()
    for kind in (signal.SIGTERM, signal.SIGINT):
        signal.signal(kind, lambda *_: STOP.append(1))
    model.net.train()
    for round_ in range(begin, a["folds"]):
        away = order[round_::a["folds"]]
        stay = [i for i in order if i not in set(away)]
        halves.reset(first)
        if again:
            steps, again = a["epochs"] * -(-len(stay) // a["batch"]), False
            print(f"continuing at step {round_ * steps + (within['step'] if within else 0)}/{a['folds'] * steps}", flush=True)

        def tell(n, steps, loss, now):
            try:
                print(f"step {round_ * steps + n}/{a['folds'] * steps} loss {loss:.4f} seconds {time.time() - start:.0f}", flush=True)
            except OSError:
                STOP.append(1)
            if STOP or time.time() - kept_at[0] > a["save_every"]:
                keep(round_, now(n))
            if STOP:
                sys.exit("paused; everything so far is saved")
        halves.learn([records[i] for i in stay], [kept[i] for i in stay], a, tell, within)
        within = None
        with torch.no_grad():
            for x, p in zip(mean, halves.params):
                x.add_(p, alpha=1 / a["folds"])
        for mine, (rows, ks, _, _) in zip(own, held):
            for i, scores in zip(away, answer([rows[i] for i in away], [ks[i] for i in away])):
                mine[i] = scores
        if round_ + 1 < a["folds"] and time.time() - start > a["save_every"] / 10:
            keep(round_ + 1)
    halves.reset(mean)
    model.net.eval()
    singles = sorted(model.pairs(r) for r in random.Random(0).sample(asked[0][0], min(10, len(records))))
    ms = []
    for some in singles:        # one at a time, the way it is used
        began = time.perf_counter()
        model.scores(some)
        ms.append(1000 * (time.perf_counter() - began))
    for plain, mine, (_, _, before, after) in zip(untrained, own, held):      # training doesn't change how long an answer takes
        for target, rows in ((before, plain), (after, mine)):
            keep_scores(target, rows, time.time() - start, sorted(ms)[len(ms) // 2])
    peak, ram = torch.cuda.max_memory_reserved() / 2**30 if a["device"] == "cuda" else 0, most_memory()
    model.net.half().save_pretrained(a["out"])
    model.tok.save_pretrained(a["out"])
    if os.path.exists(saved):
        os.remove(saved)
    with open(os.path.join(a["out"], "decider.json"), "w", encoding="utf-8") as f:
        json.dump({"base": SIZES.get(a["model"], [a["model"]]), "seconds": round(time.time() - start, 1), "peak_gb": round(peak, 2), "peak_ram_gb": round(ram, 2), "settings": {k: v for k, v in a.items() if k not in ("data", "out", "held")}}, f, indent=1)
    print(json.dumps({"trained": True, "peak_gb": round(peak, 2), "peak_ram_gb": round(ram, 2), "room": halves.room}), flush=True)


def most_memory():
    """The most ordinary memory this process has used so far, in GB."""
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "linux" else 2**30)
    import ctypes
    from ctypes import wintypes
    counts = (ctypes.c_size_t * 9)()        # PROCESS_MEMORY_COUNTERS: two 4-byte numbers, then the peak
    ctypes.cast(counts, ctypes.POINTER(wintypes.DWORD))[0] = ctypes.sizeof(counts)
    call = ctypes.windll.kernel32.K32GetProcessMemoryInfo
    call.argtypes = wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD
    call(wintypes.HANDLE(-1), counts, ctypes.sizeof(counts))
    return counts[1] / 2**30


def input_closed():
    """Has the program that started this one closed our input, or ended? Asked again and again, because a waiting read
    would block other parts of Python on Windows."""
    if sys.platform != "win32":
        import select
        return bool(select.select([0], [], [], 0)[0]) and not os.read(0, 1024)
    import ctypes
    import msvcrt
    return not ctypes.windll.kernel32.PeekNamedPipe(ctypes.c_void_p(msvcrt.get_osfhandle(0)), None, 0, None, None, None)


def tied(saves):
    """End together with the program that started this one. A training saves first."""
    def watch():
        while not input_closed():
            time.sleep(.5)
        STOP.append(1)
        if not saves:
            os._exit(1)
    if os.environ.get("LOCAL_DECIDER_TIED"):
        threading.Thread(target=watch, daemon=True).start()


def main():
    command, args = sys.argv[1], sys.argv[2:]
    if command in ("train", "score"):
        tied(command == "train")
    if command == "train":
        a = json.loads(args[0])
        return rotate(a) if a.get("held") else train(a)
    model = Model(args[0], args[1])
    if command == "score":
        for source, target in zip(args[2::2], args[3::2]):
            score_file(model, source, target)
            print("scored", os.path.basename(source), flush=True)
    elif command == "decide":
        print(json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            try:
                record, start = json.loads(line), time.perf_counter()
                answer = {"scores": by_question(record, model.scores(model.pairs(record))), "ms": round(1000 * (time.perf_counter() - start), 1)}
            except TooLong as error:
                answer = {"error": str(error)}
            except Exception as error:   # a bad input must not end the session
                answer = {"error": f"{type(error).__name__}: {error}"}
            print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main()

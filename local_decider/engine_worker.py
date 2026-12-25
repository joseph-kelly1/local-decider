"""Runs inside the engine's own Python environment (PyTorch and transformers), started by engine.py.

    python engine_worker.py score <model> <device> <in.jsonl> <out.json> [<in> <out> ...]
    python engine_worker.py decide <model> <device>       one JSON record per line in, its raw scores out
    python engine_worker.py train <settings as JSON>
    python engine_worker.py check <model> <device>        does it load and decide, and can it produce text?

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

SIZES = {"large": ("MoritzLaurer/deberta-v3-large-zeroshot-v2.0-c", "b2730f16019076bb0009481121efbe4705e0e378"),
         "base": ("MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c", "bddf8c5411c34ac3565e16e04384fd68b2618dda")}
MAX_INPUT = 1024          # tokens in the text, the question and one option together. Longer is an error, never cut
BATCH = 8                 # examples per training step
SCORE_TOKENS = {"cuda": 16384, "cpu": 2048}       # how much is read at once when scoring
SAVE_EVERY = 600          # seconds of training between safety copies, so short runs never write one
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
    with open(target + ".part", "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "ms_each": sorted(single)[len(single) // 2], "seconds": round(seconds, 1)}, f)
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

    def groups(self, batch):
        """Whole examples that fit in memory together. One that doesn't fit alone gets a group of its own."""
        out, size = [], 0
        for g in sorted(batch, key=lambda g: max(map(len, g[0]))):
            need = max(map(len, g[0]))      # sorted, so this is the longest so far
            if out and need * (size + len(g[0])) <= self.room:
                out[-1].append(g)
                size += len(g[0])
            else:
                out.append([g])
                size = len(g[0])
        return out

    def step(self, batch, rate):
        t = self.t
        while True:
            try:
                loss = sum(self.learn(g, len(batch)) for g in self.groups(batch))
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


def prepared(model, record, rng, most):
    """(pairs, options per question, targets). With `most`, an example practises on its right answer and some of the others."""
    pairs, out, sizes, targets = iter(model.pairs(record)), [], [], []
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
    random.seed(a["seed"])
    torch.manual_seed(a["seed"])
    model = Model(a["model"], a["device"])
    for r in records:      # say so now, not halfway
        model.pairs(r)
    model.net.train()
    trainer = Trainer(model, a)
    per_epoch = -(-len(records) // BATCH)
    steps, first, before = a["epochs"] * per_epoch, 0, 0.0
    if os.path.exists(saved):
        s = torch.load(saved, map_location="cpu", weights_only=True)
        model.net.load_state_dict(s["net"])
        trainer.opt.load_state_dict(s["opt"])
        trainer.scaler.load_state_dict(s["scaler"])
        torch.set_rng_state(s["rng"])
        if a["device"] == "cuda":
            torch.cuda.set_rng_state(s["cuda"])
        first, before, trainer.room = s["step"], s["seconds"], s["room"]
        if s["redo"]:
            trainer.recompute()
        del s
        print(f"continuing at step {first}/{steps}", flush=True)
    kept, asked = time.time(), STOP
    for kind in (signal.SIGTERM, signal.SIGINT):        # asked to stop: save after this step, then end
        signal.signal(kind, lambda *_: asked.append(1))
    for n in range(first, steps):
        epoch, at = divmod(n, per_epoch)
        order = random.Random(f"{a['seed']}/{epoch}").sample(range(len(records)), len(records))[at * BATCH:(at + 1) * BATCH]
        rng = random.Random(f"{a['seed']}/{n}")
        loss = trainer.step([prepared(model, records[i], rng, a["most_options"]) for i in order], a["rate"] * min((n + 1) / (.1 * steps), (steps - n) / (.9 * steps)))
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
    model.net.half().save_pretrained(a["out"])
    model.tok.save_pretrained(a["out"])
    if os.path.exists(saved):
        os.remove(saved)
    with open(os.path.join(a["out"], "decider.json"), "w", encoding="utf-8") as f:
        json.dump({"base": SIZES.get(a["model"], [a["model"]]), "seconds": round(before + time.time() - start, 1), "peak_gb": round(peak, 2), "peak_ram_gb": round(ram, 2), "settings": {k: v for k, v in a.items() if k not in ("data", "out")}}, f, indent=1)
    print(json.dumps({"trained": True, "peak_gb": round(peak, 2), "peak_ram_gb": round(ram, 2), "room": trainer.room}), flush=True)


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
        return train(json.loads(args[0]))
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
    elif command == "check":
        record = {"text": "I was charged twice.", "questions": {"q": {"ask": "What is this about?", "options": {"billing": None, "weather": None}}}}
        words = model.net.config.vocab_size
        heads = [n for n, x in model.net.named_modules() if getattr(x, "out_features", 0) >= words]      # a text layer has one output per word
        print(json.dumps({"device": args[1], "text_output_layers": heads, "scores": by_question(record, model.scores(model.pairs(record)))["q"], "torch": model.torch.__version__}))


if __name__ == "__main__":
    main()

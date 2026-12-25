"""Train other small models on exactly the practice sets that Kev had, and score them on answers from people.
    . ../m1/env.sh; "$LOCAL_DECIDER_ENGINE" bench.py <model> <set> <gpu> [name=value ...]
models: gliner, laya, modern, deberta (all options in one input) and nli, nlibase (one pass per option); sets: bank, commands, spam, cosmos300 and others, <task>-people, <task>-real (real_sets.py)"""
import glob, json, os, random, sys, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer
from local_decider import report
HERE = Path(__file__).parent; EX = HERE.parent; PROJECTS = EX / "m1" / "data" / "home" / "projects"
HUB = {"gliner": "fastino--GLiNER2.5-Decide", "laya": "convaiinnovations--laya", "modern": "answerdotai--ModernBERT-large",
       "nlibase": "MoritzLaurer--deberta-v3-base-zeroshot-v2.0-c", "deberta": "MoritzLaurer--deberta-v3-large-zeroshot-v2.0-c", "nli": "MoritzLaurer--deberta-v3-large-zeroshot-v2.0-c"}


def rows(path, n=None):
    out = []
    for r in list(map(json.loads, open(path)))[:n]:
        (q,) = r["questions"].values()
        label = str(q["label"]).lower() if q["type"] == "noul" else q["label"]
        names = list(q["criteria"]); t = q.get("target")
        out.append({"text": r["state"], "ask": q["instructions"], "names": names, "about": [q["criteria"][n] for n in names], "y": names.index(label),
                    "target": [t.get(n, 0.) for n in names] if isinstance(t, dict) else None})
    return out


def data(name):
    if name.startswith("cosmos"):       # tune on other questions than the 600 that the write-up reports
        c = EX / "m2/data/ceiling"; return rows(c / (f"train{name[6:]}.jsonl" if name[6:].isdigit() else name[7:] + ".jsonl")), rows(c / "dev.jsonl"), rows(c / "exam300.jsonl")
    name, _, kind = name.partition("-"); p = PROJECTS / f"final-{name}"; return rows(HERE / f"data/{name}-{kind}.jsonl" if kind else p / "practice.jsonl", 300), rows(p / "tuning.jsonl"), rows(p / f"human_{name}.jsonl")


class Joint(nn.Module):
    """All options in one input; each is scored at the marker in front of it."""
    def __init__(self, kind):
        super().__init__(); self.kind = kind
        d = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{HUB[kind]}/snapshots/*"))[0]
        self.tok = AutoTokenizer.from_pretrained(d + "/tokenizer" if kind == "laya" else d)
        w = {k: v.float() for k, v in load_file(d + "/model.safetensors").items()}
        part = lambda p: {k[len(p):]: v for k, v in w.items() if k.startswith(p)}
        cfg = AutoConfig.from_pretrained(d + {"gliner": "/encoder_config", "laya": "/encoder"}.get(kind, ""))
        if kind[:3] == "nli":
            self.enc = AutoModelForSequenceClassification.from_pretrained(d, dtype=torch.float32); self.yes = [i for i, n in cfg.id2label.items() if n == "entailment"][0]; return
        self.enc = AutoModel.from_config(cfg).float(); h = cfg.hidden_size
        if kind == "gliner": self.enc.resize_token_embeddings(w["encoder.embeddings.word_embeddings.weight"].shape[0])
        print(self.enc.load_state_dict(part({"modern": "model.", "deberta": "deberta."}.get(kind, "encoder.")), strict=False))
        self.extra = None
        if kind == "gliner":
            c = part("classifier."); a, b = c["0.weight"].shape; self.head = nn.Sequential(nn.Linear(b, a), nn.ReLU(), nn.Linear(a, 1)); self.head.load_state_dict(c)
        elif kind == "laya":
            self.extra = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, h // 64, 4 * h, .1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False); self.extra.load_state_dict(part("head."))
            self.head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1)); self.head.load_state_dict(part("scorer.")); self.kinds = nn.Parameter(w["type_emb.weight"])
        else:
            self.head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1)); nn.init.zeros_(self.head[3].weight)

    def ids(self, r, order, most):
        t = lambda s: self.tok(s, add_special_tokens=False)["input_ids"]
        both = [(r["names"][i], r["about"][i]) for i in order]; T = self.tok
        if self.kind[:3] == "nli":
            say = [r["ask"] + " " + (n if not a else f"{n}: {a}") for n, a in both]
            return [T(r["text"], s, truncation="only_first", max_length=most)["input_ids"] for s in say], None
        if self.kind == "gliner":
            mark = T.convert_tokens_to_ids("[L]"); out = t("( [P] " + r["ask"] + "".join(f" [DESCRIPTION] {n}: {a}" for n, a in both if a) + " (")
            opts, end = [[mark] + t(n) for n, _ in both], t(") ) [SEP_TEXT]"); close = []
        else:
            mark = T.mask_token_id; name = "noul" if set(r["names"]) == {"true", "false"} else "choice"
            out = [T.cls_token_id] + t((f"{name} question: " if self.kind == "laya" else "") + r["ask"]) + [T.sep_token_id]
            opts, end, close = [[mark] + t(" " + (n if not a else f"{n}: {a}")) for n, a in both], [T.sep_token_id], [T.sep_token_id]
        at = []
        for o in opts: at.append(len(out)); out = out + o
        out = out + end; return out + t(r["text"])[:most - len(out)] + close, at

    def forward(self, batch, orders, most):
        got = [self.ids(r, o, most) for r, o in zip(batch, orders)]; dev = next(self.parameters()).device
        seqs = [s for g, _ in got for s in g] if self.kind[:3] == "nli" else [g for g, _ in got]
        L = max(map(len, seqs)); x = torch.tensor([s + [self.tok.pad_token_id] * (L - len(s)) for s in seqs], device=dev); m = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=dev)
        most_o = max(map(len, orders)); out = []
        if self.kind[:3] == "nli":
            z = self.enc(input_ids=x, attention_mask=m).logits.float(); z = z[:, self.yes] - z[:, 1 - self.yes]; n = 0
            for o in orders: out.append(z[n:n + len(o)]); n += len(o)
        else:
            h = self.enc(input_ids=x, attention_mask=m).last_hidden_state
            if self.extra is not None:
                h = self.extra(h + self.kinds[torch.tensor([2 if set(r["names"]) == {"true", "false"} else 0 for r in batch], device=dev)][:, None], src_key_padding_mask=~m.bool())
            out = [self.head(h[i, at]).squeeze(-1).float() for i, (_, at) in enumerate(got)]
        return out


def answers(model, rs, a):
    model.eval(); out = []; byl = sorted(range(len(rs)), key=lambda i: len(rs[i]["text"])); got = {}
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for i in range(0, len(rs), a["score_batch"]):
            part = byl[i:i + a["score_batch"]]
            for j, z in zip(part, model([rs[j] for j in part], [range(len(rs[j]["names"])) for j in part], a["most"])): got[j] = z.cpu()
    return [got[j] for j in range(len(rs))]


def judge(rs, zs, temp):
    out = []
    for r, z in zip(rs, zs):
        p = torch.softmax(z / temp, -1); k = int(p.argmax()); out.append({"sure": float(p[k]), "right": k == r["y"], "loss": -float(torch.log(p[r["y"]].clamp_min(1e-9)))})
    return out


def report_on(model, tune, exam, a):
    zt, start = answers(model, tune, a), time.time(); ze = answers(model, exam, a); each = (time.time() - start) / len(exam)
    return {**sums(tune, zt, exam, ze), "ms": round(1000 * each, 1)}


def sums(tune, zt, exam, ze):
    loss = lambda t: sum(j["loss"] for j in judge(tune, zt, t)); temp = min((t for t in report.GRID if t >= .999), key=loss)
    jt, je = judge(tune, zt, temp), judge(exam, ze, temp); cut = report.fit_cutoff(jt); alone = [j for j in je if cut is not None and j["sure"] >= cut]
    r = lambda js: round(100 * sum(j["right"] for j in js) / len(js), 1) if js else None
    return {"right": r(je), "tuning": r(jt), "alone": round(100 * len(alone) / len(je), 1), "alone_right": r(alone), "loss": round(sum(j["loss"] for j in je) / len(je), 3), "temp": round(temp, 2)}


def kev(name, gpu, tune, exam):
    """The engine in use today, with the settings the app uses."""
    from local_decider import engine
    from local_decider.store import read_json
    D = HERE / "data"; start = time.time(); paths = []
    base, _, part = name.partition("-"); P = PROJECTS / f"final-{base}"; M = D / f"kev-{name}"
    where = (EX / "m2/data/ceiling" / f"{part}.jsonl", EX / "m2/data/ceiling/dev.jsonl", EX / "m2/data/ceiling/exam300.jsonl") if base == "cosmos" else (D / f"{name}.jsonl", P / "tuning.jsonl", P / f"human_{base}.jsonl")
    engine.train(where[0], M, gpu, 16, 2, 6e-5, 1, D / f"kev-{name}.log", lambda m: None); took = round(time.time() - start)
    engine.score(M, [(where[1], D / f"kev-{name}.tune.json"), (where[2], D / f"kev-{name}.exam.json")], gpu, D / f"kev-{name}.log")
    zs = [[torch.tensor([(lambda z: z.get(n, z.get(str(i))))(next(iter(s.values()))) for i, n in enumerate(r["names"])]) for r, s in zip(rs, read_json(D / f"kev-{name}.{w}.json")["rows"])] for rs, w in ((tune, "tune"), (exam, "exam"))]
    line = {"model": "kev", "set": name, "seconds": took, **sums(tune, zs[0], exam, zs[1])}; print(json.dumps(line), flush=True)
    with open(D / "results.jsonl", "a") as f: f.write(json.dumps(line) + "\n")


def main():
    kind, name, gpu = sys.argv[1:4]; a = {"epochs": 8, "batch": 8, "micro": 8, "lr": 2e-5, "head_lr": 2e-4, "decay": .01, "seed": 1, "most": 512, "score_batch": 16, "train": 1, "bare": 0., "smooth": 0.}
    a |= {k: type(a[k])(float(v)) for k, v in (x.split("=") for x in sys.argv[4:])}; torch.cuda.set_device(int(gpu)); random.seed(a["seed"]); torch.manual_seed(a["seed"])
    train, tune, exam = data(name)
    if kind == "kev": return kev(name, int(gpu), tune, exam)
    model = Joint(kind).cuda(); line = {"model": kind, "set": name, **a}
    if not a["train"]:
        line |= report_on(model, tune, exam, a)
    else:
        start = time.time(); inner = [p for n, p in model.named_parameters() if n.startswith("enc.")]; outer = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
        opt = torch.optim.AdamW([{"params": inner, "lr": a["lr"]}] + ([{"params": outer, "lr": a["head_lr"]}] if outer else []), weight_decay=a["decay"])
        steps = a["epochs"] * -(-len(train) // a["batch"]); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (.1 * steps), (steps - s) / (.9 * steps))); scale = torch.amp.GradScaler()
        for e in range(a["epochs"]):
            model.train(); random.shuffle(train); total = 0
            for i in range(0, len(train), a["batch"]):
                batch = [{**r, "about": [None] * len(r["names"])} if random.random() < a["bare"] else r for r in train[i:i + a["batch"]]]; orders = [random.sample(range(len(r["names"])), len(r["names"])) for r in batch]
                for k in range(0, len(batch), a["micro"]):
                    part = batch[k:k + a["micro"]], orders[k:k + a["micro"]]
                    with torch.autocast("cuda", torch.float16): zs = model(*part, a["most"])
                    loss = 0
                    for r, o, z in zip(*part, zs):
                        t = torch.tensor(r["target"] or [float(j == r["y"]) for j in range(len(o))], device=z.device)[list(o)]; t = t / t.sum() * (1 - a["smooth"]) + a["smooth"] / len(o)
                        loss = loss - (t * F.log_softmax(z, -1)).sum() / len(batch)
                    scale.scale(loss).backward(); total += float(loss.detach())
                scale.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.); scale.step(opt); scale.update(); sched.step(); opt.zero_grad(set_to_none=True)
            print(e, round(total / -(-len(train) // a["batch"]), 3), round(time.time() - start), flush=True)
        line |= {"seconds": round(time.time() - start), **report_on(model, tune, exam, a)}
    line["gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1); print(json.dumps(line), flush=True)
    with open(HERE / "data/results.jsonl", "a") as f: f.write(json.dumps(line) + "\n")


main()

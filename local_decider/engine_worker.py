"""Runs inside the engine's own Python environment (Kev and PyTorch), started by engine.py.

    python engine_worker.py score  <run> <device> <in.jsonl> <out.json> [<in> <out> ...]
    python engine_worker.py decide <run> <device>        one JSON record per line in, its raw scores out
    python engine_worker.py temperature <run> <value>    store the confidence setting in the model
    python engine_worker.py check                        which device works, and is the text output layer gone?
"""
import json
import os
import sys
import time

BASE = "jaredpalmer/kev-0.8b"
BASE_REVISION = "bf75a6a8848ea6960ff2ed108d9ed44c2941174f"
MAX_INPUT = 1024     # tokens; also the longest training example


def predictor(run, device, raw=False):
    if device == "cpu":
        sys.modules["fla"] = None    # the speed-up package only works on a GPU; without it the plain PyTorch version is used
    from kev.checkpoint import LoadOptions
    from kev.predictors import LocalPredictor
    context = {"max_state": MAX_INPUT, "max_branch": MAX_INPUT + 4096, "max_packed": MAX_INPUT + 12288}   # longer inputs are an error, never cut
    return LocalPredictor(run, device, LoadOptions(temperature=1.0) if raw else LoadOptions(), context=context)


def score_file(p, source, target, batch=8):
    """Raw scores for every example, several at a time, sorted by length so little is wasted on padding."""
    import torch
    from kev.api import question_keys
    from kev.data import load_records, materialize
    records = load_records(source)
    encoded = [p.model.encode(p.tok, materialize(r), max_state=p.context["max_state"], max_branch=p.context["max_branch"], strict=True) for r in records]
    order = sorted(range(len(records)), key=lambda i: len(encoded[i]["ids"]))
    out = [None] * len(records)
    start = time.perf_counter()
    with torch.no_grad():
        for b in range(0, len(order), batch):
            part = order[b:b + batch]
            for i, logits in zip(part, p.model.forward_batch([encoded[i] for i in part])):
                out[i] = {qid: dict(zip(question_keys(q["type"], q.get("criteria")), z.float().cpu().tolist()))
                          for (qid, q), z in zip(records[i]["questions"].items(), logits)}
    single = []
    for i in order[:: max(1, len(order) // 10)][:10]:   # one at a time, the way the model is used
        single.append(p(records[i])["latency_ms"])
    side = target + ".part"
    with open(side, "w", encoding="utf-8") as f:
        json.dump({"rows": out, "ms_each": sorted(single)[len(single) // 2], "seconds": round(time.perf_counter() - start, 1)}, f)
    os.replace(side, target)


def main():
    command, args = sys.argv[1], sys.argv[2:]
    if command == "score":
        p = predictor(args[0], args[1], raw=True)
        for source, target in zip(args[2::2], args[3::2]):
            score_file(p, source, target)
            print("scored", os.path.basename(source), flush=True)
    elif command == "decide":
        p = predictor(args[0], args[1], raw=True)
        print(json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            try:
                record = json.loads(line)
                for q in record["questions"].values():
                    q.setdefault("src", "local-decider")
                r = p(record)
                answer = {"logits": r["logits"], "ms": round(r["latency_ms"], 1)}
            except Exception as error:   # a bad input must not end the session
                answer = {"error": f"{type(error).__name__}: {error}"}
            print(json.dumps(answer), flush=True)
    elif command == "temperature":
        from kev.checkpoint import read_meta, write_meta
        meta = read_meta(args[0])
        meta.temperature = float(args[1])
        write_meta(args[0], meta)
    elif command == "check":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        p = predictor(f"{BASE}@{BASE_REVISION}", device)
        heads = [n for n, _ in p.model.named_modules() if "lm_head" in n]
        print(json.dumps({"device": device, "text_output_layers": heads, "torch": torch.__version__}))


if __name__ == "__main__":
    main()

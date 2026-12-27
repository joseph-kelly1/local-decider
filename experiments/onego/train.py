"""Trains the small model on given examples, starting from any model, and checks it on people's answers. ../niche/train.py with a choice of the start.
    CUDA_VISIBLE_DEVICES=0 $LOCAL_DECIDER_ENGINE train.py <jobs.json> <this one of> <how many>     job: {"name", "practice", "exam", "start": folder in data/start, settings of ../speed/rotate.py}     results: data/rotate.jsonl"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "speed"))
import torch, rotate
from rotate import w
rotate.HERE = HERE; jobs = json.load(open(sys.argv[1]))[int(sys.argv[2])::int(sys.argv[3])] if __name__ == "__main__" else []; (HERE / "data/rotate.jsonl").touch(); first = w.Model; rotate.A |= {"start": ""}


class Any(first):
    """A model that knows entailment, neutral and contradiction gets the two outputs that the engine expects."""
    def __init__(self, source, device):
        from transformers import AutoConfig, AutoModelForSequenceClassification
        load = AutoModelForSequenceClassification.from_pretrained
        def loaded(**k):
            net = load(**k); labels = {n.lower(): i for i, n in net.config.id2label.items()}
            if "not_entailment" not in labels:
                old = net.classifier; new = torch.nn.Linear(old.in_features, 2)
                with torch.no_grad():
                    new.weight.copy_(torch.stack([old.weight[labels["entailment"]], (old.weight[labels["neutral"]] + old.weight[labels["contradiction"]]) / 2])); new.bias.copy_(torch.stack([old.bias[labels["entailment"]], (old.bias[labels["neutral"]] + old.bias[labels["contradiction"]]) / 2]))
                net.classifier = new.to(old.weight.dtype); net.config.id2label = {0: "entailment", 1: "not_entailment"}
            return net
        AutoModelForSequenceClassification.from_pretrained = loaded
        try: super().__init__(source, device)
        finally: AutoModelForSequenceClassification.from_pretrained = load


SAID = []


def right(rows, flat):
    """The same as rotate's, but it remembers what was answered."""
    flat, ok, said = iter(flat), [], []
    for r in rows:
        for q in r["questions"].values(): s = {n: next(flat) for n in q["options"]}; said.append(max(s, key=s.get)); ok.append(said[-1] == q["answer"])
    SAID.append(said); return ok


rotate.right = right
for j in jobs if __name__ == "__main__" else []:
    j = dict(j); name, start = j.pop("name"), j.pop("start", ""); rotate.SETS[name] = (j.pop("practice"), j["exam"], j.pop("exam")); w.Model = (lambda size, device, s=start: Any(str(HERE / "data/start" / s), device)) if start else first
    SAID.clear()
    try:
        rotate.run(name, j); said = SAID[-6]        # the averaged model on the exam; five blends follow it
        with open(HERE / "data/said.jsonl", "a") as f: f.write(json.dumps({"set": name, **j, "start": start, "exam": rotate.SETS[name][1], "said": said}) + "\n")
    except Exception as e: print("FAILED", name, repr(e)[:300], flush=True)

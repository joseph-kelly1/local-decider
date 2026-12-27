"""What holds the small model back, the texts or the training? -> data/r4.json
real: questions from the exam's own sites, labelled by Gemma (450 at most): the best texts there could be, only for finding this out. deep, half, long, wide: other ways to train on the 900 texts of round2.py."""
import json
from mixes import HERE, EX, NICHE, B
N = EX / "niche/data/try"; J = [{"name": f"{t}-real", "practice": str(N / f"{t}.real.jsonl"), "exam": str(B / f"{t}-base-1/people.jsonl")} for t in NICHE]
WAYS = {"deep": {"keep": 0, "rate": 3e-5, "room": 3072}, "half": {"keep": 6, "room": 4096}, "long": {"epochs": 6}, "wide": {"most_options": 8}}
for w, k in WAYS.items(): J += [{"name": f"{t}-r2hard-{w}", "practice": str(HERE / f"data/mix/{t}.r2hard.jsonl"), "exam": str(HERE / f"data/mix/{t}.exam.jsonl"), **k} for t in ("asks", *NICHE)]
json.dump([{"cut": 96, "last": 0, "seed": 1, **j} for j in J], open(HERE / "data/r4.json", "w")); print(len(J), "trainings")

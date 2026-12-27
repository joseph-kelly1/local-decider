"""Trains the small model on given examples and checks it on people's answers. Several cards: one job each.
    CUDA_VISIBLE_DEVICES=0 $LOCAL_DECIDER_ENGINE train.py <jobs.json> <this one of> <how many>     job: {"name", "practice", "exam", settings of ../speed/rotate.py}     results: data/train.jsonl"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "speed"))
import rotate
rotate.HERE = HERE; jobs = json.load(open(sys.argv[1]))[int(sys.argv[2])::int(sys.argv[3])]; (HERE / "data/rotate.jsonl").touch()
for j in jobs:
    j = dict(j); name = j.pop("name"); rotate.SETS[name] = (j.pop("practice"), j["exam"], j.pop("exam"))
    try: rotate.run(name, j)
    except Exception as e: print("FAILED", name, repr(e)[:300], flush=True)

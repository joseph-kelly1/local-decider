"""Kev's story models from M2 (made by ../m2/ceiling.py and ../m2/real.py) on the 600 fresh questions of humans.py.
    . ../m1/env.sh; python3 kev_stories.py <model300, model-labels300, model-labels1200 or untrained> <gpu>
Runs the old engine: its code at commit efeb081, unpacked in data/kev-app. Results are added to data/fresh.jsonl."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; D = HERE / "data"; C = HERE.parent / "m2/data/ceiling"; sys.path.insert(0, str(D / "kev-app"))
from local_decider import engine
from local_decider.store import append_line, read_json, read_lines, write_jsonl
m, gpu = sys.argv[1], int(sys.argv[2]); w = D / f"kev-stories-{m}"; w.mkdir(exist_ok=True)
rows = read_lines(D / "fresh/human_stories.jsonl"); ask = read_lines(C / "exam300.jsonl")[0]["questions"]["pick"]["instructions"]
write_jsonl(w / "x.jsonl", [{"state": r["text"], "questions": {"pick": {"instructions": ask, "type": "choice", "criteria": dict.fromkeys(r["options"]), "label": r["label"]}}} for r in rows])
engine.score(engine.START if m == "untrained" else C / m, [(w / "x.jsonl", w / "x.json")], gpu, w / "log.txt")
right = sum(max(s["pick"], key=s["pick"].get) == r["label"] for s, r in zip(read_json(w / "x.json")["rows"], rows)) / len(rows)
line = {"set": "stories", "engine": "kev", "model": m, "right": round(100 * right, 1)}; append_line(D / "fresh.jsonl", line); print(json.dumps(line), flush=True)

"""Prints data/results.jsonl as one line per run."""
import json
from pathlib import Path
for l in open(Path(__file__).parent / "data/results.jsonl"):
    r = json.loads(l)
    if r["n"] != 300: continue
    print(f"{r['set']:16}", {k: r[k] for k in ('model', 'most_options', 'bare', 'lean', 'cap_gb', 'room', 'seed', 'epochs', 'exam') if r.get(k) not in (0, 1, 8192, 'large', None, '')}, "right", r.get("right"), "| alone", r.get("alone"), r.get("alone_right"), "| off", r.get("calibration"), "| train s", r.get("train_s"), "| GB", r.get("peak_gb"), "| names", (r.get("names_only") or {}).get("right"), r.get("failed", "")[:60])

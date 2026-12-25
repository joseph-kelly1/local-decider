"""Seconds per decision without a graphics card, on 8 threads: the middle of 6 real messages, one at a time.
    . ../m1/env.sh; python3 cpu.py <large or base>"""
import json, statistics, sys
from pathlib import Path
from local_decider import engine
size = sys.argv[1]; sys.argv = ["x", "x", "x"]; import compare
d = engine.Decider(size, None, Path(compare.D) / f"cpu-{size}.txt")
for s in ("spam", "commands", "bank"):
    for form, rs in (("full", compare.data(s, 300)[2][:7]), ("names only", compare.bare(compare.data(s, 300)[2][:7]))):
        if s == "spam" and form != "full": continue
        ms = [d.ask(r)["ms"] for r in rs][1:]; print(size, s, len(next(iter(rs[0]["questions"].values()))["options"]), "options,", form, round(statistics.median(ms)), "ms", flush=True)
d.close()

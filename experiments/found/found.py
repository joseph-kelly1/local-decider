"""Do examples found online help? Takes a project whose examples the teacher wrote (experiments/deberta) and makes it again with the
same plan and rules, but with the search on. The exam's own collection is kept out: by name, and by comparing texts.
    . ../m1/env.sh; export LOCAL_DECIDER_HOME=$PWD/../deberta/data/home; python3 found.py <project> <human set> [same]
"same" lets other parts of the exam's own collection in, but never an exam text. Any other word is
only a name for a repeat. The new project is called <project>-found, -same or that word."""
import json, re, shutil, sys
from pathlib import Path
from local_decider import find, run
from local_decider.store import read_json, read_lines, write_json
name, human, how = sys.argv[1], sys.argv[2], (sys.argv[3:] or ["found"])[0]; same = how == "same"; HERE = Path(__file__).parent; F = HERE.parent / "deberta/data/fresh"
OWN = {"complaints": r"cfpb|consumer.?financ|consumer.?complaint|complaint", "comments": r"youtube.*spam|spam.*youtube", "politeness": r"polite", "stories": r"cosmos"}[human]
key = lambda t: " ".join(re.findall(r"\w+", t.lower())); exam = {key(r["text"]) for r in read_lines(F / f"human_{human}.jsonl")}; starts = {k[:60] for k in exam if len(k) > 20}


def blocked(dataset, texts):
    own = re.search(OWN, f"{dataset['id']} {dataset['about']}", re.I) or any(key(t) in exam or key(t)[:60] in starts for t in texts if isinstance(t, str))
    if own and not same: print("  kept out:", dataset["id"], flush=True)
    return bool(own) and not same


pool = find.pool
def clean_pool(chosen, want, seed, texts):
    got = pool(chosen, want, seed, texts); hit = {r["source"] for r in got if key(r["text"]) in exam or key(r["text"])[:60] in starts}
    print("  share exam texts:", hit or "none", flush=True)
    return [r for r in got if (same or r["source"] not in hit) and key(r["text"]) not in exam and key(r["text"])[:60] not in starts]
find.pool = clean_pool; run.BLOCKED = blocked, exam
new = f"{name}-{how}"; old, folder = run.projects_dir() / name, run.projects_dir() / new
if not (folder / "run.json").exists():
    folder.mkdir(parents=True); task = "task.v0.json" if (old / "task.v0.json").exists() else "task.json"
    shutil.copy(old / task, folder / "task.json"); s = read_json(old / "run.json"); write_json(folder / "run.json", {**{k: s[k] for k in ("sentence", "mode", "seed", "teacher", "options_change", "size", "overrides") if k in s}, "always_train": True, "done": {"plan": s["done"]["plan"]}})
card = run.Run(folder, restore=False).go(); print(json.dumps({k: card[k] for k in ("model", "real", "verdict", "minutes")} | {"sources": [(d["id"], d["used"]) for d in card["sources"]], "own": {k: round(m["accuracy"], 3) for k, m in card["exam"].items()}}), flush=True)

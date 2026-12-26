"""The same practice texts with another teacher's labels. python3 relabel.py <teacher> <sets>     writes data/relabel/<set>.jsonl"""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; EX = HERE.parent; sys.path[:0] = [str(EX.parent)]
from local_decider import examples, teacher
from local_decider.store import read_json, read_lines, write_jsonl
P = EX / "deberta/data/home" / "projects"; R = EX / "rules/data/home" / "projects"; M = EX / "m1/data/home" / "projects"; B = EX / "deberta/data"
SETS = {"asks": (R / "asks-plain-1/task.json", R / "asks-plain-1/practice.jsonl"), "asks1200": (R / "asks-plain-1-1200/task.json", R / "asks-plain-1-1200/practice.jsonl"), "complaints": (P / "complaints/task.json", P / "complaints/practice.jsonl"),
        "complaintsreal": (P / "complaints-same/task.json", P / "complaints-same/practice.jsonl"), "comments": (P / "comments2/task.json", P / "comments2/practice.jsonl"), "commentsfound": (P / "comments2-found/task.json", P / "comments2-found/practice.jsonl"),
        "commandsreal": (M / "final-commands/task.json", B / "commands-real-epochs8_rate2e-05_most_options10/practice.jsonl"), "bankreal": (M / "final-bank/task.json", B / "bank-real-epochs4_rate2e-05_most_options10/practice.jsonl"), "spamreal": (M / "final-spam/task.json", B / "spam-real-epochs8_rate2e-05/practice.jsonl")}
T = teacher.connect(sys.argv[1]); T.at_once = teacher.MOST_AT_ONCE = 12
for name in sys.argv[2].split(","):
    task, rows = read_json(SETS[name][0]), read_lines(SETS[name][1]); q = task["questions"][0]; texts = [r["text"] for r in rows]; t = time.time(); changed = 0
    for g, a in teacher.ahead(T, lambda g: examples.label(T, task, q, [texts[i] for i in g], 5, print), list(examples.label_groups(texts)), lambda: 12):
        for i, x in zip(g, a):
            e = next(iter(rows[i]["questions"].values())); names = {n.lower(): n for n in e["options"]}; x = names[x.lower()]; changed += x != e["answer"]; e["answer"] = x; e.pop("target", None)
    write_jsonl(HERE / f"data/relabel/{name}.jsonl", rows); print(name, len(rows), "changed", changed, round(time.time() - t, 1), "s", flush=True)

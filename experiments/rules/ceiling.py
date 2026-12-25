"""How far does the small model get on question types with practice questions from people (TREC), labelled by people? None is in the "held" half.
    . ../m1/env.sh; python3 ceiling.py <examples> <gpu>"""
import json, random, re, sys
from pathlib import Path
from local_decider import engine, examples
from local_decider.store import append_line, read_json, write_json, write_jsonl
from split import F, load, split
KIND = {"HUM": "person", "LOC": "place", "NUM": "number", "DESC": "description", "ABBR": "abbreviation", "ENTY": "thing"}
def joined(t):
    for a, b in ((" ?", "?"), (" ,", ","), (" .", "."), (" '", "'"), ("`` ", '"'), (" ''", '"')): t = t.replace(a, b)
    return " ".join(t.split())
many, gpu = int(sys.argv[1]), int(sys.argv[2]); D = Path(__file__).parent / "data"; rows, _ = load("asks"); look, held = split("asks"); key = lambda t: " ".join(re.findall(r"\w+", t.lower())); exam = {key(rows[i]["text"]) for i in held}
task = read_json(D / "home/projects/asks-by-opus-1/task.json"); q = task["questions"][0]["id"]; pool = {}
for l in open(F / "fresh/trec/train_5500.label", encoding="latin-1"):
    k, t = l.split(" ", 1); t = joined(t)
    if key(t) not in exam: pool.setdefault(KIND[k.split(":")[0]], {})[key(t)] = t
data = [(t, k) for k in sorted(pool) for t in random.Random(3).sample(sorted(pool[k].values()), min(len(pool[k]), many // 6))]; random.Random(4).shuffle(data)
w = D / f"ceiling{many}"; w.mkdir(exist_ok=True); write_jsonl(w / "practice.jsonl", [examples.record(task, t, {q: k}) for t, k in data]); write_jsonl(w / "held.jsonl", [examples.record(task, rows[i]["text"], {q: rows[i]["label"]}) for i in held])
engine.train(w / "practice.jsonl", w / "model", gpu, 15, "large", engine.epochs(len(data)), 1, w / "log.txt", lambda *a: None); engine.score(w / "model", [(w / "held.jsonl", w / "held.json")], gpu, w / "log.txt")
right = [max(s[q], key=s[q].get) == rows[i]["label"] for s, i in zip(read_json(w / "held.json")["rows"], held)]; write_json(w / "held.right.json", right)
print(f"{len(data)} questions from people: {100 * sum(right) / len(right):.1f}%", flush=True)

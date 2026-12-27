"""More variants of the practice examples -> data/try/: real search questions (gooaq) and examples written with the subject's own words. python3 -u prep2.py"""
import json, random, sys, time; NAMES = sys.argv[1:]; del sys.argv[1:]
from concurrent.futures import ThreadPoolExecutor
from prep import HERE, OUT, T, rec
import run                                   # its web cache
from local_decider import examples, find
from local_decider.store import read_json, read_lines, write_json, write_jsonl
from tasks import WORK, SAID
import sqlite3, goo as goo_index
from itertools import zip_longest
quiet = lambda m: None
def with_words(task, g, many=12):
    t2 = json.loads(json.dumps(task))
    for o in t2["questions"][0]["options"]: o["meaning"] = o["meaning"].rstrip(".") + ". Typical words: " + ", ".join(g[o["name"]][:many]) + "."
    return t2
def even(rows, names, want):                 # as many of every answer
    out, have = [], {n: 0 for n in names}
    for r in rows:
        a = r["first"]
        if a in have and have[a] < want / len(names): have[a] += 1; out.append(r)
    return out, have
def goo(name, task, q, g):
    f = OUT / f"{name}.goo.rows.jsonl"
    if not f.exists():
        s = find.subject_searches(T, task, 760, quiet); exam = {run.key(r["text"]) for r in read_lines(HERE / f"data/{name}.jsonl")}
        db = sqlite3.connect(goo_index.F / "index.db"); lists = [goo_index.find(db, w, 15) for some in zip_longest(*s) for w in some if w] + [goo_index.find(db, w, 6) for some in zip_longest(*g.values()) for w in some if w]
        texts = list(dict.fromkeys(t for some in zip_longest(*lists) for t in some if t)); print(name, "found", len(texts), flush=True)
        texts = [t for t in texts if run.key(t) not in exam][:1500]; parts = [texts[i:i + 20] for i in range(0, len(texts), 20)]
        with ThreadPoolExecutor(8) as ex: said = [a for p in ex.map(lambda p: find.fitting(T, task, p, 5, quiet), parts) for a in p]
        write_jsonl(f, [{"text": t, "first": a} for t, a in zip(texts, said)])
    rows = read_lines(f); names = examples.names(q); print(name, "gooaq", len(rows), {n: sum(r["first"] == n for r in rows) for n in names + [find.NONE]}, flush=True)
    return even(rows, names, 225)[0]
def vocab(name, task, q, g, P):
    f = OUT / f"{name}.vocab.rows.jsonl"
    if not f.exists():
        situations = examples.read_situations(P / "situations.jsonl", q); rng = random.Random(3)
        def one(b):
            s = examples.specs(task, situations, "practice", 500 + b, 77)
            for i, x in enumerate(s):
                a = x["answers"][q["id"]]; words = g.get(a) or []; x["detail"] = random.Random(f"{b}/{i}").choice(words) if words and i % 4 else None
            return [{"text": t, "wrote": x["answers"][q["id"]]} for x, t in zip(s, examples.write_batch(T, task, s, 9000 + b, quiet)) if len(t) > 1]
        with ThreadPoolExecutor(8) as ex: rows = [r for p in ex.map(one, range(-(-520 // examples.WRITE_BATCH))) for r in p]
        seen, keep = [], []
        for r in rows:
            w = examples.tokens(r["text"])
            if w and not examples.is_copy(w, seen): seen.append(w); keep.append(r)
        (OUT / f"{name}.vocab.votes").unlink(missing_ok=True)
        said = examples.label_all(T, {**task, "questions": [q]}, [r["text"] for r in keep], OUT / f"{name}.vocab.votes", 6, quiet, 1)
        write_jsonl(f, [{**r, "answers": {q["id"]: v[q["id"]][0]}} for r, v in zip(keep, said)])
    rows = read_lines(f); print(name, "vocab", len(rows), "label differs from writer:", sum(r["wrote"] != r["answers"][q["id"]] for r in rows), "|", rows[1]["text"][:110], "|", rows[5]["text"][:110], flush=True)
    return rows[:450]
def one(name):
    P = HERE / "data/home/projects" / f"{name}-base-1"; task = read_json(P / "task.json"); q = task["questions"][0]; g = read_json(OUT / f"{name}.terms.json"); t2 = with_words(task, g); base = read_lines(P / "practice.rows.jsonl")
    v = vocab(name, task, q, g, P); write_jsonl(OUT / f"{name}.vocab.jsonl", rec(task, v)); write_jsonl(OUT / f"{name}.vocabwords.jsonl", rec(t2, v)); write_jsonl(OUT / f"{name}.mixwords.jsonl", rec(t2, base[:225] + v[:225]))
    if name != "cricket":
        real = [{"text": r["text"], "answers": {q["id"]: r["first"]}} for r in goo(name, task, q, g)]; write_jsonl(OUT / f"{name}.goowords.jsonl", rec(t2, real + base[:450 - len(real)]))
if __name__ == "__main__":
    start = time.time()
    for n in NAMES or WORK: one(n); print(f"  {time.time() - start:.0f} s", flush=True)

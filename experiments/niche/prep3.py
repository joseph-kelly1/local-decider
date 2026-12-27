"""Examples about two subject words from different answers, written without an answer in mind and labelled afterwards -> data/try/*.two*.jsonl. python3 -u prep3.py <task> ..."""
import json, random, sys, time; NAMES = sys.argv[1:]; del sys.argv[1:]
from concurrent.futures import ThreadPoolExecutor
from prep2 import HERE, OUT, T, rec, with_words, examples, find, read_json, read_lines, write_jsonl, WORK, quiet
from local_decider.teacher import tried
EACH = 12
def two(name, task, q, g):
    f = OUT / f"{name}.two.rows.jsonl"
    if f.exists(): return read_lines(f)
    names, v = examples.names(q), task["variety"]
    def one(b):
        rng, lines, words = random.Random(f"two/{b}"), [], []
        for i in range(EACH):
            a, c = rng.sample(names, 2); low, high = rng.choice([(v["short_words"], v["usual_words"]), (v["usual_words"], v["usual_words"]), (v["usual_words"], v["long_words"])]); n = round(low * (high / max(1, low)) ** rng.random()); words.append(n)
            lines.append(f"{i + 1}. {rng.choice(g[a][:40])} + {rng.choice(g[c][:40])} | form: {rng.choice(v['forms'])} | about {n} words")
        p = f"""Write realistic inputs of this kind: {task['input_is']}, written by {task['written_by']}.
Task they are for: "{task['sentence']}"

Each line below names two things from this subject. Write one input for each line, about a real situation or problem somebody could have in which both play a part, directly or indirectly. Use the two words only if a real writer would; you may replace one that makes no sense there. One of the two is usually what the writer really wants to know about, the other only comes up. Each must read like the real thing, written by someone who doesn't know that inputs get sorted.

{chr(10).join(lines)}

Answer with {EACH} lines. Each has the number and then only the input itself, all on one line:
1. ...
2. ..."""
        got = examples.numbered(tried(T, p, sum(30 + 2 * n for n in words), 4000 + b, 1.0)); return [t for t in got.values() if len(t) > 1]
    with ThreadPoolExecutor(8) as ex: texts = [t for p in ex.map(one, range(32)) for t in p]
    seen, keep = [], []
    for t in texts:
        w = examples.tokens(t)
        if w and not examples.is_copy(w, seen): seen.append(w); keep.append(t)
    (OUT / f"{name}.two.votes").unlink(missing_ok=True); said = examples.label_all(T, {**task, "questions": [q]}, keep, OUT / f"{name}.two.votes", 6, quiet, 1)
    write_jsonl(f, [{"text": t, "answers": {q["id"]: v[q["id"]][0]}} for t, v in zip(keep, said)]); return read_lines(f)
def one(name):
    start = time.time(); P = HERE / "data/home/projects" / f"{name}-base-1"; task = read_json(P / "task.json"); q = task["questions"][0]; g = read_json(OUT / f"{name}.terms.json"); t2 = with_words(task, g); base = read_lines(P / "practice.rows.jsonl")
    rows = two(name, task, q, g); half, have = [], {}
    for r in rows:
        a = r["answers"][q["id"]]
        if have.get(a, 0) < 1.5 * 225 / len(q["options"]) and len(half) < 225: have[a] = have.get(a, 0) + 1; half.append(r)
    print(name, len(rows), have, f"{time.time() - start:.0f} s", *["\n    " + r["answers"][q["id"]] + " | " + r["text"][:150] for r in rows[:4]], flush=True)
    write_jsonl(OUT / f"{name}.twowords.jsonl", rec(t2, half + base[:450 - len(half)])); write_jsonl(OUT / f"{name}.twomore.jsonl", rec(t2, half + base))
if __name__ == "__main__":
    for n in NAMES or WORK: one(n)

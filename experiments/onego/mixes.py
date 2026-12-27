"""Practice sets of different sizes and labels from the texts of the niche tests (own, search questions, two subjects at once, with the subject's words) -> data/mix/, and the list of trainings.
    python3 mixes.py <jobs file> <variant,variant> [seed,seed]      variants: 450, 900, all; with -votes: labels from data/pool.<set>.json (pool.py)"""
import json, random, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; EX = HERE.parent; sys.path[:0] = [str(EX.parent)]
from local_decider import examples
from local_decider.store import read_json, read_lines, write_jsonl
N, B, NICHE = EX / "niche/data/try", EX / "niche/data/home/projects", ("minecraft", "chess", "cooking", "fitness", "whichgame", "whichsport")


def asks():
    """Question types: the 450 of a run of the app, and 3,000 questions taken at random from the library, labelled by Gemma with the same plan."""
    P, f = EX / "speed/data/home" / "projects/a5-asks", HERE / "data/asks.lib.jsonl"; task = read_json(P / "task.json"); q = task["questions"][0]
    if not f.exists():
        import sqlite3
        from concurrent.futures import ThreadPoolExecutor
        from local_decider import teacher
        T = teacher.Ollama("gemma4:26b-a4b-it-qat"); T.at_once, T.waited = 8, True; db = sqlite3.connect(next((EX / "niche/data/home/library").glob("*.db"))); most = db.execute("select max(rowid) from questions").fetchone()[0]; rng = random.Random(4)
        texts = [r[0] for i in rng.sample(range(1, most + 1), 3000) if (r := db.execute("select q from questions where rowid = ?", (i,)).fetchone())]; groups = list(examples.label_groups(texts)); out = []
        with ThreadPoolExecutor(8) as ex:
            for g, a in zip(groups, ex.map(lambda g: examples.label(T, task, q, [texts[i] for i in g], 900 + g[0], print), groups)): out += [{"text": texts[i], "first": x} for i, x in zip(g, a)]
        write_jsonl(f, out)
    seen, out = [examples.tokens(r["text"]) for r in read_lines(EX / "deberta/data/fresh/human_asks.jsonl")], []
    for source, rows in (("own", read_lines(P / "practice.rows.jsonl")), ("lib", read_lines(f))):
        for r in rows:
            w = examples.tokens(r["text"])
            if w and not examples.is_copy(w, seen): seen.append(w); out.append((source if source == "lib" or "source" not in r else "found", r["text"], r.get("first") or r["answers"][q["id"]]))
    return task, out


def pool(name):
    """All the texts there are for this subject: [(source, text, the label they got)], near-copies left out, the exam's too."""
    if name == "asks": return asks()
    task = read_json(B / f"{name}-base-1/task.json"); q = task["questions"][0]; names, seen, out = examples.names(q), [examples.tokens(r["text"]) for r in read_lines(EX / f"niche/data/{name}.jsonl")], []
    for source, rows in (("own", read_lines(B / f"{name}-base-1/practice.rows.jsonl")), ("goo", read_lines(N / f"{name}.goo.rows.jsonl")), ("two", read_lines(N / f"{name}.two.rows.jsonl")), ("vocab", read_lines(N / f"{name}.vocab.rows.jsonl"))):
        for r in rows:
            a, w = r.get("first") or r["answers"][q["id"]], examples.tokens(r["text"])
            if a in names and w and not examples.is_copy(w, seen): seen.append(w); out.append((source, r["text"], a))
    return task, out


def with_words(task, name):
    g = read_json(N / f"{name}.terms.json"); return {**task, "words": {task["questions"][0]["id"]: g}}


def chosen(rows, many, names, seed=5):
    """`many` of them: every source gets the same share as long as it lasts, and no answer more than 1.6 times its fair share."""
    piles = {}
    for r in random.Random(seed).sample(rows, len(rows)): piles.setdefault(r[0], []).append(r)
    out, have, left = [], dict.fromkeys(names, 0), True
    while left and len(out) < many:
        left = False
        for p in piles.values():
            while p:
                r = p.pop()
                if have[r[2]] < 1.6 * many / len(names): have[r[2]] += 1; out.append(r); left = True; break
    return out[:many]


if __name__ == "__main__":
    jobs = []; (HERE / "data/mix").mkdir(exist_ok=True)
    for name in NICHE:
        task, rows = pool(name); t2, q = with_words(task, name), task["questions"][0]; exam = HERE / f"data/mix/{name}.exam.jsonl"
        write_jsonl(exam, [examples.record(t2, r["text"], {q["id"]: r["questions"][q["id"]]["answer"]}) for r in read_lines(B / f"{name}-base-1/people.jsonl")])
        for v in sys.argv[2].split(","):
            size, *how = v.split("-"); more = dict(x.split("=") for x in how if "=" in x); how = [x for x in how if "=" not in x]
            some, shares = rows, None
            if "votes" in how or "soft" in how:
                votes = read_json(HERE / f"data/pool.{name}.json"); some, shares = [], {}
                for s, t, a in rows:
                    v_ = votes[t]; best = max(v_, key=v_.get)
                    if "sure" not in how or v_[best] > .99: some.append((s, t, best)); shares[t] = v_ if "soft" in how else None
            some = chosen(some, 10**6 if size == "all" else int(size), examples.names(q)) if size != "all" else random.Random(5).sample(some, len(some)); f = HERE / f"data/mix/{name}.{v}.jsonl"
            write_jsonl(f, [examples.record(t2, t, {q["id"]: a}, {q["id"]: shares[t]} if shares and shares[t] else None) for _, t, a in some])
            if v == sys.argv[2].split(",")[0]: print(name, len(rows), {s: sum(r[0] == s for r in rows) for s in ("own", "goo", "two", "vocab")})
            jobs += [{"name": f"{name}-{v}", "practice": str(f), "exam": str(exam), "cut": 96, "last": 0, "seed": int(seed), **more} for seed in (sys.argv[3] if sys.argv[3:] else "1").split(",")]
    jobs.sort(key=lambda j: j["name"].split("-", 1)[1]); json.dump(jobs, open(sys.argv[1], "w")); print(len(jobs), "trainings")

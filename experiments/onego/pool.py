"""More opinions on every text of the big pools (mixes.py), each with the answers in another order -> data/pool.<set>.json: {text: {answer: share}}
    python3 pool.py <teacher> <opinions> [set,set]"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from mixes import HERE, NICHE, pool, examples
from local_decider import teacher
from local_decider.store import write_json
T = teacher.Ollama(sys.argv[1]); T.at_once, T.waited = 8, True; many = int(sys.argv[2])
for name in sys.argv[3].split(",") if sys.argv[3:] else NICHE:
    t = time.time(); task, rows = pool(name); q, texts = task["questions"][0], [r[1] for r in rows]; votes = [{a: 1} for _, _, a in rows]; groups = list(examples.label_groups(texts))
    def ask(job): n, g = job; return g, examples.label(T, task, q, [texts[i] for i in g], 50_000 * (n + 1) + g[0], print)
    with ThreadPoolExecutor(8) as ex:
        for g, got in ex.map(ask, [(n, g) for n in range(many) for g in groups]):
            for i, a in zip(g, got): votes[i][a] = votes[i].get(a, 0) + 1
    write_json(HERE / f"data/pool.{name}.json", {x: {a: n / (many + 1) for a, n in v.items()} for x, v in zip(texts, votes)})
    print(f"{name}: {len(texts)} texts, {time.time() - t:.0f} s, all the same for {sum(len(v) == 1 for v in votes) / len(votes):.0%}, the first answer outvoted for {sum(max(v, key=v.get) != r[2] for v, r in zip(votes, rows)) / len(rows):.0%}", flush=True)

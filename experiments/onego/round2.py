"""A second round inside one run: the finished first model answers a big pool of new texts, and the teacher's labels show where it goes wrong. Those texts are added and it trains again.
    . ../m1/env.sh; python3 round2.py score <gpu> <set,set>          the first model on the pool -> data/first.<set>.json. Needs a free card
    python3 round2.py jobs <jobs file> <variant,variant> <set,set> [seed,seed]
variants, all with the labels of pool.py (most votes of three): own (the first round's 450 again), random (450 more, any), hard (450 more on which the first model was wrong or least sure, only if the
teacher said the same three times), half (225 of each), fresh (900, none of the first round's), clean (450, none of the first round's)"""
import json, random, sys
from collections import Counter
from mixes import HERE, EX, B, pool, with_words, chosen, examples, read_json, read_lines, write_jsonl
FIRST = lambda name: (EX / "speed/data/home" / "projects/a5-asks" if name == "asks" else B / f"{name}-base-1") / "model"
OWN = ("own", "found")
def rec(task, t, a=None): return examples.record(task, t, {task["questions"][0]["id"]: a} if a else None)
def voted(name):
    task, rows = pool(name); votes = read_json(HERE / f"data/pool.{name}.json"); names = examples.names(task["questions"][0])
    return task, [(s, t, max(votes[t], key=votes[t].get), max(votes[t].values())) for s, t, _ in rows if t in votes and max(votes[t], key=votes[t].get) in names]
def take(rows, many, names, order=None):
    """`many` of them with the answers as even as they come; in this order, or any"""
    rows = rows if order else random.Random(8).sample(rows, len(rows)); piles = {n: [r for r in rows if r[2] == n] for n in names}; out = []
    while len(out) < many and any(piles.values()):
        for n in names:
            if piles[n] and len(out) < many: out.append(piles[n].pop(0))
    return out
if __name__ == "__main__" and sys.argv[1] == "score":
    from local_decider import engine
    pairs = {}
    for name in sys.argv[3].split(","):
        task, rows = voted(name); f = HERE / f"data/first.{name}.jsonl"; write_jsonl(f, [rec(task, r[1]) for r in rows]); engine.score(FIRST(name), [(f, HERE / f"data/first.{name}.json")], int(sys.argv[2]), HERE / "data/score.log")
        got = read_json(HERE / f"data/first.{name}.json")["rows"]; ok = [max(s := next(iter(g.values())), key=s.get) == r[2] for g, r in zip(got, rows)]; new = [x for x, r in zip(ok, rows) if r[0] not in OWN]; print(f"{name}: the first model agrees with the teacher on {sum(new) / len(new):.0%} of {len(new)} new texts", flush=True)
elif __name__ == "__main__":
    J = []; seeds = (sys.argv[5] if sys.argv[5:] else "1").split(",")
    for name in sys.argv[4].split(","):
        task, rows = voted(name); names = examples.names(task["questions"][0]); q = task["questions"][0]["id"]; got = read_json(HERE / f"data/first.{name}.json")["rows"]; margin = {}
        for g, r in zip(got, rows): s = next(iter(g.values())); margin[r[1]] = s[r[2]] - max(v for k, v in s.items() if k != r[2])      # below 0: wrong
        t2 = task if name == "asks" else with_words(task, name); exam = HERE / f"data/mix/{name}.exam.jsonl"
        if name == "asks": write_jsonl(exam, [rec(t2, r["text"], r["label"].lower()) for r in read_lines(EX / "deberta/data/fresh/human_asks.jsonl")])
        own, new = [r for r in rows if r[0] in OWN], [r for r in rows if r[0] not in OWN]; hard = sorted((r for r in new if r[3] > .99), key=lambda r: margin[r[1]])
        sets = {"own": own, "random": own + take(new, 450, names), "hard": own + take(hard, 450, names, True), "fresh": take(new, 900, names), "clean": take(new, 450, names)}
        some = take(hard, 225, names, True); sets["half"] = own + some + take([r for r in new if r not in some], 225, names); print(name, len(rows), "wrong among the new:", sum(margin[r[1]] < 0 for r in new), {k: (len(v), dict(Counter(r[2] for r in v))) for k, v in sets.items() if k in ("hard", "clean")})
        for v in sys.argv[3].split(","):
            f = HERE / f"data/mix/{name}.r2{v}.jsonl"; write_jsonl(f, [rec(t2, r[1], r[2]) for r in random.Random(5).sample(sets[v], len(sets[v]))]); J += [{"name": f"{name}-r2{v}", "practice": str(f), "exam": str(exam), "cut": 96, "last": 0, "seed": int(s)} for s in seeds]
    json.dump(J, open(sys.argv[2], "w")); print(len(J), "trainings")

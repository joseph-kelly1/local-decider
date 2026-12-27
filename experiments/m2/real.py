"""Do real inputs fix the teacher's examples? Four practice sets built from Cosmos QA's training half, whose answers are never used:
  labels300   people's stories, questions and options; Gemma only picks the answer (three votes)
  labels1200  the same, 1,200 of them, one vote
  stories300  people's stories only; Gemma writes the question and options, then answers blind (three votes)
  neutral300  the same, but Gemma isn't told to write a right answer, and the set is chosen so that length and copied words don't give it away
    . ../m1/env.sh; export LOCAL_DECIDER_HOME=$PWD/data/home; python3 real.py teach | python3 real.py neutral | python3 real.py train <set> <gpu>
    python3 real.py tune      400 more questions with people's answers -> ceiling/dev.jsonl, on which ../engines and ../deberta tune"""
import csv, json, random, re, sys, time
from pathlib import Path
from local_decider import engine, examples, report
from local_decider.plan import TEXT, listing, obj
from local_decider.run import Run, projects_dir
from local_decider.store import append_line, read_json, read_lines, write_jsonl
from local_decider.teacher import Ollama, ask_checked
D = Path(__file__).parent / "data"; C = D / "ceiling"
task = read_json(projects_dir() / "stories2" / "task.json")
people = [json.loads(l) for l in open(C / "train1200.jsonl")]        # the same questions that ceiling.py trains on


def save(name, rows, votes):
    out, clear, right = [], 0, []
    for r, v in zip(rows, votes):
        s = Run.settled(task, v, r["options"]); clear += s["clear"]["pick"]
        if "people" in r: right.append(s["answers"]["pick"] == r["people"])
        out.append(examples.record(task, r["text"], s["answers"], s["shares"], r["options"]))
    write_jsonl(C / f"{name}.jsonl", out)
    print(name, len(out), "| all votes agree", round(clear / len(out), 2), "| same as people", round(sum(right) / len(right), 3) if right else "unknown", flush=True)


def write(teacher, stories, seed):
    fields = {f"story {i}": obj(question=TEXT, best={**TEXT, "maxLength": 160}, wrong=listing({**TEXT, "maxLength": 160}, 3, 3)) for i in range(1, len(stories) + 1)}
    prompt = f"""Write realistic test data for a model that makes this decision:
Task: "{task['sentence']}"
Question: {task['questions'][0]['instructions']}

For each real story below write:
- question: one question about it, about a cause, motive, feeling, consequence or what probably happens next. Answering needs reading between the lines, not finding a sentence.
- best: the most plausible answer. It never repeats the story's own words.
- wrong: three believable answers that a careless reader might choose, using people and things from the story.
All four answers are alike in length and tone, at most 20 words.

""" + "\n\n".join(f"story {i}: {s}" for i, s in enumerate(stories, 1))
    return ask_checked(teacher, prompt, {"type": "object", "properties": fields, "required": list(fields)}, lambda a: [a[k] for k in fields], seed, .8, print, tries=2, otherwise=[None] * len(stories))


def neutral(teacher, stories, seed):
    fields = {f"story {i}": obj(question=TEXT, answers=listing({**TEXT, "maxLength": 160}, 4, 4)) for i in range(1, len(stories) + 1)}
    prompt = f"""Write realistic test data for a model that makes this decision:
Task: "{task['sentence']}"
Question: {task['questions'][0]['instructions']}

For each real story below write:
- question: one question about it, about a cause, motive, feeling, consequence or what probably happens next. Answering needs reading between the lines, not finding a sentence.
- answers: four short answers that four different readers might give. They contradict each other, so only one can be the most plausible. Don't show which one: each sounds sure of itself, each uses people and things from the story, and all are alike in length, detail and tone. At most 15 words each.

""" + "\n\n".join(f"story {i}: {s}" for i, s in enumerate(stories, 1))
    return ask_checked(teacher, prompt, {"type": "object", "properties": fields, "required": list(fields)}, lambda a: [a[k] for k in fields], seed, .8, print, tries=2, otherwise=[None] * len(stories))


def ranks(r, right):
    """Where the right answer stands among the options by length and by words shared with the story."""
    words = lambda t: re.findall(r"\w+", t.lower()); known = set(words(r["text"])); shared = lambda o: sum(w in known for w in words(o)) / max(1, len(words(o)))
    return [sum(f(o) < f(right) for o in r["options"]) for f in (len, shared)]


def fair(rows, n):
    """n rows in which the right answer is equally often the shortest, the second shortest, and so on; the same for shared words."""
    left, out, seen = list(rows), [], [[0] * 4, [0] * 4]
    while left and len(out) < n:
        r = min(left, key=lambda r: sum(seen[i][k] for i, k in enumerate(r["ranks"]))); left.remove(r); out.append(r)
        for i, k in enumerate(r["ranks"]): seen[i][k] += 1
    print("right answer by length and by shared words, lowest first:", seen); return out


if sys.argv[1] == "teach":
    t, clean = Ollama("gemma4:26b-a4b"), lambda s: " ".join(s.split())
    rows = [{"text": r["state"], "options": list(r["questions"]["pick"]["criteria"]), "people": r["questions"]["pick"]["label"]} for r in people]
    opts = [r["options"] for r in rows]
    save("labels300", rows[:300], examples.label_all(t, task, [r["text"] for r in rows[:300]], C / "votes300.jsonl", 11, lambda m: None, options=opts[:300]))
    save("labels1200", rows, examples.label_all(t, task, [r["text"] for r in rows], C / "votes1200.jsonl", 12, lambda m: None, votes=1, options=opts))
    stories = list(dict.fromkeys(r["text"].rsplit("\n\nQuestion: ", 1)[0] for r in rows))
    raw = C / "written.jsonl"
    for b in range(len(read_lines(raw)), 80):
        if sum(x is not None for l in read_lines(raw) for x in l["got"]) >= 310: break
        part = stories[b * 5:b * 5 + 5]; append_line(raw, {"stories": part, "got": write(t, part, 50 + b)})
    made = []
    for l in read_lines(raw):
        for s, x in zip(l["stories"], l["got"]):
            o = [clean(z) for z in [x["best"], *x["wrong"]]] if x else []
            if o and all(o) and len({z.lower() for z in o}) == 4 and max(map(len, o)) < 159:
                random.Random(len(made)).shuffle(o); made.append({"text": f"{s}\n\nQuestion: {clean(x['question'])}", "options": o, "intended": clean(x["best"])})
    made = made[:300]
    votes = examples.label_all(t, task, [r["text"] for r in made], C / "votesw.jsonl", 13, lambda m: None, options=[r["options"] for r in made])
    print("writer's own answer kept", sum(v["pick"].count(r["intended"]) >= 2 for v, r in zip(votes, made)) / len(made)); save("stories300", made, votes)
elif sys.argv[1] == "tune":       # no story from the exam or from the practice sets
    known = {r["context"].strip() for r in csv.DictReader(open(D / "cosmos.csv", encoding="utf-8"))}; rows = [r for r in csv.DictReader(open(D / "cosmos_train.csv", encoding="utf-8")) if r["context"].strip() not in known]
    random.Random(1).shuffle(rows); known, out = {r["state"].rsplit("\n\nQuestion: ", 1)[0] for r in people}, []
    for r in rows[1300:]:
        o = [" ".join(r[f"answer{i}"].split()) for i in range(4)]
        if len({x.lower() for x in o}) == 4 and r["context"].strip() not in known and len(out) < 400: out.append(examples.record(task, f"{r['context'].strip()}\n\nQuestion: {r['question'].strip()}", {"pick": o[int(r["label"])]}, options=o))
    write_jsonl(C / "dev.jsonl", out)
elif sys.argv[1] == "neutral":
    t, clean, raw, made = Ollama("gemma4:26b-a4b"), lambda s: " ".join(s.split()), C / "neutral.jsonl", []
    stories = list(dict.fromkeys(r["state"].rsplit("\n\nQuestion: ", 1)[0] for r in people))
    for b in range(len(read_lines(raw)), 120):
        part = stories[b * 5:b * 5 + 5]; append_line(raw, {"stories": part, "got": neutral(t, part, 300 + b)})
    for l in read_lines(raw):
        for s, x in zip(l["stories"], l["got"]):
            o = [clean(z) for z in x["answers"]] if x else []
            if len({z.lower() for z in o}) == 4 and all(o) and max(map(len, o)) < 159:
                random.Random(len(made)).shuffle(o); made.append({"text": f"{s}\n\nQuestion: {clean(x['question'])}", "options": o})
    votes = examples.label_all(t, task, [r["text"] for r in made], C / "votesn.jsonl", 14, lambda m: None, options=[r["options"] for r in made])
    both = [({**r, "ranks": ranks(r, v["pick"][0])}, v) for r, v in zip(made, votes) if len(set(v["pick"])) == 1]
    print("written", len(made), "all votes agree", len(both)); keep = fair([{**r, "votes": v} for r, v in both], 300); save("neutral300", keep, [r["votes"] for r in keep])
else:
    name, gpu = sys.argv[2], int(sys.argv[3]); start = time.time()
    engine.train(C / f"{name}.jsonl", C / f"model-{name}", gpu, 16, 2, 6e-5, 1, C / f"{name}.log", lambda m: None)
    engine.score(C / f"model-{name}", [(C / "exam300.jsonl", C / f"scores-{name}.json")], gpu, C / f"{name}.log")
    human = read_lines(D / "human_cosmos.jsonl")
    p = report.share(report.judged(task, [{**r, "answers": {"pick": r["label"]}, "clear": {"pick": True}} for r in human], read_json(C / f"scores-{name}.json")["rows"]))
    print(name, "right", round(p, 3), "+-", round(report.margin(p, 600), 3), f"{(time.time() - start) / 60:.0f} min", flush=True)

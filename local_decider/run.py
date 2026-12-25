"""The whole run, from sentence to scorecard. Every step saves its result, so the same command continues a stopped run."""
import json
import random
import time

from . import ask, engine, examples, pick, plan, report
from .store import Project, home, read_json, read_lines, slug, write_json, write_jsonl
from .teacher import Ollama

MODES = {   # examples per set
    "quick": {"practice": 300, "tuning": 200, "exam": 300},
    "full": {"practice": 1200, "tuning": 200, "exam": 500},
}
GOOD_ENOUGH = .95      # an untrained model that already matches the teacher this often isn't trained
TOO_UNCLEAR = .15      # rewrite the rules when the teacher splits on more than this share of the tuning set
REWRITES = 2
TOP_UPS = 2            # extra rounds for answers that came out short


class Run:
    def __init__(self, folder, address=None, restore=True, teacher=None, engine_module=engine, answer=None):
        """answer(question, number, total) gets one answer from the person. Without it nobody is asked and the teacher guesses."""
        self.p = Project(folder)
        self.p.lock()
        self.address, self.restore, self._teacher, self.engine, self.answer = address, restore, teacher, engine_module, answer

    # --- helpers

    @property
    def teacher(self):
        if self._teacher is None:
            self._teacher = Ollama(self.p.state.get("teacher"), self.address)
        if self.p.state.get("teacher") != self._teacher.model:
            self.p.state["teacher"] = self._teacher.model
            self.p.save()
        if "ollama_before" not in self.p.state:   # remember models the user keeps loaded, to put them back at the end
            pinned = [m for m in self._teacher.loaded() if m.get("expires_at", "") > "2100"]
            self.p.state["ollama_before"] = [{"name": m["name"], "context": m.get("context_length", 0)} for m in pinned]
            self.p.save()
        return self._teacher

    def step(self, name, title, work):
        if self.p.done(name):
            return
        self.p.log(title)
        start = time.time()
        info = work() or {}
        self.p.finish(name, time.time() - start, **info)

    @property
    def task(self):
        return read_json(self.p.path("task.json"))

    @property
    def settings(self):
        return {**MODES[self.p.state["mode"]], **self.p.state.get("overrides", {})}

    @property
    def size(self):
        """Which of the two small models this project uses. Settled once, so a resumed run doesn't switch."""
        if not self.p.state.get("size"):
            self.p.state["size"] = self.engine.best_size()
            self.p.save()
        return self.p.state["size"]

    def seed(self, name):
        return self.p.state["seed"] * 100_000 + 10_000 * ("plan", "exam", "tuning", "practice").index(name)

    def rows(self, name):
        return read_lines(self.p.path(f"{name}.rows.jsonl"))

    # --- steps

    def changing(self):
        """Whether the options come with each input."""
        if "options_change" not in self.p.state:
            self.p.state["options_change"] = pick.options_change(self.teacher, self.p.state["sentence"], self.seed("plan") + 51, self.p.log)
            self.p.save()
        return self.p.state["options_change"]

    def interview(self):
        """The only moment the run needs the person. Every answer is saved at once, and the time they take isn't counted."""
        state = self.p.state
        if "plan" in state["done"] or not self.answer:
            return
        self.step("questions", "working out what to ask you", lambda: write_json(self.p.path("questions.json"), ask.questions(
            self.teacher, state["sentence"], self.changing(), self.seed("plan") + 60, self.p.log)))
        questions, answers = read_json(self.p.path("questions.json")), state.setdefault("answers", [])
        for n, q in enumerate(questions[len(answers):], len(answers) + 1):
            given = self.answer(q, n, len(questions))
            answers.append({"question": q["question"], "answer": given})
            self.p.save()

    def plan(self):
        sentence, seed, changing = self.p.state["sentence"], self.seed("plan") + 1, self.changing()
        answers = self.p.state.get("answers", [])
        wanted = ask.request(sentence, answers)
        task = (pick if changing else plan).make_plan(self.teacher, wanted, seed, self.p.log)
        task.update(sentence=sentence, request=wanted, answers=answers)
        write_json(self.p.path("task.json"), task)
        if changing:
            self.p.log(f"  {task['questions'][0]['instructions']}  [options come with each input]")
            return
        for q in task["questions"]:
            self.p.log(f"  {q['instructions']}  [{' / '.join(examples.names(q))}]")

    def situations(self):
        question = self.task["questions"][0]
        if pick.is_pick(self.task):     # an input and its twin share a situation, and about four examples share one in all
            per_area = max(20, round(sum(self.settings[s] for s in examples.SETS) / 4 / len(self.task["areas"])))
            return pick.write_situations(self.teacher, self.task, self.p.path("situations.jsonl"), min(80, per_area), self.seed("plan") + 500, self.p.log)
        need = sum(self.settings[s] for s in examples.SETS) / len(question["options"])
        per_option = min(80, max(20, round(need / 5)))   # about five examples share a situation, written in different forms
        examples.write_situations(self.teacher, self.task, self.p.path("situations.jsonl"), per_option, self.seed("plan") + 500, self.p.log)

    def make(self, name):
        """Write and label one set. The labels often overrule the writer, which leaves some answers short, so top those up."""
        task, want, question = self.task, self.settings[name], self.task["questions"][0]
        seen = [examples.tokens(r["text"]) for other in examples.SETS if other != name for r in self.rows(other)]
        if pick.is_pick(task):
            return self.make_pick(name, want, seen)
        rows = self.write_and_label(name, 0, want, None, seen)
        overruled = sum(r["answers"] != r["intended"] for r in rows) / len(rows)
        for extra in range(1, TOP_UPS + 1):
            short = examples.shortfall(rows, question, want)
            if not short:
                break
            meant = {n: [r for r in rows if r["intended"][question["id"]] == n] for n in short}
            works = {n: max(.25, sum(r["answers"][question["id"]] == n for r in m) / len(m)) if m else .5 for n, m in meant.items()}
            need = max(short[n] / works[n] for n in short) * len(short)
            self.p.log(f"  topping up: {', '.join(short)}")
            rows += self.write_and_label(name, extra, round(min(need, want)), list(short), seen)
        rows = examples.balance(rows, question, want)
        write_jsonl(self.p.path(f"{name}.rows.jsonl"), rows)
        unclear = sum(not all(r["clear"].values()) for r in rows) / len(rows)
        counts = {n: sum(r["answers"][question["id"]] == n for r in rows) for n in examples.names(question)}
        self.p.log(f"  {len(rows)} examples; the teacher split on {unclear:.0%}; labels overruled the writer on {overruled:.0%}")
        return {"examples": len(rows), "unclear": round(unclear, 3), "overruled": round(overruled, 3), "answers": counts}

    def make_pick(self, name, want, seen):
        """One set whose options change with each input. Written in pairs, so an even number of examples is made and then cut."""
        p, task, seed = self.p, self.task, self.seed(name)
        situations, raw = read_lines(p.path("situations.jsonl")), p.path(f"{name}.written0.jsonl")
        usable = lambda b: [{**x, "spec": s} for s, x in zip(b["specs"], b["pairs"]) if x]
        batches = read_lines(raw)
        kept, pairs = pick.keep_new([x for b in batches for x in usable(b)], seen), -(-want // 2)
        for batch in range(len(batches), 3 * pairs // pick.WRITE_BATCH + 5):
            if len(kept) >= pairs:
                break
            specs = pick.specs(task, situations, name, batch, seed)
            line = {"specs": specs, "pairs": pick.write_batch(self.teacher, task, specs, seed + batch, p.log)}
            examples.append_line(raw, line)
            kept += pick.keep_new(usable(line), seen)
            if (batch + 1) % 10 == 0:
                p.log(f"  written {2 * len(kept)}/{want}")
        if len(kept) < pairs / 2:
            raise SystemExit(f"The teacher wrote only {2 * len(kept)} of {want} usable examples. A clearer sentence or a stronger teacher may help.")
        if len(kept) < pairs:
            p.log(f"  the teacher ran out of new ideas: {2 * len(kept)} of {want}")
        rows = pick.rows_of(kept, seed)[:want]
        labels = examples.label_all(self.teacher, task, [r["text"] for r in rows], p.path(f"{name}.votes0.jsonl"), seed + 500, p.log, options=[r["options"] for r in rows])
        rows = [{**r, **self.settled(task, v, r["options"])} for r, v in zip(rows, labels)]
        write_jsonl(p.path(f"{name}.rows.jsonl"), rows)
        unclear, overruled = sum(not r["clear"]["pick"] for r in rows) / len(rows), sum(r["answers"] != r["intended"] for r in rows) / len(rows)
        p.log(f"  {len(rows)} examples; the teacher split on {unclear:.0%}; labels overruled the writer on {overruled:.0%}")
        return {"examples": len(rows), "unclear": round(unclear, 3), "overruled": round(overruled, 3)}

    def write_and_label(self, name, part, want, only, seen):
        """One part of a set. `seen` holds every text so far; near-copies don't count, and it grows as texts are kept."""
        p, task, seed = self.p, self.task, self.seed(name) + 1000 * part
        situations = read_lines(p.path("situations.jsonl"))
        raw, votes = p.path(f"{name}.written{part}.jsonl"), p.path(f"{name}.votes{part}.jsonl")
        written = [(b["specs"][i], t) for b in read_lines(raw) for i, t in enumerate(b["texts"])]
        kept = examples.keep_new([{"text": t, "spec": s} for s, t in written], seen)
        for batch in range(len(written) // examples.WRITE_BATCH, 3 * want // examples.WRITE_BATCH + 5):
            if len(kept) >= want:
                break
            specs = examples.specs(task, situations, name, batch, seed, only)
            texts = examples.write_batch(self.teacher, task, specs, seed + batch, p.log)
            examples.append_line(raw, {"specs": specs, "texts": texts})
            kept += examples.keep_new([{"text": t, "spec": s} for s, t in zip(specs, texts)], seen)
            if (batch + 1) % 10 == 0:
                p.log(f"  written {len(kept)}/{want}")
        if not kept and not only:
            raise SystemExit("The teacher didn't write a single usable example. A clearer sentence or a stronger teacher may help.")
        if len(kept) < want:
            p.log(f"  the teacher ran out of new ideas: {len(kept)} of {want}")
        labels = examples.label_all(self.teacher, task, [r["text"] for r in kept], votes, seed + 500, p.log)
        return [{"text": r["text"], **self.settled(task, v), "intended": r["spec"]["answers"], "kind": r["spec"]["kind"], "messy": bool(r["spec"]["messy"])} for r, v in zip(kept, labels)]

    def clarify(self):
        """If the teacher often disagrees with itself, its rules are unclear. Rewrite them and keep the version it follows
        best. Every version has its own files, so a run stopped here still knows the earlier ones."""
        p, tries = self.p, []
        for version in range(REWRITES + 1):
            task_file, rows_file = p.path(f"task.v{version}.json"), p.path(f"tuning.v{version}.jsonl")
            if version == 0 and not rows_file.exists():
                write_json(task_file, self.task)
                write_jsonl(rows_file, self.rows("tuning"))
            if not task_file.exists():
                splits = [{"text": r["text"], "votes": v, "question": k} for r in rows for k, v in r["votes"].items() if len(set(v)) > 1]
                p.log(f"  the teacher split on {unclear:.0%} of examples; rewriting the rules")
                write_json(task_file, (pick if pick.is_pick(task) else plan).clarify(self.teacher, task, splits, self.seed("plan") + 900 + 10 * version, p.log))
            task = read_json(task_file)
            if not rows_file.exists():
                rows = read_lines(p.path("tuning.v0.jsonl"))
                votes = examples.label_all(self.teacher, task, [r["text"] for r in rows], p.path(f"tuning.votes.v{version}.jsonl"), self.seed("tuning") + 5000, p.log,
                                           options=[r["options"] for r in rows] if pick.is_pick(task) else None)
                write_jsonl(rows_file, [{**r, **self.settled(task, v, r.get("options"))} for r, v in zip(rows, votes)])
            rows = read_lines(rows_file)
            unclear = sum(not all(r["clear"].values()) for r in rows) / len(rows)
            tries.append((unclear, version, task, rows))
            if unclear <= TOO_UNCLEAR:
                break
        best = min(tries, key=lambda t: t[:2])
        write_json(p.path("task.json"), best[2])
        write_jsonl(p.path("tuning.rows.jsonl"), best[3])
        return {"unclear": [round(t[0], 3) for t in tries], "used": best[1]}

    @staticmethod
    def settled(task, votes, options=None):
        s = {q["id"]: examples.settle(examples.asked(q, options), votes[q["id"]]) for q in task["questions"]}
        return {"votes": votes, "answers": {k: x[0] for k, x in s.items()}, "shares": {k: x[1] for k, x in s.items()}, "clear": {k: x[2] for k, x in s.items()}}

    def gpu(self):
        found = self.engine.free_gpu(self._teacher or (self.teacher if self.engine is engine else None), self.p.log, self.size)
        return found if found else (None, 0)

    def records(self, name, short=False):
        path = self.p.path(f"{name}.short.jsonl" if short else f"{name}.jsonl")
        rows = [examples.record(self.task, r["text"], r["answers"], r["shares"] if name == "practice" else None, r.get("options")) for r in self.rows(name)]
        if short:
            rows = [examples.shorten(r) for r in rows]
        elif name == "practice" and examples.can_be_short(self.task):   # practise both forms
            rows = [examples.shorten(r) if i % 2 else r for i, r in enumerate(rows)]
        write_jsonl(path, rows)
        return path

    def trained_pairs(self, name):
        pairs = [(self.records(name), self.p.path(f"{name}.trained.json"))]
        return pairs + ([(self.records(name, True), self.p.path(f"{name}.short.json"))] if examples.can_be_short(self.task) else [])

    def judge(self, model, name, temperature=1.0):
        return report.judged(self.task, self.rows(name), read_json(self.p.path(f"{name}.{model}.json"))["rows"], temperature)

    def score_untrained(self):
        gpu, _ = self.gpu()
        self.engine.score(self.size, [(self.records("tuning"), self.p.path("tuning.untrained.json"))], gpu, self.p.path("engine.log"))
        right = report.share(self.judge("untrained", "tuning"))
        self.p.log(f"  the untrained model matches the teacher on {right:.0%} of tuning examples")
        return {"accuracy": right}

    @property
    def skip_training(self):
        return self.p.state["done"]["score untrained"]["accuracy"] >= GOOD_ENOUGH and not self.p.state.get("always_train")

    def train(self):
        gpu, free = self.gpu()
        if gpu is None:
            self.p.log("  there is no graphics card that can do this, so the processor does it; expect it to take a while")
        self.engine.train(self.records("practice"), self.p.path("model"), gpu, free, self.size, self.engine.epochs(len(self.rows("practice"))), self.p.state["seed"], self.p.path("engine.log"), self.p.log)
        self.engine.score(self.p.path("model"), self.trained_pairs("tuning"), gpu, self.p.path("engine.log"))
        right = report.share(self.judge("trained", "tuning"))
        self.p.log(f"  the trained model matches the teacher on {right:.0%} of tuning examples")
        return {"accuracy": right}

    def choose(self):
        """Pick the model and its confidence settings on the tuning set only."""
        options = ["untrained"] + ([] if self.skip_training else ["trained"])
        found = {}      # "short" is the trained model given option names only
        for model in options + (["short"] if "trained" in options and self.p.path("tuning.short.json").exists() else []):
            t = report.fit_temperature(self.task, self.rows("tuning"), read_json(self.p.path(f"tuning.{model}.json"))["rows"])
            lines = self.judge(model, "tuning", t)
            found[model] = {"temperature": t, "accuracy": report.share(lines), "log_loss": report.log_loss(lines),
                            "cutoffs": {q["id"]: report.fit_cutoff([j for j in lines if j["q"] == q["id"]]) for q in self.task["questions"]}}
        best = max(options, key=lambda m: (found[m]["accuracy"], -found[m]["log_loss"]))
        if best == "trained":
            self.engine.set_temperature(self.p.path("model"), found[best]["temperature"])
        write_json(self.p.path("choice.json"), {"model": best, "all": found})
        self.p.log(f"  using the {best} model")

    def exam(self):
        """Taken once, after every choice has been made."""
        gpu, _ = self.gpu()
        data = self.records("exam")
        self.engine.score(self.size, [(data, self.p.path("exam.untrained.json"))], gpu, self.p.path("engine.log"))
        if not self.skip_training:
            self.engine.score(self.p.path("model"), self.trained_pairs("exam"), gpu, self.p.path("engine.log"))
        return {"device": "cpu" if gpu is None else "gpu"}

    def card(self):
        choice, task, state = read_json(self.p.path("choice.json")), self.task, self.p.state
        model, found = choice["model"], choice["all"]
        lines, base = self.judge(model, "exam", found[model]["temperature"]), self.judge("untrained", "exam", found["untrained"]["temperature"])
        only = lambda rows, qid: [j for j in rows if j["q"] == qid]
        exam = {q["id"]: report.measure(only(lines, q["id"]), found[model]["cutoffs"][q["id"]]) for q in task["questions"]}
        short = None
        if model == "trained" and "short" in found:
            lines_short = self.judge("short", "exam", found["short"]["temperature"])
            short = {"temperature": found["short"]["temperature"], "cutoffs": found["short"]["cutoffs"],
                     "exam": {q["id"]: report.measure(only(lines_short, q["id"]), found["short"]["cutoffs"][q["id"]]) for q in task["questions"]},
                     "use": found["short"]["accuracy"] >= found["trained"]["accuracy"] - .03}
        order = lines[:]
        random.Random(0).shuffle(order)
        levels = ["ready", "use with review", "not reliable"]
        card = {"task": {k: task[k] for k in ("title", "sentence", "answers", "questions", "rules", "assumptions", "option_is", "fewest_options", "most_options") if k in task}, "model": model, "exam": exam,
                "untrained_exam": {q["id"]: report.measure(only(base, q["id"]), found["untrained"]["cutoffs"][q["id"]]) for q in task["questions"]},
                "short": short, "cutoffs": found[model]["cutoffs"], "temperature": found[model]["temperature"], "verdict": max((report.verdict(m) for m in exam.values()), key=levels.index),
                "right": [j for j in order if j["right"]][:3], "wrong": [j for j in order if not j["right"]][:5], "teacher": state["teacher"], "base": self.engine.SIZES[self.size][0], "size": self.size,
                "trained": model == "trained", "why_untrained": "the untrained model was already good enough" if self.skip_training else "training didn't beat the untrained model",
                "practice": len(self.rows("practice")), "tuning": len(self.rows("tuning")), "exam_size": len(self.rows("exam")), "mode": state["mode"],
                "ms_each": read_json(self.p.path(f"exam.{model}.json"))["ms_each"], "device": state["done"]["exam"]["device"], "minutes": sum(s["seconds"] for s in state["done"].values()) / 60}
        if pick.is_pick(task) and card["verdict"] == "ready":      # its own exam is too easy to promise that; see experiments/m2
            card["verdict"] = "use with review"
        write_json(self.p.path("scorecard.json"), card)
        self.p.path("scorecard.md").write_text(report.scorecard(card), encoding="utf-8")

    def put_back(self):
        """Reload models the user keeps in Ollama permanently. Runs after a failure too."""
        before = self.p.state.get("ollama_before") or []
        if not (self.restore and before and self._teacher):
            return
        try:
            if any(m["name"] == self._teacher.model for m in self._teacher.loaded()) and self._teacher.model not in [b["name"] for b in before]:
                self._teacher.unload(self._teacher.model)
            for m in before:
                self.p.log(f"loading {m['name']} into Ollama again")
                self._teacher.load(m["name"], m["context"], True)
        except Exception as error:   # the result matters more than this
            self.p.log(f"  couldn't: {error}")

    def go(self):
        try:
            self.interview()
            if self.engine is engine:
                engine.setup(self.p.log)
            self.step("plan", "planning the task", self.plan)
            self.step("situations", "thinking of situations", self.situations)
            self.step("tuning", "making the tuning set", lambda: self.make("tuning"))
            self.step("clarify", "checking that the rules are clear", self.clarify)
            self.step("exam set", "making the exam", lambda: self.make("exam"))
            self.step("score untrained", "scoring the untrained model", self.score_untrained)
            if not self.skip_training:
                self.step("practice", "making practice examples", lambda: self.make("practice"))
                self.step("train", "training", self.train)
            self.step("choose", "choosing and calibrating", self.choose)
            self.step("exam", "taking the exam", self.exam)
            self.step("card", "writing the scorecard", self.card)
        finally:
            self.put_back()
            self.p.unlock()
        return read_json(self.p.path("scorecard.json"))


def projects_dir():
    return home() / "projects"


def start(sentence, mode="quick", name=None, teacher=None, seed=1, always_train=False, size=None):
    """The folder for this sentence. The same sentence and mode give the same folder, so repeating a command continues it."""
    folder = projects_dir() / (name or f"{slug(sentence)}-{mode}")
    state = read_json(folder / "run.json")
    if state is None:
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "run.json", {"sentence": sentence, "mode": mode, "seed": seed, "teacher": teacher, "always_train": always_train, "size": size, "done": {}})
    elif state["sentence"] != sentence or state["mode"] != mode:
        raise SystemExit(f"{folder.name} already exists for another sentence or mode. Choose another --name.")
    return folder

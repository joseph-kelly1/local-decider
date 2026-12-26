"""The whole run, from sentence to scorecard. Every step saves its result, so the same command continues a stopped run."""
import json
import random
import time

from . import ask, engine, examples, find, pick, plan, remote, report, timing
from .store import Project, home, read_json, read_lines, slug, write_json, write_jsonl
from .teacher import MOST_AT_ONCE, Server, TeacherError, ahead, connect

MODES = {   # examples per set
    "quick": {"practice": 300, "tuning": 200, "exam": 300},
    "full": {"practice": 1200, "tuning": 200, "exam": 500},
}
GOOD_ENOUGH = .95      # an untrained model that already matches the teacher this often isn't trained
TOO_UNCLEAR = .15      # rewrite the rules when the teacher splits on more than this share of the tuning set
REWRITES = 2
TOP_UPS = 2            # extra rounds for answers that came out short
RARE = .04             # stop looking for an answer once fewer of the texts than this have it
CHECKED, AGREE = 40, .9        # the lead model labels this many of the helper's examples again; below this agreement it labels everything itself
SEARCH_MOST = 3        # look through at most this many real texts for every one needed
BLOCKED = (lambda dataset, texts: False), frozenset()      # experiments keep their exam's own datasets and texts out with this


class Run:
    def __init__(self, folder, address=None, restore=True, teacher=None, engine_module=engine, answer=None, lead=None):
        """answer(question, number, total) gets one answer from the person. Without it nobody is asked and the teacher guesses."""
        self.p = Project(folder)
        self.p.lock()
        self.address, self.restore, self._teacher, self._lead, self.engine, self.answer = address, restore, teacher, lead, engine_module, answer
        self._ollama, self._slow = False, False
        if self.engine is engine:
            engine.LIMITS.update(self.p.state.get("limits") or {})
            if self.p.state.get("remote"):
                self.engine = remote.Remote(self.p.state["remote"], self.p.dir.name)
                if self.p.state.get("ollama_there"):
                    self.address = self.engine.tunnel()

    # --- helpers

    @property
    def teacher(self):
        if self._teacher is None:
            self._teacher = connect(self.p.state.get("teacher"), self.address)
        if self.p.state.get("teacher") != self._teacher.model:
            self.p.state["teacher"] = self._teacher.model
            self.p.save()
        if "ollama_before" not in self.p.state:   # remember models the user keeps loaded, to put them back at the end
            self.p.state["ollama_before"] = []
            pinned = [m for m in (self.ollama.loaded() if self.ollama else []) if m.get("expires_at", "") > "2100"]
            self.p.state["ollama_before"] = [{"name": m["name"], "context": m.get("context_length", 0)} for m in pinned]
            self.p.save()
        return self._teacher

    @property
    def lead(self):
        """The model that asks the person, plans, writes the rules and checks the other one's work. Often it is the same one."""
        if self._lead is None:
            name = self.p.state.get("lead")
            self._lead = connect(name, self.address) if name and name != self.teacher.model else self.teacher
        return self._lead

    @property
    def ollama(self):
        """The Ollama on this machine, even if the teacher is an account: it may be holding memory that training needs."""
        if self._ollama is False:
            self._ollama = next((t for t in (self.teacher, self.lead) if hasattr(t, "loaded")), None)
            if not self._ollama:
                try:
                    self._ollama = Server(self.address)
                except SystemExit:
                    self._ollama = None
        return self._ollama

    @property
    def two(self):
        return self.lead is not self.teacher

    def label(self, texts, path, seed, options=None, task=None):
        """Votes for every text. When the helper isn't sure of one, the lead model decides."""
        p, task = self.p, task or self.task
        if self.p.state.get("lead_labels"):
            return examples.label_all(self.lead, task, texts, path.with_suffix(".lead.jsonl"), seed, p.log, 1, options, self.telling("answered"))
        votes = examples.label_all(self.teacher, task, texts, path, seed, p.log, options=options, tell=self.telling("answered"))
        unsure = [i for i, v in enumerate(votes) if any(len(set(x)) > 1 for x in v.values())]
        if self.two and unsure:
            p.log(f"  the lead model settles {len(unsure)} doubtful ones")
            for i, v in zip(unsure, self.second(texts, path, seed, unsure, options, task)):
                votes[i] = {k: x + v[k] * (len(x) + 1) for k, x in votes[i].items()}      # outvotes the helper; it still counts as unclear
        return votes

    def second(self, texts, path, seed, which, options=None, task=None):
        """One answer from the lead model for some of the texts."""
        return examples.label_all(self.lead, task or self.task, [texts[i] for i in which], path.with_suffix(".second.jsonl"), seed + 77, self.p.log, 1, options and [options[i] for i in which])

    def check_helper(self):
        """Compare the two models on examples the helper was sure about. If they differ too often, the lead model labels from now on."""
        rows = self.rows("tuning")
        some = random.Random(self.p.state["seed"]).sample([r for r in rows if all(r["clear"].values())] or rows, k=min(CHECKED, len(rows), sum(all(r["clear"].values()) for r in rows) or len(rows)))
        options = [r["options"] for r in some] if pick.is_pick(self.task) else None
        mine = self.second([r["text"] for r in some], self.p.path("helper.check.jsonl"), self.seed("tuning") + 8000, range(len(some)), options)
        agree = sum(all(v[k][0] == a for k, a in r["answers"].items()) for r, v in zip(some, mine)) / len(some)
        self.p.log(f"  the two models agree on {agree:.0%} of {len(some)} examples")
        if agree < AGREE:
            self.p.log("  that's too little, so the lead model labels all the examples itself")
            self.p.state["lead_labels"] = True
            self.p.save()
            votes = self.label([r["text"] for r in rows], self.p.path("tuning.again.jsonl"), self.seed("tuning") + 8500, [r["options"] for r in rows] if pick.is_pick(self.task) else None)
            write_jsonl(self.p.path("tuning.rows.jsonl"), [{**r, **self.settled(self.task, v, r.get("options"))} for r, v in zip(rows, votes)])
        return {"agree": round(agree, 3), "of": len(some)}

    def warn_if_slow(self):
        """Ollama can lose the graphics card while it runs, for example in Docker after a system update. It then says nothing and gets very slow."""
        if self._slow or not self._teacher or not getattr(self._teacher, "is_local", False) or not self.engine.gpus():
            return
        try:
            if any(m["name"] == self._teacher.model and m.get("size") and not m.get("size_vram") for m in self._teacher.loaded()):
                self._slow = True
                self.p.log("  careful: Ollama isn't using the graphics card, so this will be very slow. Restarting Ollama usually helps; this run can be stopped and continued.")
        except TeacherError:
            pass

    def step(self, name, title, work):
        if self.p.done(name):
            return
        self.p.log(title)
        self.warn_if_slow()
        self.p.begin(name)
        info = work() or {}
        self.p.finish(name, self.p.spent(), **info)

    def telling(self, what, share=1.0):
        """A function that notes how far the current step is, for the time left. `share`: how much of the rest of the step this part is."""
        start = self.p.part
        return lambda done, of: self.p.tell(start + (1 - start) * share * min(1, done / max(1, of)), what, min(done, of), of)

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
            self.p.state["options_change"] = pick.options_change(self.lead, self.p.state["sentence"], self.seed("plan") + 51, self.p.log)
            self.p.save()
        return self.p.state["options_change"]

    def interview(self):
        """The only moment the run needs the person. Every answer is saved at once, and the time they take isn't counted."""
        state = self.p.state
        if "plan" in state["done"] or not self.answer:
            return
        self.think_of_questions()
        questions, answers = read_json(self.p.path("questions.json")), state.setdefault("answers", [])
        for n, q in enumerate(questions[len(answers):], len(answers) + 1):
            given = self.answer(q, n, len(questions))
            answers.append({"question": q["question"], "answer": given})
            self.p.save()

    def think_of_questions(self):
        self.step("questions", "working out what to ask you", lambda: write_json(self.p.path("questions.json"), ask.questions(
            self.lead, self.p.state["sentence"], self.changing(), self.seed("plan") + 60, self.p.log)))

    def plan(self):
        sentence, seed, changing = self.p.state["sentence"], self.seed("plan") + 1, self.changing()
        answers = self.p.state.get("answers", [])
        wanted = ask.request(sentence, answers)
        task = (pick if changing else plan).make_plan(self.lead, wanted, seed, self.p.log)
        task.update(sentence=sentence, request=wanted, answers=answers)
        write_json(self.p.path("task.json"), task)
        if changing:
            self.p.log(f"  {task['questions'][0]['instructions']}  [options come with each input]")
            return
        for q in task["questions"]:
            self.p.log(f"  {q['instructions']}  [{' / '.join(examples.names(q))}]")

    def situations(self, only=None):
        """Ideas for what the teacher writes about. Made when they are first needed, and only for the answers that need them."""
        question = self.task["questions"][0]
        if pick.is_pick(self.task):     # an input and its twin share a situation, and about four examples share one in all
            per_area = max(20, round(sum(self.settings[s] for s in examples.SETS) / 4 / len(self.task["areas"])))
            return pick.write_situations(self.teacher, self.task, self.p.path("situations.jsonl"), min(80, per_area), self.seed("plan") + 500, self.p.log)
        need = sum(self.settings[s] for s in examples.SETS) / len(question["options"])
        per_option = min(80, max(20, round(need / 5)))   # about five examples share a situation, written in different forms
        examples.write_situations(self.teacher, self.task, self.p.path("situations.jsonl"), per_option, self.seed("plan") + 500, self.p.log, only)

    def look_for_real(self):
        """Real examples from open datasets. The first answer of the teacher sorts them, so that every possible answer gets its
        share and texts that have nothing to do with the task are dropped. Real examples then go into all three sets."""
        p, task, seed, s = self.p, self.task, self.seed("plan") + 700, self.settings
        if p.state.get("no_search"):
            return {"found": 0}
        try:
            if not p.path("sources.json").exists():
                write_json(p.path("sources.json"), find.sources(self.lead, task, wanted_words(p.state), seed, p.log, BLOCKED[0], self.teacher))
            chosen, need = read_json(p.path("sources.json")), sum(s[n] for n in examples.SETS)
            if chosen and not p.path("pool.jsonl").exists():
                write_jsonl(p.path("pool.jsonl"), find.pool(chosen, SEARCH_MOST * need, seed, BLOCKED[1]))
        except find.Offline as error:
            p.log(f"  can't reach the public datasets ({error}); the teacher writes everything")
            return {"found": 0}
        texts = read_lines(p.path("pool.jsonl"))
        if len(texts) < 20:
            p.log("  nothing suitable; the teacher writes the examples")
            return {"found": 0}
        kept = texts[:need] if pick.is_pick(task) else self.sort_real(texts, need, seed)
        if not kept:
            return {"found": 0, "looked_at": len(texts)}
        kept = find.hide_names(self.teacher, kept, seed + 900, p.log)
        # dealt out like cards, answer by answer, so that every set gets its part of each
        kept = sorted(enumerate(kept), key=lambda x: (x[1].get("first", ""), x[0]))
        shares = [n for n in examples.SETS for _ in range(max(1, round(20 * s[n] / need)))]
        random.Random(seed).shuffle(shares)
        for i, (_, r) in enumerate(kept):
            r["set"] = shares[i % len(shares)]
        write_jsonl(p.path("real.jsonl"), [r for _, r in kept])
        used = {}
        for _, r in kept:
            used[r["source"]] = used.get(r["source"], 0) + 1
        write_json(p.path("sources.json"), [{**d, "used": used.get(d["id"], 0)} for d in chosen])
        p.log(f"  kept {len(kept)} real examples from {len(used)} datasets")
        return {"found": len(kept), "looked_at": len(texts)}

    def sort_real(self, texts, need, seed):
        """One quick answer per text, until every answer has its share. Texts come from the datasets that have most of what is still
        missing. Everything looked at is saved; a resumed run makes the same choices again and so needs no second look."""
        names, path = examples.names(self.task["questions"][0]), self.p.path("real.first.jsonl")
        fair, seen, kept, counts, looked, rounds = need / len(names), [], [], {}, {}, 0
        waiting, given = {}, {d["id"]: d.get("answers") or dict.fromkeys(names, 1 / len(names)) for d in read_json(self.p.path("sources.json"))}
        for i, r in enumerate(texts):
            waiting.setdefault(r["source"], []).append(i)
        said = {tuple(x["texts"]): x["answers"] for x in read_lines(path)}
        ask = lambda some: find.fitting(self.teacher, self.task, [texts[i]["text"] for i in some], seed + some[0], self.p.log)

        def chance(source, missing):        # how often a text from there has a missing answer; begins with the search's own sample
            here = looked.get(source, {})
            return (sum(here.get(n, 0) + 5 * given.get(source, {}).get(n, 0) for n in missing) + .5) / (sum(here.values()) + 5)
        tell = self.telling("found", .9)
        while True:
            missing = [n for n in names if counts.get(n, 0) < fair]
            chances = {s: chance(s, missing) for s, w in waiting.items() if w}
            if not missing or not chances or max(chances.values()) < RARE or sum(sum(h.values()) for h in looked.values()) >= SEARCH_MOST * need:
                break       # everything is found, or what is still missing hardly ever comes by
            good = [s for s in chances if chances[s] >= max(chances.values()) / 2]
            groups = []
            for _ in range(MOST_AT_ONCE if hasattr(self.teacher, "at_once") else 1):       # always as many, so that a resumed run groups them the same way
                some = []
                while len(some) < examples.LABEL_BATCH and any(waiting[s] for s in good):
                    some += [waiting[s].pop(0) for s in good if waiting[s]][:examples.LABEL_BATCH - len(some)]
                groups += [some] if some else []
            for some, answers in ahead(self.teacher, lambda g: said.get(tuple(g)) or ask(g), groups):
                if tuple(some) not in said:
                    examples.append_line(path, {"texts": some, "answers": answers})
                for i, a in zip(some, answers):
                    r, words = texts[i], examples.tokens(texts[i]["text"])
                    here = looked.setdefault(r["source"], {})
                    here[a] = here.get(a, 0) + 1
                    if a != find.NONE and counts.get(a, 0) < 1.1 * fair and words and not examples.is_copy(words, seen):
                        seen.append(words)
                        counts[a] = counts.get(a, 0) + 1
                        kept.append({**r, "first": a})
                rounds += 1
                tell(len(kept), need)
                if rounds % 10 == 0:
                    self.p.log(f"  looked at {sum(sum(h.values()) for h in looked.values())}; kept {len(kept)}/{need}")
        return self.no_giveaway(kept, counts, fair)

    def no_giveaway(self, kept, counts, fair):
        """If only some answers had real examples, "sounds real" would give those answers away. In our tests that made models worse
        (experiments/found). So real examples are used only if at most a quarter of the answers lack them, which with two or three
        answers means none; then leave room for written examples of every answer."""
        names = examples.names(self.task["questions"][0])
        covered = [n for n in names if counts.get(n, 0) >= .4 * fair]
        if len(covered) == len(names):
            return kept
        if len(names) - len(covered) > len(names) // 4:
            self.p.log(f"  enough real examples turned up for only {len(covered)} of {len(names)} answers; that would mislead the model, so the teacher writes them all")
            return []
        out, used = [], {}
        for r in kept:
            used[r["first"]] = used.get(r["first"], 0) + 1
            if used[r["first"]] <= .7 * fair:
                out.append(r)
        return out

    def real(self, name):
        """This set's real examples, labelled like the written ones."""
        rows, task = [r for r in read_lines(self.p.path("real.jsonl")) if r["set"] == name], self.task
        if not rows:
            return []
        labels = self.label([r["text"] for r in rows], self.p.path(f"{name}.votesreal.jsonl"), self.seed(name) + 7000, [r["options"] for r in rows] if pick.is_pick(task) else None)
        return [{**{k: r[k] for k in ("text", "options", "source") if k in r}, **self.settled(task, v, r.get("options"))} for r, v in zip(rows, labels)]

    def make(self, name):
        """Write and label one set. The labels often overrule the writer, which leaves some answers short, so top those up."""
        task, want, question = self.task, self.settings[name], self.task["questions"][0]
        seen = [examples.tokens(r["text"]) for other in examples.SETS if other != name for r in self.rows(other)]
        if pick.is_pick(task):
            return self.make_pick(name, want, seen)
        real = self.real(name)
        seen += [examples.tokens(r["text"]) for r in real]
        short = examples.shortfall(real, question, want) if real else None      # real examples first; only gaps are written
        rows = real + (self.write_and_label(name, 0, sum(short.values()), list(short), seen) if short else [] if real else self.write_and_label(name, 0, want, None, seen))
        for extra in range(1, TOP_UPS + 1):
            short = examples.shortfall(rows, question, want)
            if not short:
                break
            meant = {n: [r for r in rows if "intended" in r and r["intended"][question["id"]] == n] for n in short}
            works = {n: max(.25, sum(r["answers"][question["id"]] == n for r in m) / len(m)) if m else .5 for n, m in meant.items()}
            need = max(short[n] / works[n] for n in short) * len(short)
            self.p.log(f"  topping up: {', '.join(short)}")
            rows += self.write_and_label(name, extra, round(min(need, want)), list(short), seen)
        rows = examples.balance(rows, question, want)
        write_jsonl(self.p.path(f"{name}.rows.jsonl"), rows)
        counts = {n: sum(r["answers"][question["id"]] == n for r in rows) for n in examples.names(question)}
        return {**self.about_set(rows), "answers": counts}

    def about_set(self, rows):
        written = [r for r in rows if "intended" in r]
        unclear, overruled = sum(not all(r["clear"].values()) for r in rows) / len(rows), sum(r["answers"] != r["intended"] for r in written) / max(1, len(written))
        self.p.log(f"  {len(rows)} examples, {len(rows) - len(written)} of them real; the teacher split on {unclear:.0%}" + (f"; labels overruled the writer on {overruled:.0%}" if written else ""))
        return {"examples": len(rows), "real": len(rows) - len(written), "unclear": round(unclear, 3), "overruled": round(overruled, 3)}

    def make_pick(self, name, want, seen):
        """One set whose options change with each input. Written in pairs, so an even number of examples is made and then cut."""
        p, task, seed, real = self.p, self.task, self.seed(name), self.real(name)[:want]
        want -= len(real)
        if real and want < .15 * self.settings[name]:
            write_jsonl(p.path(f"{name}.rows.jsonl"), real)
            return self.about_set(real)
        seen += [examples.tokens(r["text"]) for r in real]
        self.situations()
        situations, raw = read_lines(p.path("situations.jsonl")), p.path(f"{name}.written0.jsonl")
        usable = lambda b: [{**x, "spec": s} for s, x in zip(b["specs"], b["pairs"]) if x]
        batches = read_lines(raw)
        kept, pairs = pick.keep_new([x for b in batches for x in usable(b)], seen), -(-want // 2)

        def write(batch):
            specs = pick.specs(task, situations, name, batch, seed)
            return {"specs": specs, "pairs": pick.write_batch(self.teacher, task, specs, seed + batch, p.log)}
        tell = self.telling("written", .55)
        for batch, line in ahead(self.teacher, write, range(len(batches), 3 * pairs // pick.WRITE_BATCH + 5), lambda: -((len(kept) - pairs) // pick.WRITE_BATCH)) if len(kept) < pairs else ():
            examples.append_line(raw, line)
            kept += pick.keep_new(usable(line), seen)
            tell(2 * len(kept), want)
            if len(kept) >= pairs:
                break
            if (batch + 1) % 10 == 0:
                p.log(f"  written {2 * len(kept)}/{want}")
        if len(kept) < pairs / 2:
            raise SystemExit(f"The teacher wrote only {2 * len(kept)} of {want} usable examples. A clearer sentence or a stronger teacher may help.")
        if len(kept) < pairs:
            p.log(f"  the teacher ran out of new ideas: {2 * len(kept)} of {want}")
        rows = pick.rows_of(kept, seed)[:want]
        labels = self.label([r["text"] for r in rows], p.path(f"{name}.votes0.jsonl"), seed + 500, [r["options"] for r in rows])
        rows = real + [{**r, **self.settled(task, v, r["options"])} for r, v in zip(rows, labels)]
        write_jsonl(p.path(f"{name}.rows.jsonl"), rows)
        return self.about_set(rows)

    def write_and_label(self, name, part, want, only, seen):
        """One part of a set. `seen` holds every text so far; near-copies don't count, and it grows as texts are kept."""
        p, task, seed = self.p, self.task, self.seed(name) + 1000 * part
        self.situations(only)
        situations = read_lines(p.path("situations.jsonl"))
        raw, votes = p.path(f"{name}.written{part}.jsonl"), p.path(f"{name}.votes{part}.jsonl")
        like = [r["text"] for r in read_lines(p.path("real.jsonl"))]
        written = [(b["specs"][i], t) for b in read_lines(raw) for i, t in enumerate(b["texts"])]
        kept = examples.keep_new([{"text": t, "spec": s} for s, t in written], seen)

        def write(batch):
            specs = examples.specs(task, situations, name, batch, seed, only, like)
            return specs, examples.write_batch(self.teacher, task, specs, seed + batch, p.log)
        tell = self.telling("written", .55)
        for batch, (specs, texts) in ahead(self.teacher, write, range(len(written) // examples.WRITE_BATCH, 3 * want // examples.WRITE_BATCH + 5), lambda: -((len(kept) - want) // examples.WRITE_BATCH)) if len(kept) < want else ():
            examples.append_line(raw, {"specs": specs, "texts": texts})
            kept += examples.keep_new([{"text": t, "spec": s} for s, t in zip(specs, texts)], seen)
            tell(len(kept), want)
            if len(kept) >= want:
                break
            if (batch + 1) % 10 == 0:
                p.log(f"  written {len(kept)}/{want}")
        if not kept and not only:
            raise SystemExit("The teacher didn't write a single usable example. A clearer sentence or a stronger teacher may help.")
        if len(kept) < want:
            p.log(f"  the teacher ran out of new ideas: {len(kept)} of {want}")
        labels = self.label([r["text"] for r in kept], votes, seed + 500)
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
                write_json(task_file, (pick if pick.is_pick(task) else plan).clarify(self.lead, task, splits, self.seed("plan") + 900 + 10 * version, p.log))
            task = read_json(task_file)
            if not rows_file.exists():
                rows = read_lines(p.path("tuning.v0.jsonl"))
                votes = self.label([r["text"] for r in rows], p.path(f"tuning.votes.v{version}.jsonl"), self.seed("tuning") + 5000,
                                   [r["options"] for r in rows] if pick.is_pick(task) else None, task)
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
        found = self.engine.free_gpu(self.ollama if self._teacher or hasattr(self.engine, "setup") else None, self.p.log, self.size)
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
        return {"accuracy": right, "skip": right >= GOOD_ENOUGH and not self.p.state.get("always_train")}

    @property
    def skip_training(self):
        return self.p.state["done"]["score untrained"]["accuracy"] >= GOOD_ENOUGH and not self.p.state.get("always_train")

    def train(self):
        gpu, free = self.gpu()
        if gpu is None:
            self.p.log("  there is no graphics card that can do this, so the processor does it; expect it to take a while")
        self.engine.train(self.records("practice"), self.p.path("model"), gpu, free, self.size, self.engine.epochs(len(self.rows("practice"))), self.p.state["seed"], self.p.path("engine.log"), self.p.log, self.telling("practised", .97))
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
                "right": [j for j in order if j["right"]][:3], "wrong": [j for j in order if not j["right"]][:5], "teacher": state["teacher"], "lead": self.lead.model if self.two else None, "helper_agrees": state["done"].get("check helper", {}).get("agree"), "lead_labels": bool(state.get("lead_labels")), "base": self.engine.SIZES[self.size][0], "size": self.size,
                "trained": model == "trained", "why_untrained": "the untrained model was already good enough" if self.skip_training else "training didn't beat the untrained model",
                "sources": [d for d in read_json(self.p.path("sources.json"), []) if d.get("used")], "real": {n: sum("source" in r for r in self.rows(n)) for n in examples.SETS},
                "practice": len(self.rows("practice")), "tuning": len(self.rows("tuning")), "exam_size": len(self.rows("exam")), "mode": state["mode"],
                "ms_each": read_json(self.p.path(f"exam.{model}.json"))["ms_each"], "device": state["done"]["exam"]["device"], "minutes": sum(s["seconds"] for s in state["done"].values()) / 60}
        if pick.is_pick(task) and card["verdict"] == "ready":      # its own exam is too easy to promise that; see experiments/m2
            card["verdict"] = "use with review"
        write_json(self.p.path("scorecard.json"), card)
        self.p.path("scorecard.md").write_text(report.scorecard(card), encoding="utf-8")

    def put_back(self):
        """Reload models the user keeps in Ollama permanently. Runs after a failure too."""
        before = self.p.state.get("ollama_before") or []
        if not (self.restore and before and self._teacher and self.ollama):
            return
        try:
            for ours in {self.teacher.model, self.lead.model} - {b["name"] for b in before}:
                if any(m["name"] == ours for m in self.ollama.loaded()):
                    self.ollama.unload(ours)
            for m in before:
                self.p.log(f"loading {m['name']} into Ollama again")
                self.ollama.load(m["name"], m["context"], True)
        except Exception as error:   # the result matters more than this
            self.p.log(f"  couldn't: {error}")

    def only_questions(self):
        """For the browser: think of the questions, then end. The answers come later."""
        try:
            self.think_of_questions()
        finally:
            self.put_back()
            if hasattr(self.engine, "hang_up"):
                self.engine.hang_up()
            self.p.unlock()

    def go(self):
        try:
            self.interview()
            if hasattr(self.engine, "setup") and not self.p.done("card") and not self.engine.installed():
                self.p.state["done"].pop("install", None)
                self.step("install", "getting the training program ready", lambda: self.engine.setup(self.p.log))
            self.step("plan", "planning the task", self.plan)
            self.step("real examples", "looking for real examples", self.look_for_real)
            self.step("tuning", "making the tuning set", lambda: self.make("tuning"))
            if self.two:
                self.step("check helper", "checking the helper's work", self.check_helper)
            self.step("clarify", "checking that the rules are clear", self.clarify)
            self.step("exam set", "making the exam", lambda: self.make("exam"))
            self.step("score untrained", "scoring the untrained model", self.score_untrained)
            if not self.skip_training:
                self.step("practice", "making practice examples", lambda: self.make("practice"))
                self.step("train", "training", self.train)
            self.step("choose", "choosing and calibrating", self.choose)
            self.step("exam", "taking the exam", self.exam)
            self.step("card", "writing the scorecard", self.card)
            timing.remember(self.p.state)
            if hasattr(self.engine, "tidy"):
                self.engine.tidy()
        finally:
            self.put_back()
            if hasattr(self.engine, "hang_up"):
                self.engine.hang_up()
            self.p.unlock()
        return read_json(self.p.path("scorecard.json"))


def wanted_words(state):
    """Everything the person typed. Used only to keep their own names and numbers out of the searches."""
    return "\n".join([state["sentence"]] + [a["answer"] for a in state.get("answers", [])])


def projects_dir():
    return home() / "projects"


def start(sentence, mode="quick", name=None, teacher=None, seed=1, always_train=False, size=None, no_search=False, lead=None, **more):
    """The folder for this sentence. The same sentence and mode give the same folder, so repeating a command continues it."""
    folder = projects_dir() / (name or f"{slug(sentence)}-{mode}")
    state = read_json(folder / "run.json")
    if state is None:
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "run.json", {"sentence": sentence, "mode": mode, "seed": seed, "teacher": teacher, "lead": lead, "always_train": always_train, "size": size, "no_search": no_search, **more, "done": {}})
    elif state["sentence"] != sentence or state["mode"] != mode:
        raise SystemExit(f"{folder.name} already exists for another sentence or mode. Choose another --name.")
    return folder

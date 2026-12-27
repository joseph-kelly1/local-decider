import contextlib
import io
import json
import multiprocessing
import os
import random
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from local_decider import ask, cli, examples, find, pick, plan, report, store, teacher, use
from local_decider.run import MODES, Run, start
from tests.fakes import WORDS, FakeEngine, FakeTeacher

SMALL = {"practice": 40, "tuning": 30, "exam": 30}


def run_once(folder, die_after=None, **kw):
    r = Run(folder, teacher=FakeTeacher(die_after=die_after, **kw), engine_module=FakeEngine())
    r.p.state["overrides"] = SMALL
    r.p.save()
    return r.go()


def dies(folder, kind):
    """A run that ends like a power cut on its 7th question to the teacher. In a process of its own, so it stands in for the search again."""
    find.sources, store.Project.log = lambda *a: [], lambda *a: None
    run_once(folder, 6, question=kind)


class RunTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for p in (mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": self.tmp.name}), mock.patch.object(store.Project, "log", lambda *a: None), mock.patch.object(find, "sources", lambda *a: [])):
            p.start()
            self.addCleanup(p.stop)

    def test_finishes_for_every_question_type(self):
        for kind in ("choice", "yes_no", "scale"):
            with self.subTest(kind):
                folder = start("sort things", name=kind)
                card = run_once(folder, question=kind)
                self.assertEqual(card["model"], "trained")
                self.assertIn("Matches the teacher", (folder / "scorecard.md").read_text())
                self.assertEqual(card["exam_size"], 30)

    def test_the_fast_way(self):
        class Plain(FakeTeacher):       # a teacher that is quicker without a strict format, and takes several requests at once
            at_once, asked, bad = 4, 0, 0

            def plain(self, prompt, most, seed=0, temperature=0):
                Plain.asked += 1
                if Plain.asked % 7 == 0:        # sometimes it writes something else
                    Plain.bad += 1
                    return "Sure! Here you go."
                if "one best answer" in prompt:
                    known, texts = re.findall("^- (.+?): ", prompt, re.M), re.findall(r"^\[(\d+)\] (.*)$", prompt, re.M)
                    said = [next((k for k in known if f"about-{k}" in t), "?") for _, t in texts]
                    return "\n".join(f"{n} {a.title()}" for (n, _), a in zip(texts, said))
                rng = random.Random(prompt)
                return "\n".join(f"{n}. {' '.join(rng.choices(WORDS, k=8))} about-{a}" for n, a in re.findall(r"^(\d+)\. (.+?)(?:;.*)? \| about", prompt, re.M))
        for kind, teacher_ in (("choice", FakeTeacher), ("yes_no", Plain), ("scale", Plain), ("two", Plain), ("many", Plain)):
            with self.subTest(kind):
                folder = start("sort things", mode="fast", name=f"fast-{kind}")
                engine = FakeEngine()
                r = Run(folder, teacher=teacher_(question=kind, split=0), engine_module=engine)
                r.p.state["overrides"] = {"practice": 60}
                r.p.save()
                card = r.go()
                rows = {n: [x["text"] for x in store.read_lines(folder / f"{n}.rows.jsonl")] for n in examples.SETS}
                self.assertEqual((len(rows["practice"]), len(rows["tuning"]), len(rows["exam"])), (60, 20, 40))
                self.assertEqual(sorted(rows["tuning"] + rows["exam"]), sorted(rows["practice"]))
                self.assertEqual((card["model"], engine.trained_times, card["rotation"]), ("trained", 1, True))
                self.assertIn("- 60 examples; all written by the teacher. Each was used", (folder / "scorecard.md").read_text())
                self.assertEqual(set(store.read_json(folder / "run.json")["done"]), {"plan", "real examples", "practice", "train", "choose", "exam", "card"})
        self.assertGreater(Plain.bad, 3)

    def test_the_small_model_is_loaded_while_the_examples_are_made(self):
        """It trains on the card where it was loaded. If the loading failed, it is trained the usual way."""
        found = [{"id": "a/b", "licence": "mit", "score": 3}]
        texts = [{"text": " ".join(random.Random(i).choices(WORDS, k=9)) + f" about-{('red', 'green', 'blue')[i % 3]}", "source": "a/b"} for i in range(180)]
        for name, fails in (("early", False), ("failed", True)):
            folder, seen, asked, parts = start("sort", "fast", name=name), [], [], []

            class Engine(FakeEngine):
                def gpus(self):
                    return [(0, 16, 0, 16), (1, 12, 0, 16)]

                def room_to_load(self, size):
                    return 1, 12

                def free_gpu(self, *a, cards=None, **k):
                    asked.append([g[0] for g in (cards or self.gpus)()])
                    return asked[-1][0], 12

                def train(self, data, out, gpu, free, size, rounds, seed, logfile, log, on_step, held):
                    seen.append(gpu)
                    if fails and gpu == 1:
                        raise SystemExit("out of memory")
                    while not data.exists():
                        time.sleep(.01)
                    on_step(1, 10)
                    parts.append(r.p.part)
                    super().train(data, out, gpu, free, size, held=held)
            with mock.patch.object(find, "sources", lambda *a: found), mock.patch.object(find, "pool", lambda *a: [dict(t) for t in texts]):
                r = Run(folder, teacher=FakeTeacher(split=0), engine_module=Engine())
                r.p.state["overrides"], make = {"practice": 60}, r.make
                if fails:
                    r.make = lambda name: (r.loading[1].thread.join(), make(name))[1]
                self.assertEqual(r.go()["model"], "trained")
            self.assertEqual((seen, asked), (([1, 0], [[0, 1]]) if fails else ([1], [[1]])))
            self.assertLess(parts[0], .2)       # the steps before it say nothing about how far the training is

    def test_a_question_that_the_review_renames_keeps_its_words(self):
        class Renames(FakeTeacher):
            at_once = 4

            def ask(self, prompt, schema, *a, **k):
                got = super().ask(prompt, schema, *a, **k)
                if "plan" in schema["properties"]:
                    got["plan"]["questions"][0]["id"] = "colour"
                return got
        r = Run(start("sort", "fast", name="renamed"), teacher=Renames("two"), engine_module=FakeEngine())
        r.p.state["overrides"] = {"practice": 60}
        r.go()
        self.assertEqual({k: list(v) for k, v in r.task["words"].items()}, {q["id"]: examples.names(q) for q in r.task["questions"]})
        self.assertEqual([q["id"] for q in r.task["questions"]], ["colour", "sure"])

    def test_answers_reach_the_teacher_and_are_asked_once(self):
        folder, asked, prompts, stops = start("sort", name="asked"), [], [], []

        def answer(question, number, total):
            if len(asked) == 1 and not stops:
                stops.append(1)
                raise KeyboardInterrupt
            asked.append((question["question"], number, total))
            return f"my answer {number}"

        def go():
            t = FakeTeacher()
            real = t.ask
            t.ask = lambda prompt, *a, **k: (prompts.append(prompt), real(prompt, *a, **k))[1]
            r = Run(folder, teacher=t, engine_module=FakeEngine(), answer=answer)
            r.p.state["overrides"] = SMALL
            r.p.save()
            return r.go()

        with self.assertRaises(KeyboardInterrupt):      # stopped at the second question
            go()
        prompts.clear()
        card = go()
        self.assertEqual(asked, [("Question 0?", 1, 3), ("Question 1?", 2, 3), ("Question 2?", 3, 3)])
        for kind in ("plan the classifier", "Rewrite the description", "test data"):
            self.assertTrue(all("my answer 2" in p for p in prompts if kind in p) and any(kind in p for p in prompts), kind)
        text = (folder / "scorecard.md").read_text()
        self.assertIn("- Question 1? **my answer 2**", text)
        self.assertIn("> sort\n", text)
        self.assertEqual(len(card["task"]["answers"]), 3)

    def test_understands_typed_answers(self):
        q = {"answers": ["billing", "shipping"]}
        for typed, meant in (("", "billing"), ("2", "shipping"), ("1, 2", "billing; shipping"), ("3", None), ("0", None), ("30", "30"), ("  the  sales team ", "the sales team"), ("2 days", "2 days")):
            self.assertEqual(ask.understand(q, typed), meant, typed)

    def test_options_that_come_with_each_input(self):
        folder = start("pick a reply", name="pick")
        card = run_once(folder, question="pick")
        self.assertEqual((card["model"], card["exam_size"], card["short"]), ("trained", 30, None))
        self.assertTrue(.25 <= card["exam"]["pick"]["most_common"] <= .5)      # 2 to 4 options each
        self.assertIn("The options come with each input", (folder / "scorecard.md").read_text())
        self.assertIn("Don't rely on this score", (folder / "scorecard.md").read_text())
        self.assertNotEqual(card["verdict"], "ready")
        rows = store.read_lines(folder / "practice.rows.jsonl")
        self.assertGreater(len({tuple(sorted(r["options"])) for r in rows}), 15)
        for a, b in zip(rows[::2], rows[1::2]):       # the same options, with a different one right each time
            self.assertEqual((a["pair"], sorted(a["options"])), (b["pair"], sorted(b["options"])))
            self.assertNotEqual(a["intended"], b["intended"])
        for r, line in zip(rows, store.read_lines(folder / "practice.jsonl")):
            q = line["questions"]["pick"]
            self.assertEqual((list(q["options"]), q["answer"]), (r["options"], r["answers"]["pick"]))

    def test_killed_run_resumes_to_the_same_result(self):
        self.kill_and_resume("choice")

    def test_killed_run_with_changing_options_resumes_to_the_same_result(self):
        self.kill_and_resume("pick")

    def test_killed_fast_run_resumes_to_the_same_result(self):
        self.kill_and_resume("many", "fast")

    def kill_and_resume(self, kind, mode="quick"):
        whole, broken = (start("sort", mode, name=f"{name}-{kind}") for name in ("whole", "broken"))
        want = run_once(whole, question=kind)
        own, restarts = multiprocessing.get_context("spawn" if sys.platform == "win32" else "fork"), 0
        while not (broken / "scorecard.json").exists():
            child = own.Process(target=dies, args=(broken, kind))
            child.start()
            child.join()
            restarts += 1
            self.assertLess(restarts, 100)
        self.assertGreater(restarts, 5)
        got = store.read_json(broken / "scorecard.json")
        for key in ("exam", "untrained_exam", "verdict", "cutoffs", "temperature", "practice"):
            self.assertEqual(got[key], want[key], key)
        for name in examples.SETS:
            self.assertEqual((broken / f"{name}.rows.jsonl").read_bytes(), (whole / f"{name}.rows.jsonl").read_bytes())

    def with_real(self, name, kind, texts, **kw):
        """A run that finds these texts. The ones about blue are missing, and some fit no answer."""
        found = [{"id": "someone/set", "licence": "cc-by-sa-4.0", "score": 3}]
        with mock.patch.object(find, "sources", lambda *a: found), mock.patch.object(find, "pool", lambda *a: [{**t, "source": "someone/set"} for t in texts]):
            return run_once(start("sort", name=name), question=kind, **kw)

    def test_real_examples_are_used_and_gaps_are_written(self):
        rng = random.Random(1)
        texts = [{"text": " ".join(rng.choices(WORDS, k=9)) + f" about-{n}"} for _ in range(40) for n in ("red", "green", "pink", "grey", "teal", "gold", "none of these")]
        card = self.with_real("real", "many", texts)
        folder, rows = start("sort", name="real"), {}
        for s in examples.SETS:
            rows[s] = store.read_lines(folder / f"{s}.rows.jsonl")
            real = [r for r in rows[s] if "source" in r]
            self.assertGreater(len(real), len(rows[s]) / 3)
            self.assertLess(sum("none of these" in r["text"] for r in real), 4)        # the stand-in teacher errs now and then
            self.assertGreater(sum("about-blue" in r["text"] for r in rows[s] if "source" not in r), 1)
        everything = [r["text"] for s in rows.values() for r in s]
        self.assertEqual(len(everything), len(set(everything)))
        self.assertEqual(card["sources"][0]["id"], "someone/set")
        self.assertIn("someone/set", (folder / "scorecard.md").read_text())
        self.assertIn("same licence", (folder / "scorecard.md").read_text())

    def test_real_examples_that_leave_out_an_answer_are_not_used(self):
        for name, colours in (("one", ["red"]), ("two", ["red", "green"])):
            texts = [{"text": " ".join(random.Random(i).choices(WORDS, k=9)) + f" about-{colours[i % len(colours)]}"} for i in range(150)]
            card = self.with_real(name, "choice", texts, split=0)
            self.assertEqual((card["sources"], sum(card["real"].values())), ([], 0))

    def test_real_questions_with_their_own_options(self):
        texts = [{"text": f"{' '.join(random.Random(i).choices(WORDS, k=9))} {i % 3}", "options": [f"{w} right for {n}" for n, w in enumerate(random.Random(i).sample(WORDS, 3))]} for i in range(120)]
        self.with_real("realpick", "pick", texts)
        folder = start("sort", name="realpick")
        self.assertFalse((folder / "situations.jsonl").exists())        # nothing had to be written
        self.assertEqual([len(store.read_lines(folder / f"{s}.rows.jsonl")) > 24 for s in examples.SETS], [True] * 3)

    def test_a_lead_and_a_helper(self):
        """The lead settles what the helper isn't sure of, and labels everything if the helper errs too often."""
        for name, mixes_up, lead_labels in (("careful", {}, False), ("careless", {"green": "red"}, True)):
            folder = start("sort", name=name)
            helper, lead = FakeTeacher(), FakeTeacher(split=0)
            lead.model, helper.at_once, helper.mixes_up = "strong", 4, mixes_up
            r = Run(folder, teacher=helper, lead=lead, engine_module=FakeEngine())
            r.p.state["overrides"] = SMALL
            card = r.go()
            self.assertEqual((card["lead"], card["lead_labels"]), ("strong", lead_labels))
            wrong = [x for s in examples.SETS for x in store.read_lines(folder / f"{s}.rows.jsonl") if "intended" in x and f"about-{x['answers']['main_one']}" not in x["text"]]
            self.assertLess(len(wrong), 5)
            self.assertGreater(helper.calls, lead.calls if name == "careful" else 0)
            self.assertIn("strong", (folder / "scorecard.md").read_text())
            state = store.read_json(folder / "run.json")        # stopped just before it was written down that the check is done
            before = state["done"].pop("check helper")
            del state["done"]["card"]
            store.write_json(folder / "run.json", state)
            Run(folder, teacher=helper, lead=lead, engine_module=FakeEngine()).go()
            after = store.read_json(folder / "run.json")["done"]["check helper"]
            self.assertEqual((after["agree"], after["of"]), (before["agree"], before["of"]))

    def test_a_teacher_that_lost_the_graphics_card_is_noticed(self):
        slow = FakeTeacher()
        slow.is_local, slow.loaded, said = True, lambda: [{"name": "fake", "size": 9, "size_vram": 0}], []
        for name, more, times in (("slow", {}, 1), ("cards are elsewhere", {"remote": "sam@pc"}, 0), ("both elsewhere", {"remote": "sam@pc", "ollama_there": True}, 1)):
            r = Run(start("sort", name=name, **more), teacher=slow, engine_module=FakeEngine())
            with mock.patch.object(r.p, "log", said.append), mock.patch("local_decider.engine.gpus", lambda: []):
                r.warn_if_slow()
                r.warn_if_slow()
            self.assertEqual(len([m for m in said if "isn't using the graphics card" in m]), times)
            said.clear()
            r.p.unlock()

    def test_a_teacher_that_is_partly_on_the_processor_is_loaded_again(self):
        for free, on_card, again in ((9, 5, 1), (3, 5, 0), (9, 10, 0)):
            slow, engine, gone = FakeTeacher(), FakeEngine(), []
            slow.is_local, slow.loaded, slow.unload = True, lambda: [{"name": slow.model, "size": 10 * 2 ** 30, "size_vram": on_card * 2 ** 30}], gone.append
            engine.gpus = lambda: [(0, free, 0, 16)]
            r = Run(start("sort", name=f"partly{free}{on_card}"), teacher=slow, engine_module=engine)
            r.load_whole()
            self.assertEqual(len(gone), again)
            r.p.unlock()

    def test_a_kept_model_is_loaded_whole_after_training(self):
        for room, times in ((9, 2), (1, 1)):
            server, engine, did = FakeTeacher(), FakeEngine(), []
            server.loaded = lambda: [{"name": "kept", "size": 10 * 2 ** 30, "size_vram": (10 if did.count("load") > 1 else 9) * 2 ** 30}]
            server.load, server.unload = lambda *a: did.append("load"), lambda *a: did.append("unload")
            engine.gpus = lambda: [(0, room, 0, 16)]
            r = Run(start("sort", name=f"kept{room}"), teacher=server, engine_module=engine)
            r.p.state["ollama_before"], r._ollama = [{"name": "kept", "context": 8192}], server
            with mock.patch("time.sleep"):
                r.put_back()
            self.assertEqual(did.count("load"), times)
            r.p.unlock()

    def test_an_answer_the_teacher_made_up_counts_as_none_when_sorting(self):
        class Teacher:
            asked = 0

            def plain(self, prompt, *rest):
                self.asked += 1
                return "1 red\n2 purple\n3 blue\n4 red"
        t = Teacher()
        self.assertEqual(examples.plainly(t, "p", ["red", "blue", "none"], 4, 1, "none"), ["red", "none", "blue", "red"])
        self.assertEqual(t.asked, 1)
        self.assertIsNone(examples.plainly(t, "p", ["red", "blue"], 4, 1))       # for a label that counts, it is asked properly

    def test_deciding_from_the_command_line(self):
        class Decider:
            def __init__(self, *a):
                self.seen = []

            def ask(self, record):
                return {"scores": {k: {o: float(o in record["text"]) * 9 for o in q["options"]} for k, q in record["questions"].items()}}

            def close(self):
                pass
        for kind, extra, answer in (("choice", [], "blue"), ("pick", ["--options", "a blue one", "a red one"], "a blue one")):
            run_once(start("sort", name=kind), question=kind)
            said = io.StringIO()
            with mock.patch.object(cli.engine, "Decider", Decider), mock.patch.object(cli.engine, "gpus", lambda: []), mock.patch.object(cli.engine, "setup", lambda *a: None), contextlib.redirect_stdout(said):
                cli.main(["decide", kind, "I want a blue one", *extra])
            got = next(iter(json.loads(said.getvalue())["answers"].values()))
            self.assertEqual(got["answer"], answer)
            self.assertGreater(got["confidence"], .5)
            folder = store.home() / "projects" / kind
            card = store.read_json(folder / "scorecard.json")
            for cutoff, review in ((got["confidence"] - .001, False), (got["confidence"] + .001, True), (None, True)):
                card["cutoffs"] = dict.fromkeys(card["cutoffs"], cutoff)
                store.write_json(folder / "scorecard.json", card)
                with mock.patch.object(use.engine, "Decider", Decider), mock.patch.object(use.engine, "gpus", lambda: []), mock.patch.object(use.engine, "setup", lambda *a: None):
                    self.assertEqual(next(iter(use.Model(kind).decide("I want a blue one", extra[1:] or None).values()))["needs_review"], review)

    def test_good_untrained_model_is_not_trained(self):
        folder = start("sort", name="good")
        engine = FakeEngine(untrained=1.0)
        r = Run(folder, teacher=FakeTeacher(), engine_module=engine)
        r.p.state["overrides"] = SMALL
        self.assertEqual((r.go()["model"], engine.trained_times), ("untrained", 0))
        with mock.patch("local_decider.run.connect", side_effect=SystemExit("Can't reach Ollama")):       # nothing is left to do, so it needs no teacher
            self.assertEqual(Run(folder, engine_module=engine).go()["model"], "untrained")

    def test_worse_training_is_thrown_away(self):
        r = Run(start("sort", name="worse"), teacher=FakeTeacher(), engine_module=FakeEngine(untrained=.8, trained=.3))
        r.p.state["overrides"] = SMALL
        self.assertEqual(r.go()["model"], "untrained")

    def test_unclear_rules_are_rewritten(self):
        folder = start("sort", name="unclear")
        run_once(folder, split=.6)
        self.assertGreater(len(store.read_json(folder / "run.json")["done"]["clarify"]["unclear"]), 1)

    def test_two_questions(self):
        folder = start("sort and say if sure", name="two")
        card = run_once(folder, question="two")
        self.assertEqual(set(card["exam"]), {"main_one", "sure"})
        self.assertEqual((folder / "scorecard.md").read_text().count("Matches the teacher"), 2)

    def test_many_options_get_a_short_form(self):
        folder = start("sort", name="many")
        card = run_once(folder, question="many")
        self.assertTrue(card["short"]["use"])
        practice = store.read_lines(folder / "practice.jsonl")
        bare = [r["questions"]["main_one"]["options"]["red"] is None for r in practice]
        self.assertEqual(sum(bare), len(bare) // 2)
        self.assertIn("option names only", (folder / "scorecard.md").read_text())
        self.assertIsNone(run_once(start("sort", name="few"))["short"])

    def test_no_text_is_in_two_sets(self):
        folder = start("sort", name="sets")
        run_once(folder)
        texts = [r["text"] for s in examples.SETS for r in store.read_lines(folder / f"{s}.rows.jsonl")]
        self.assertEqual(len(texts), len(set(texts)))

    def test_same_sentence_continues_and_another_is_refused(self):
        self.assertEqual(start("a b"), start("a b"))
        with self.assertRaises(SystemExit):
            start("something else", name=start("a b").name)


class PartsTest(unittest.TestCase):
    def test_damaged_last_line_is_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.jsonl"
            store.append_line(path, {"a": 1})
            with open(path, "a") as f:
                f.write('{"a": 2')
            self.assertEqual(store.read_lines(path), [{"a": 1}])
            store.append_line(path, {"a": 3})
            self.assertEqual(store.read_lines(path), [{"a": 1}, {"a": 3}])

    def task(self, type_, *names):
        return {"questions": [{"id": "q", "type": type_, "instructions": "?", "options": [{"name": n, "meaning": "m"} for n in names]}], "rules": ["If unclear, choose other.", "Prefer billing."]}

    def test_catch_all_is_removed_only_when_the_sentence_names_everything(self):
        t = plan.tidy(self.task("choice", "billing", "returns", "other"), "Sort into billing or return")
        self.assertEqual(examples.names(t["questions"][0]), ["billing", "returns"])
        self.assertEqual(t["rules"], ["Prefer billing."])
        t = plan.tidy(self.task("choice", "billing", "returns"), "Sort into billing or return")
        self.assertEqual(t["rules"], ["Prefer billing."])
        t = plan.tidy(self.task("choice", "bug", "feature", "other"), "Triage my issues")
        self.assertEqual(len(t["questions"][0]["options"]), 3)
        t = plan.tidy(self.task("choice", "billing", "returns", "other"), "Sort into billing, returns or other")
        self.assertEqual(len(t["questions"][0]["options"]), 3)

    def test_words_of_a_question_are_not_the_persons_own(self):
        names = lambda t: [o["name"] for o in t["questions"][0]["options"]]
        asked = "Sort into billing or returns" + "\n\nThey then answered:\n- What about sending money to others? Answer: "
        self.assertEqual(names(plan.tidy(self.task("choice", "billing", "returns", "other"), asked + "billing")), ["billing", "returns"])
        self.assertEqual(names(plan.tidy(self.task("choice", "billing", "returns", "other"), asked + "that is other")), ["billing", "returns", "other"])

    def test_articles_are_not_part_of_a_name(self):
        t = self.task("choice", "a person", "an animal", "the Beatles")
        t["rules"] = ["Pets are 'an animal'.", "A person's pet is \"an animal\"."]
        t = plan.check_task(t)
        self.assertEqual([o["name"] for o in t["questions"][0]["options"]], ["person", "animal", "the Beatles"])
        self.assertEqual(t["rules"], ["Pets are 'animal'.", "A person's pet is \"animal\"."])

    def test_impossible_rules_are_dropped(self):
        t = self.task("choice", "music", "news")
        t["rules"] = ["If a command fits multiple categories, assign all that apply.", "If it fits no category, assign it to other.", "If no category fits, use 'other'.",
                      "Assign both labels when unsure.", "If it is about another song, choose music.", "If it mentions other people, choose news."]
        self.assertEqual(plan.tidy(t, "music or news")["rules"], ["If it is about another song, choose music.", "If it mentions other people, choose news."])

    def test_dropped_decisions_come_back_only_if_asked_for(self):
        class Teacher:
            def ask(self, prompt, schema, seed=0, temperature=0):
                return {"asked_for": "angry" in prompt.split("Does the sentence itself")[1]}
        question = lambda id_: {"id": id_, "type": "yes_no", "instructions": f"Is it {id_}?", "options": [{"name": n, "meaning": "m"} for n in ("yes", "no")]}
        first = {"questions": [question("topic"), question("angry"), question("urgent")]}
        task = plan.put_back_lost(Teacher(), "s", first, {"questions": [question("topic")]}, 0, print)
        self.assertEqual([q["id"] for q in task["questions"]], ["topic", "angry"])
        first = {"questions": [question("angry topic"), question("angry")]}
        task = plan.put_back_lost(Teacher(), "s", first, {"questions": [question("merged")]}, 0, print)
        self.assertEqual([q["id"] for q in task["questions"]], ["angry_topic", "angry"])

    def test_review_cannot_lose_an_option_the_sentence_spells_out(self):
        names = lambda t: [o["name"] for o in t["questions"][0]["options"]]
        first = self.task("choice", "person", "place", "number")
        said = "Is a question asking for a person, a place or a number?"
        lost = self.task("choice", "person", "place")
        lost["questions"][0]["options"][0]["meaning"] = "reworded"
        t = plan.tidy(lost, said, first)
        self.assertEqual(names(t), ["person", "place", "number"])
        self.assertEqual(t["questions"][0]["options"][0]["meaning"], "reworded")
        self.assertEqual(names(plan.tidy(self.task("choice", "human", "place", "number"), said, first)), ["person", "place", "number"])
        self.assertEqual(names(plan.tidy(self.task("choice", "human", "place"), "Sort my questions", first)), ["human", "place"])     # not spelled out: the review decides

    def test_review_cannot_turn_a_scale_into_options(self):
        t = plan.tidy(self.task("choice", "low", "mid", "high"), "Rate it", self.task("scale", "a", "b", "c"))
        self.assertEqual(t["questions"][0]["type"], "scale")

    def test_votes(self):
        scale, choice = self.task("scale", "a", "b", "c")["questions"][0], self.task("choice", "a", "b", "c")["questions"][0]
        self.assertEqual(examples.settle(scale, ["a", "c", "b"])[0], "b")
        self.assertEqual(examples.settle(choice, ["a", "c", "c"]), ("c", {"a": 1 / 3, "c": 2 / 3}, False))

    def test_split_votes_become_shares_to_learn_from(self):
        t = self.task("yes_no", "yes", "no")
        self.assertEqual(examples.record(t, "x", {"q": "no"}, {"q": {"yes": 1 / 3, "no": 2 / 3}})["questions"]["q"]["target"], {"yes": 1 / 3, "no": 2 / 3})
        self.assertNotIn("target", examples.record(t, "x", {"q": "no"}, {"q": {"no": 1.0}})["questions"]["q"])

    def test_cutoff(self):
        lines = [{"sure": 1 - i / 200, "right": i < 100} for i in range(200)]
        self.assertAlmostEqual(report.fit_cutoff(lines), .5, delta=.03)
        self.assertIsNone(report.fit_cutoff([{"sure": .9, "right": True}] * 10))      # too few to be sure
        self.assertIsNone(report.fit_cutoff([{"sure": .9, "right": False}] * 40))
        self.assertIsNone(report.fit_cutoff([{"sure": .9, "right": i > 0} for i in range(60)]))       # 98% right, but that could be luck
        self.assertEqual(report.fit_cutoff([{"sure": .9, "right": i > 0} for i in range(200)]), .9)

    def test_a_good_tuning_set_never_makes_the_model_surer(self):
        rows = [{"text": "x", "answers": {"q": "yes"}, "clear": {"q": True}}] * 9
        fit = lambda *scores: report.fit_temperature(self.task("yes_no", "yes", "no"), rows, [{"q": {"yes": s, "no": 0.0}} for s in scores])
        self.assertEqual(fit(*[1.0] * 9), 1)
        self.assertGreater(fit(*[1.0] * 5, *[-9.0] * 4), 1)

    def test_unusable_pairs_are_dropped(self):
        good = {"input_1": "a cat", "right_for_1": "x", "input_2": "a dog", "right_for_2": "y", "wrong_for_both": ["z"]}
        self.assertEqual(pick.pair(good, 3)["options"], ["x", "y", "z"])
        self.assertEqual(pick.pair(good, 2)["options"], ["x", "y"])
        for bad in ({"right_for_2": "X "}, {"input_2": "A cat"}, {"wrong_for_both": [""]}, {"wrong_for_both": ["on and " * 40]}, {"right_for_1": 'x wrong_for_both: ["z"]'}):
            self.assertIsNone(pick.pair({**good, **bad}, 3))
        self.assertIsNone(pick.pair({**good, "input_1": "a cat " * 20}, 3, most=100))

    def test_a_bad_batch_is_skipped_but_a_missing_teacher_is_not(self):
        def ask(error):
            def fail(*a):
                raise error
            return teacher.ask_checked(mock.Mock(ask=fail), "p", {}, lambda a: a, 0, 0, lambda m: None, tries=2, otherwise=[None])
        self.assertEqual(ask(teacher.TeacherError("cut off")), [None])
        with self.assertRaises(SystemExit):
            ask(teacher.Unreachable("gone"))

    def test_a_teacher_that_repeats_itself_does_not_end_the_run(self):
        class Teacher:
            def ask(self, prompt, schema, seed=0, temperature=0):
                if self.broken:
                    raise teacher.TeacherError("repeat limit reached")
                return {k: "fine text" if k[0] == "1" else "x" * v["maxLength"] for k, v in schema["properties"].items()}
        task = {"sentence": "s", "input_is": "i", "written_by": "w", **self.task("choice", "a", "b")}
        specs = [{"answers": {"q": n}, "situation": "s", "form": "f", "words": 5, "detail": None, "messy": None} for n in ("a", "b")]
        t = Teacher()
        t.broken = False
        self.assertEqual(examples.write_batch(t, task, specs, 1, lambda m: None), ["fine text", ""])      # a cut-off text is dropped
        t.broken = True
        self.assertEqual(examples.write_batch(t, task, specs, 1, lambda m: None), ["", ""])

    def test_votes_on_changing_options_go_back_to_the_right_text(self):
        class Teacher:      # always picks the candidate that repeats the input
            def ask(self, prompt, schema, seed=0, temperature=0):
                blocks = [b.splitlines() for b in prompt.split("\n\n") if b.startswith("[")]
                return {b[0][1:].split("]")[0]: next(o.strip()[0] for o in b[1:] if o.endswith(b[0].split("] ")[1])) for b in blocks}
        task = {"sentence": "s", "input_is": "i", "option_is": "o", "rules": [], "questions": [{"id": "pick", "type": "pick", "instructions": "?", "options": []}]}
        texts = [f"t{i}" for i in range(8)]
        self.assertEqual(pick.label(Teacher(), task, texts, [["no", t, "never"] for t in texts], 3, print), texts)

    def test_options_on_standard_input(self):
        self.assertEqual(cli.with_options('{"text": {"health": 3}, "options": ["eat", "run"]}'), ('{"health": 3}', ["eat", "run"]))
        for bad in ("hello", '{"text": "x"}', '{"text": "x", "options": ["a", "a"]}'):
            with self.assertRaises(SystemExit):
                cli.with_options(bad)

    def test_verdict(self):
        m = {"accuracy": .87, "margin": .04, "alone_share": 0, "alone_accuracy": None, "most_common": .37}
        self.assertEqual(report.verdict(m), "use with review")
        self.assertEqual(report.verdict({**m, "most_common": .85}), "not reliable")
        self.assertEqual(report.verdict({**m, "accuracy": .93, "alone_share": .8, "alone_accuracy": .98}), "ready")

    def test_sets_get_different_situations(self):
        rows = [{"option": "a", "part": 0, "plain": [f"p{i}" for i in range(12)], "tricky": [f"t{i}" for i in range(8)]}]
        parts = [set(examples.share_situations(rows, s, "a")) for s in examples.SETS]
        self.assertEqual(len(set().union(*parts)), sum(map(len, parts)))
        self.assertEqual(sum(map(len, parts)), 20)
        for part in parts:
            self.assertEqual({kind for kind, _ in part}, {"plain", "tricky"})

    def test_balance(self):
        q = self.task("yes_no", "yes", "no")["questions"][0]
        rows = [{"n": i, "answers": {"q": "yes" if i % 5 == 0 else "no"}} for i in range(100)]
        self.assertEqual(examples.shortfall(rows, q, 100), {"yes": 30})
        kept = examples.balance(rows, q, 40)
        self.assertEqual((len(kept), sum(r["answers"]["q"] == "yes" for r in kept)), (40, 20))
        self.assertEqual(len(examples.balance(rows, q, 60)), 60)

    def test_modes(self):
        self.assertLess(MODES["quick"]["practice"], MODES["full"]["practice"])


if __name__ == "__main__":
    unittest.main()

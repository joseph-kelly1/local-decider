import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from local_decider import examples, find, library
from tests.fakes import FakeTeacher

TASK = {"sentence": "sort chess questions", "input_is": "a question", "written_by": "a player", "rules": [], "questions": [{"id": "topic", "type": "choice", "instructions": "Which?", "options": [
    {"name": "openings", "meaning": "How a game begins."}, {"name": "endgames", "meaning": "Few pieces left."}]}]}


class LibraryTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        settings = mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": self.home.name})
        settings.start()
        self.addCleanup(settings.stop)

    def fill(self, *questions):
        library.place().parent.mkdir()
        db = sqlite3.connect(library.place())
        try:
            db.execute("create virtual table questions using fts5(q, tokenize='porter')")
        except sqlite3.OperationalError:
            self.skipTest("this Python has no full-text search")
        db.executemany("insert into questions values (?)", ((q,) for q in questions))
        db.commit()
        db.close()

    def test_searching(self):
        self.fill("is the sicilian opening good?", "Is the Sicilian opening good?", "how do sicilian openings work?", "is a rook endgame drawn?", "how to bake bread?")
        got = library.search([["sicilian opening", 'a "strange* search('], ["rook endgames"]], 5)
        self.assertEqual(len(got), 3)
        self.assertIn("is a rook endgame drawn?", got[:2])      # the best of every search comes first
        self.assertEqual(library.search([["rook endgames"]], 0), [])
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.home.name)
        with mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": "."}):
            self.assertEqual(library.search([["rook endgames"]], 5), ["is a rook endgame drawn?"])

    def test_a_run_can_do_without_it(self):
        self.assertEqual(library.search([["rook"]], 5), [])
        said = []
        with mock.patch("local_decider.engine.find_uv", lambda: None):
            self.assertFalse(library.get(said.append))
        with mock.patch("local_decider.engine.find_uv", lambda: "uv"), mock.patch("subprocess.run", side_effect=OSError("no internet")):
            self.assertFalse(library.get(said.append))
            teacher = FakeTeacher()
            teacher.asks = True
            self.assertEqual(find.from_library(teacher, TASK, {}, 1, said.append), [])
        self.assertIn("couldn't get it", said[-1])

    def test_only_for_inputs_that_are_questions(self):
        self.fill(*(f"question {i} about chess?" for i in range(18)), *(f"gambit {i}?" for i in range(6)))
        teacher = FakeTeacher()
        words = {"openings": ["gambit"], "endgames": []}
        with mock.patch.object(find, "subject_searches", lambda *a: [["chess"], ["question 15", "question 16", "question 17"]]), mock.patch.object(library, "search", side_effect=library.search) as search:
            self.assertEqual(find.from_library(teacher, TASK, words, 1, print), [])
            search.assert_not_called()
            teacher.asks = True
            got = find.from_library(teacher, TASK, words, 1, lambda m: None)
        self.assertEqual((got[0]["id"], len(got[0]["texts"])), (library.ID, 24))
        self.assertEqual(len(find.pool(got, 10, 1)), 10)

    def test_words_of_the_subject(self):
        path = Path(self.home.name, "words.jsonl")
        class Teacher(FakeTeacher):
            def plain(self, prompt, *more):
                self.calls += 1
                return "\n".join(f"{i}. **move {i}** (rare)" for i in range(1, 21))
        teacher = Teacher()
        got = examples.vocabulary(teacher, TASK, TASK["questions"][0], path, 1, print)
        self.assertEqual(got["endgames"][:2], ["move 1", "move 2"])
        self.assertEqual(examples.vocabulary(teacher, TASK, TASK["questions"][0], path, 1, print), got)      # kept for a run that goes on
        self.assertEqual(teacher.calls, 2)
        shown = examples.record({**TASK, "words": {"topic": got}}, "hello")["questions"]["topic"]["options"]
        self.assertEqual(shown["openings"], "How a game begins. Typical words: " + ", ".join(f"move {i}" for i in range(1, examples.SHOWN + 1)) + ".")
        self.assertEqual(examples.record(TASK, "hello")["questions"]["topic"]["options"]["openings"], "How a game begins.")

    def test_inputs_where_two_answers_meet(self):
        task = {**TASK, "variety": {"short_words": 5, "usual_words": 20, "long_words": 300, "forms": ["a post"]}, "words": {"topic": {"openings": ["sicilian", "gambit"], "endgames": ["rook ending", "zugzwang"]}}}
        self.assertEqual(examples.between(TASK, examples.PILE, 1, 1), [])       # without words it can't be done
        some = examples.between(task, examples.PILE, 1, 1, ["endgames"])
        self.assertEqual(some, examples.between(task, examples.PILE, 1, 1, ["endgames"]))       # a run that goes on writes the same
        self.assertTrue(all(s["words"] <= examples.PILE_WORDS and len({t in ("rook ending", "zugzwang") for t in s["things"]}) == 2 for s in some))
        class Teacher(FakeTeacher):
            def plain(self, prompt, *more):
                return "1. is a gambit good\n2. x\n4. " + "word " * 500
        got = examples.write_between(Teacher(), task, some, 1, print)
        self.assertEqual((got[0], [bool(t) for t in got]), ("is a gambit good", [True] + [False] * 9))
        self.assertEqual(len(examples.write_between(FakeTeacher(), task, some, 1, print)), len(some))


if __name__ == "__main__":
    unittest.main()

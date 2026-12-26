"""The command line: what it keeps for later, what it refuses, and one answer for each line."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from local_decider import cli, store


class Terminal(io.StringIO):
    def isatty(self):
        return True


class CliTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        runs = self.runs = []

        class Run:
            def __init__(self, folder, address=None, restore=True, answer=None):
                self.p = store.Project(folder)
                self.asked_with = address, restore, answer

            def go(self):
                runs.append(self.asked_with)
                self.p.path("scorecard.md").write_text("card")
        tty = mock.Mock(isatty=lambda: True)
        for p in (mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": folder.name}), mock.patch.object(cli, "Run", Run), mock.patch.object(cli.sys, "stdin", tty)):
            p.start()
            self.addCleanup(p.stop)

    def say(self, *words):
        with contextlib.redirect_stdout(Terminal()) as said:
            cli.main(list(words))
        return said.getvalue()

    def test_resume_remembers_how_the_run_was_started(self):
        self.say("make", "sort", "--name", "a", "--ollama", "http://box:1", "--no-questions", "--no-restore")
        self.say("resume", "a")
        self.assertEqual(self.runs, [("http://box:1", False, None)] * 2)
        self.say("resume", "a", "--ollama", "http://new:2")
        self.say("resume", "a")
        self.assertEqual([r[0] for r in self.runs[2:]], ["http://new:2"] * 2)
        self.say("make", "sort", "--name", "b")
        self.say("resume", "b")
        self.assertEqual(self.runs[4:], [(None, True, cli.in_terminal)] * 2)

    def test_other_settings_are_not_dropped_without_a_word(self):
        self.say("make", "sort", "--name", "a", "--teacher", "claude")
        project = store.Project(cli.find("a"))
        project.state["teacher"] = "claude:opus"        # what the run makes of it
        project.save()
        for same in ([], ["--teacher", "claude"], ["--teacher", "claude:opus"], ["--examples", "450"], ["--seed", "1"]):
            self.say("make", "sort", "--name", "a", *same)
        for other, words in ((["--examples", "300"], "with --examples 450"), (["--teacher", "claude:sonnet"], "with --teacher claude:opus"), (["--seed", "2"], "with --seed 1"),
                             (["--no-search"], "without --no-search"), (["--size", "base"], "with the usual size"), (["--lead", "chatgpt"], "with the usual lead")):
            with self.assertRaises(SystemExit) as stop:
                self.say("make", "sort", "--name", "a", *other)
            self.assertIn(words, str(stop.exception))
            self.assertIn("resume a", str(stop.exception))
        self.assertEqual(len(self.runs), 6)
        self.say("make", "sort", "--name", "b", "--examples", "300", "--no-search", "--seed", "0")
        self.say("make", "sort", "--name", "b", "--examples", "300", "--no-search", "--seed", "0")

    def test_an_empty_line_does_not_end_the_answers(self):
        class Model(contextlib.nullcontext):
            def __init__(self, *_):
                super().__init__(mock.Mock(changing=False, decide=lambda text, options: text.upper()))
        with mock.patch.object(cli.use, "Model", Model), mock.patch.object(cli.sys, "stdin", io.StringIO("one\n\n  \nfour\n")):
            lines = [json.loads(line) for line in self.say("decide", "m").splitlines()]
        self.assertEqual([x.get("answers") for x in lines], ["ONE", None, None, "FOUR"])
        self.assertIn("empty", lines[1]["problem"])


if __name__ == "__main__":
    unittest.main()

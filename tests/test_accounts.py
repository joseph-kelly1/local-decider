import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from local_decider import accounts, cli, teacher
from local_decider.plan import TEXT, listing, obj
from tests.fakes import fake_program, only_these


class AccountsTest(unittest.TestCase):
    """With stand-ins for the providers' programs (fake_program.py). Real accounts are never used in tests."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name in ("claude", "codex", "agy"):
            fake_program(self.dir, name)
        for p in (mock.patch.dict(os.environ, {**only_these(self.dir), "ANTHROPIC_API_KEY": "someone-elses"}),
                  mock.patch.dict(accounts.PROVIDERS, {"claude": accounts.Claude(), "chatgpt": accounts.ChatGPT(), "google": accounts.Google()})):
            p.start()
            self.addCleanup(p.stop)

    def until(self, attempt, *phases):
        for _ in range(200):
            if attempt.state["phase"] in phases:
                return attempt.state
            time.sleep(.05)
        self.fail(attempt.state)

    def sign_in(self, key, here=True):
        attempt = accounts.SignIn(accounts.PROVIDERS[key], here)
        self.addCleanup(attempt.stop)
        return attempt

    @unittest.skipIf(sys.platform == "win32", "there the program opens the page by itself")
    def test_claude_on_this_computer_needs_no_code(self):
        (self.dir / "approve").touch()
        attempt = self.sign_in("claude")
        state = self.until(attempt, "done")
        self.assertIn("localhost", state["url"])
        self.assertFalse(state["wants_code"])

    def test_a_code_is_brought_back_from_another_computer(self):
        for key, page in (("claude", "https://claude.ai/"), ("google", "https://accounts.google.com/")):
            attempt = self.sign_in(key, here=False)
            state = self.until(attempt, "waiting")
            self.assertTrue(state["wants_code"] and state["url"].startswith(page), state)
            self.assertRaises(ValueError, attempt.answer, "two words")
            attempt.answer(" good\n")
            self.until(attempt, "done")
            self.assertNotIn("good", str(attempt.state))

    def test_wrong_code_and_stopping(self):
        attempt = self.sign_in("google")
        self.until(attempt, "waiting")
        attempt.answer("bad")
        self.assertIn("didn't accept", self.until(attempt, "failed")["message"])
        attempt = self.sign_in("google")
        self.until(attempt, "waiting")
        attempt.stop()
        attempt.thread.join(5)
        self.assertEqual(attempt.state["phase"], "stopped")
        self.assertIsNotNone(attempt.process.poll())

    def test_chatgpt_both_ways(self):
        self.assertEqual(self.until(self.sign_in("chatgpt"), "done")["url"], "https://auth.openai.com/x")
        self.assertEqual(self.until(self.sign_in("chatgpt", here=False), "done")["code"], "AB-12")

    def test_asking_every_provider(self):
        schema = obj(answer={"type": "string", "enum": ["red", "blue"]}, texts=listing({**TEXT, "maxLength": 9}, 2, 2))
        for key, program, lead, helper in (("claude", "claude", "opus", "sonnet"), ("chatgpt", "codex", "big", "big-mini"), ("google", "agy", "gemini-9-pro", "gemini-9-flash")):
            self.assertRaises(SystemExit, accounts.Account, key)
            (self.dir / f"{program}.in").touch()
            accounts.PROVIDERS[key].status(fresh=True)
            self.assertEqual((accounts.PROVIDERS[key].suggested("lead"), accounts.PROVIDERS[key].suggested("helper")), (lead, helper))
            account = accounts.Account(key)
            self.assertEqual(account.model, f"{key}:{lead}")
            self.assertEqual(account.ask("which?", schema)["answer"], "red")
            (self.dir / f"{program}.limit").touch()
            self.assertRaises(accounts.LimitReached, account.ask, "which?", schema)
            accounts.PROVIDERS[key].sign_out()
            self.assertFalse(accounts.PROVIDERS[key].status(fresh=True)["signed_in"])
        calls = [json.loads(line) for line in (self.dir / "calls.jsonl").read_text().splitlines()]
        self.assertFalse([c for c in calls if c["keys"]])        # another account's key is never handed over

    def test_field_names_that_claude_refuses(self):
        (self.dir / "claude.in").touch()
        long = "x" * 80
        schema = obj(**{"1. bank account": TEXT, "1._bank_account": TEXT, "sorts": listing(obj(**{"for the first": TEXT, long + "a": TEXT, long + "b": TEXT}), 2, 2)})
        got = accounts.Account("claude").ask("write", schema)
        self.assertEqual(list(got), ["1. bank account", "1._bank_account", "sorts"])
        self.assertEqual([list(x) for x in got["sorts"]], [["for the first", long + "a", long + "b"]] * 2)

    def test_connecting_from_the_command_line(self):
        said = io.StringIO()
        with mock.patch("builtins.input", side_effect=["good"]), contextlib.redirect_stdout(said):
            cli.main(["connect", "google", "--elsewhere"])
            cli.main(["connect"])
        self.assertIn("https://accounts.google.com/", said.getvalue())
        self.assertIn("--teacher google:gemini-9-flash --lead google:gemini-9-pro", said.getvalue())
        self.assertRegex(said.getvalue(), r"claude +Claude +not connected")
        self.assertRegex(said.getvalue(), r"google +Google +connected")

    def test_a_used_up_plan_is_waited_for(self):
        class Teacher:
            calls = 0

            def ask(self, *a):
                self.calls += 1
                if self.calls < 4:
                    raise teacher.LimitReached("used up")
                return {"x": 1}
        with mock.patch.object(teacher, "LIMIT_WAIT", 0):
            self.assertEqual(teacher.ask_checked(Teacher(), "p", {}, lambda a: a["x"], 1, 0, lambda m: None, tries=1), 1)

    def test_several_requests_at_once_stay_in_order(self):
        class Teacher:
            at_once = 4
        started = []
        work = lambda n: (started.append(n), time.sleep(.02 * (n % 3)))[0] or n * n
        got = []
        for n, r in teacher.ahead(Teacher(), work, range(50)):
            got.append((n, r))
            if n == 9:
                break
        self.assertEqual(got, [(n, n * n) for n in range(10)])
        self.assertLess(len(started), 16)
        self.assertRaises(SystemExit, list, teacher.ahead(Teacher(), lambda n: sys.exit("no"), range(9)))

    def test_ollama_gets_as_many_requests_as_it_does_at_once(self):
        def server(slots, busiest):
            free, lock, busy = threading.Semaphore(slots), threading.Lock(), [0]

            def call(url, path, body=None, timeout=900):
                if path == "/api/tags":
                    return {"models": [{"name": "m"}]}
                with lock:
                    busy[0] += 1
                    busiest.append(busy[0])
                start = time.perf_counter()
                with free:
                    began = time.perf_counter()
                    time.sleep(.06)
                    end = time.perf_counter()
                with lock:
                    busy[0] -= 1
                return {"response": '{"a": 1}', "eval_count": 1, "total_duration": (end - start) * 1e9, "load_duration": 0, "prompt_eval_duration": 0, "eval_duration": (end - began) * 1e9}
            return call
        for slots, settled, first in ((1, 1, 2), (2, 2, 4), (4, 4, 8)):
            busiest = []
            with mock.patch.object(teacher, "_call", server(slots, busiest)), mock.patch.object(teacher, "find_ollama", lambda address: "http://x"), tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": home}):
                t = teacher.Ollama("m")
                got = [r for _, r in teacher.ahead(t, lambda n: (t.ask("p", {}), n)[1], range(60))]
                self.assertEqual(teacher.Ollama("m").at_once, max(2, settled))        # the next run knows it already
            self.assertEqual((got, t.at_once, max(busiest), t.tokens, t.open), (list(range(60)), settled, first, 60, 0))
            self.assertLessEqual(max(busiest[-3:]), settled)

    def test_work_that_nobody_waits_for_sends_nothing_more(self):
        sent, stopped = [], []

        def call(url, path, body=None, timeout=900):
            if path == "/api/tags":
                return {"models": [{"name": "m"}]}
            if path == "/api/generate":
                sent.append(time.perf_counter())
                time.sleep(.05)
            return {"response": "{}"}
        with mock.patch.object(teacher, "_call", call), mock.patch.object(teacher, "find_ollama", lambda address: "http://x"), tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": home}):
            t = teacher.Ollama("m")
            t.at_once = 4
            for n, _ in teacher.ahead(t, lambda n: [t.ask("p", {}) for _ in range(6)], range(20), in_order=False):
                stopped.append(time.perf_counter())
                break
            time.sleep(.4)
            self.assertFalse([s for s in sent if s > stopped[0] + .02])
            self.assertEqual(t.open, 0)
            t.ask("p", {})       # everybody else can still ask

    def test_few_requests_are_wasted_at_the_end(self):
        class Teacher:
            at_once = 4
        started, left = [], [6]
        for _ in teacher.ahead(Teacher(), started.append, range(50), lambda: left[0]):
            left[0] -= 1
            if not left[0]:
                break
        self.assertEqual(len(started), 6)

    def test_only_the_providers_own_pages_are_shown(self):
        text = "https://evil.example/claude.ai https://claude.ai.evil.example/x https://notclaude.ai/x \x1b[1mhttps://claude.ai/yes\x1b[0m."
        self.assertEqual(list(accounts._links(text, accounts.Claude.hosts)), ["https://claude.ai/yes"])

    def test_kinds_of_trouble(self):
        for said, kind in (("You've hit your limit · resets 3pm", accounts.LimitReached), ("Error 429 Too Many Requests", accounts.LimitReached), ("Not logged in · Please run /login", accounts.SignedOut), ("the word limit of 20", accounts.TeacherError)):
            self.assertIs(type(accounts.PROVIDERS["claude"].failed(said)), kind, said)

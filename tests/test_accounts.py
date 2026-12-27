import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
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

    def test_stopping_before_the_program_has_started(self):
        start = accounts._start
        for key in accounts.PROVIDERS:
            stopped = threading.Event()
            with mock.patch.object(accounts, "_start", lambda *a, **k: stopped.wait(10) and start(*a, **k)):
                attempt = self.sign_in(key)
                attempt.stop()
                stopped.set()
                attempt.thread.join(10)
            self.assertFalse(attempt.thread.is_alive(), key)
            self.assertIsNotNone(attempt.process.poll())
            self.assertEqual(attempt.state["phase"], "stopped")
        self.assertEqual(list(self.dir.glob("*.in")), [])

    def test_a_sign_in_that_ends_during_the_question_says_why(self):
        attempt, said, asked = self.sign_in("google"), io.StringIO(), []
        self.until(attempt, "waiting")

        def typed(question):
            asked.append(question)
            self.assertEqual(len(asked), 1)
            accounts._stop(attempt.process)
            self.until(attempt, "failed")
            return "good"
        with mock.patch("builtins.input", typed), contextlib.redirect_stdout(said), self.assertRaisesRegex(SystemExit, "didn't accept the code"):
            cli.follow(attempt)
        self.assertNotIn("look like the code", said.getvalue())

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

    def test_models_are_asked_for_again_after_a_failure(self):
        google = accounts.PROVIDERS["google"]
        (self.dir / "offline").touch()
        self.assertRaisesRegex(teacher.TeacherError, "network is unreachable", google.models)
        (self.dir / "offline").unlink()
        self.assertEqual(google.suggested("lead"), "gemini-9-pro")
        with mock.patch.object(google, "find_models", side_effect=AssertionError("asked twice")):
            self.assertEqual(len(google.models()), 2)
        with mock.patch.object(accounts, "_run", side_effect=[(0, "", ""), (0, "gemini-9-pro", "")]):       # it ended well and named none
            new = accounts.Google()
            self.assertEqual([len(new.models()), len(new.models())], [0, 1])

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

    def test_which_ollama_is_on_this_computer(self):
        with mock.patch.object(teacher, "_container_addresses", lambda: ["http://172.17.0.12:11434"]), mock.patch.object(teacher, "_call"):
            for given, url, local in (("[::1]:11434", "http://[::1]:11434", True), ("[::]:9", "http://127.0.0.1:9", True), ("http://[2001:db8::5]", "http://[2001:db8::5]:11434", False), ("0.0.0.0", "http://127.0.0.1:11434", True),
                                      ("localhost", "http://localhost:11434", True), ("https://box", "https://box:443", False), ("172.17.0.12", "http://172.17.0.12:11434", True), ("172.17.0.1", "http://172.17.0.1:11434", False)):
                server = teacher.Server(given)
                self.assertEqual((server.url, server.is_local), (url, local))

    def test_a_model_the_user_pinned_in_ollama_stays_pinned(self):
        """Ollama goes by the last request, so an ordinary one would end that."""
        for until, stays in (("2319-04-07T18:34:24Z", -1), ("2026-01-01T10:00:00Z", "10m"), (None, "10m")):
            asked, there = [], [{"name": "m", "context_length": 32768, "expires_at": until}] if until else []

            def ollama(url, path, body=None, timeout=None):
                if path == "/api/generate":
                    asked.append(body)
                return {"/api/tags": {"models": [{"name": "m"}]}, "/api/ps": {"models": there}}.get(path, {"response": "hi"})
            with mock.patch.object(teacher, "_call", ollama), mock.patch.object(teacher, "find_ollama", lambda address=None: "http://box"):
                teacher.Ollama("m").plain("q", 1, 0)
            self.assertEqual([(r["keep_alive"], r["options"]["num_ctx"]) for r in asked], [(stays, 32768 if there else teacher.CONTEXT)])

    def test_a_model_given_without_its_tag_is_found_among_the_loaded_ones(self):
        there = [{"name": "mine:latest", "context_length": 32768}, {"name": "mine:7b"}, {"name": "other:latest"}]
        with mock.patch.object(teacher, "_call", lambda url, path, *a, **k: {"models": there} if path in ("/api/tags", "/api/ps") else {}), mock.patch.object(teacher, "find_ollama", lambda address=None: "http://box"):
            for given in ("mine", "mine:latest"):       # projects keep the name as it was typed, so it has to stay like that
                o = teacher.Ollama(given)
                self.assertEqual((o.model, o.context, [m["name"] for m in o.loaded()]), (given, 32768, [given, "mine:7b", "other:latest"]))

    def test_ollama_gets_as_many_requests_as_it_does_at_once(self):
        class Server:
            """An Ollama with a clock of its own, so a busy computer changes nothing. The clock only moves on once the app has dealt with
            every reply and has sent all it may. Then the lowest number under way is done, in whatever order they came in."""

            def __init__(self, slots, requests):
                self.slots, self.requests, self.left, self.now = [0] * slots, requests, requests, 0
                self.under_way, self.busiest, self.changed = [], [], threading.Condition()

            def all_sent(self):
                with self.app.lock:
                    return self.app.tokens == self.requests - self.left and len(self.under_way) >= min(self.app.at_once, self.left)

            def __call__(self, url, path, body=None, timeout=900):
                if path != "/api/generate":
                    return {"models": [{"name": "m"}]} if path == "/api/tags" else {}
                with self.changed:
                    start, me = self.now, int(body["prompt"])
                    self.under_way.append(me)
                    self.busiest.append(len(self.under_way))
                    looks = 0       # not seconds: a slow disk can hold the app up for long while it saves its number
                    while min(self.under_way) != me or not self.all_sent():
                        looks += 1
                        if looks > 20_000:
                            raise AssertionError("the app stopped sending requests")
                        self.changed.wait(.001)
                    began = max(start, min(self.slots))
                    self.now = end = self.slots[self.slots.index(min(self.slots))] = began + 60
                    self.left -= 1
                    self.under_way.remove(me)
                    self.changed.notify_all()
                return {"response": '{"a": 1}', "eval_count": 1, "total_duration": end - start, "load_duration": 0, "prompt_eval_duration": 0, "eval_duration": end - began}
        # Python's own pool now and then starts a thread too few, and the clock would wait for that request. So each gets a thread of its own
        threads = mock.patch.object(teacher, "ThreadPoolExecutor", lambda most: mock.Mock(submit=lambda *job: ThreadPoolExecutor(1).submit(*job)))
        for slots, settled, first in ((1, 1, 2), (2, 2, 4), (4, 4, 8)):
            server = Server(slots, 60)
            with threads, mock.patch.object(teacher, "_call", server), mock.patch.object(teacher, "find_ollama", lambda address: "http://x"), tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": home}):
                t = server.app = teacher.Ollama("m")
                got = [r for _, r in teacher.ahead(t, lambda n: (t.ask(str(n), {}), n)[1], range(60), in_order=False)]      # in order, a late one holds up new ones
                self.assertEqual(teacher.Ollama("m").at_once, max(2, settled))        # the next run knows it already
            self.assertEqual((sorted(got), t.at_once, max(server.busiest), t.tokens, t.open), (list(range(60)), settled, first, 60, 0))
            self.assertLessEqual(max(server.busiest[-3:]), settled)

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
        for elsewhere in ("claude.ai:443@evil.example/x", "claude.ai:@evil.example", "claude.ai@evil.example/x", "claude.ai:443.evil.example/x", "claude.ai\\@evil.example/x", "claude.ai:443\\@evil.example/x", "claude.ai%2f@evil.example/x", "evil.example#.claude.ai/x"):
            self.assertEqual(list(accounts._links("https://" + elsewhere, accounts.Claude.hosts)), [], elsewhere)
        self.assertEqual(list(accounts._links("https://claude.ai/x\u202eexample", accounts.Claude.hosts)), ["https://claude.ai/x"])      # turns the rest of the line around on the screen
        for good in ("https://claude.ai:443/x?a=b@c", "https://claude.ai", "https://claude.ai?x=1", "https://platform.claude.com/oauth/code?redirect_uri=http%3A%2F%2Flocalhost%3A1%2Fcallback&scope=user:profile+a#b"):
            self.assertEqual(list(accounts._links(f"Open {good}\n", accounts.Claude.hosts)), [good])

    def test_kinds_of_trouble(self):
        for said, kind in (("You've hit your limit · resets 3pm", accounts.LimitReached), ("Error 429 Too Many Requests", accounts.LimitReached), ("Not logged in · Please run /login", accounts.SignedOut), ("the word limit of 20", accounts.TeacherError)):
            self.assertIs(type(accounts.PROVIDERS["claude"].failed(said)), kind, said)

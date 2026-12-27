"""The browser app, run as its own program with stand-ins for the teacher and the training (demo.py)."""
import contextlib
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock
from urllib.parse import quote

from local_decider import engine, jobs, machine, remote, run, store, system, timing, web

ROOT = Path(__file__).parent.parent


class App(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.start()
        self.addCleanup(self.stop_everything)

    def start(self, speed=".01"):
        self.app = subprocess.Popen([sys.executable, "-m", "tests.demo", str(self.home), str(self.port)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "DEMO_SECONDS": speed})
        for _ in range(100):
            try:
                self.assertEqual(self.raw("GET", "/hello")[0], 200)
                break
            except OSError:
                time.sleep(.1)
        self.key = (self.home / "web-key").read_text()

    def stop_everything(self):
        self.app.kill()
        self.app.wait()
        for job in self.home.glob("projects/*/job.json"):
            pid = json.loads(job.read_text()).get("pid")
            if pid:
                system.end(pid)
        time.sleep(.2)

    def raw(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
        r = c.getresponse()
        got = r.status, r.read(), dict(r.getheaders())
        c.close()
        return got

    def ask(self, path, body=None, status=200):
        code, said, _ = self.raw("GET" if body is None else "POST", "/api/" + path, None if body is None else json.dumps(body), Cookie=f"local-decider-{self.port}={self.key}", Content_Type="application/json")
        self.assertEqual(code, status, said[:500])
        return json.loads(said)

    def until(self, name, good, seconds=30):
        end = time.time() + seconds
        while time.time() < end:
            p = self.ask("project/" + name)
            if good(p):
                return p
            time.sleep(.05)
        folder = self.home / "projects" / name
        self.fail(f"waited too long: {p}\n{(folder / 'job.json').read_text()}\n{(folder / 'job.log').read_text()[-3000:]}")

    def begin(self, sentence="Sort messages from customers"):
        self.ask("settings", {"teacher": "gemma4:26b-a4b"})
        name = self.ask("make", {"sentence": sentence, "search": True})["id"]
        asked = self.until(name, lambda p: p.get("questions"))["questions"]
        for n in range(len(asked)):
            p = self.ask(f"project/{name}/answer", {"number": n, **({"text": "in my own words"} if n == 1 else {"choice": 0}), "begin": n == len(asked) - 1})
        self.assertEqual(p["phase"], "training")
        return name

    def test_only_the_printed_link_opens_it(self):
        cookie = f"local-decider-{self.port}={self.key}"
        self.assertEqual(self.raw("GET", "/")[0], 403)
        self.assertEqual(self.raw("GET", "/?key=wrong")[0], 403)
        self.assertEqual(self.raw("GET", "/api/everything", Cookie=f"local-decider-{self.port}=wrong")[0], 403)
        code, _, headers = self.raw("GET", "/?key=" + self.key)
        self.assertEqual((code, headers["Location"]), (303, "/"))
        self.assertIn("HttpOnly; SameSite=Strict", headers["Set-Cookie"])
        self.assertIn(b"app.js", self.raw("GET", "/", Cookie=cookie)[1])
        for path in ("/../web.py", "/../pages/app.js", "/..%2fweb.py", "//etc/passwd", "/fonts.txt"):
            self.assertEqual(self.raw("GET", path, Cookie=cookie)[0], 404, path)
        # another website can't make the browser start something here
        for headers in ({"Origin": "https://evil.example"}, {"Content_Type": "text/plain"}):
            self.assertEqual(self.raw("POST", "/api/settings", "{}", **{"Cookie": cookie, "Content_Type": "application/json", **headers})[0], 403)
        self.assertEqual(self.raw("POST", "/api/settings", "{}", Content_Type="application/json")[0], 403)
        if not system.WINDOWS:      # there the folder already belongs to this person alone
            self.assertEqual((self.home / "web-key").stat().st_mode & 0o77, 0)

    def test_the_link_goes_only_to_our_own_app(self):
        real = self.port

        class Trap(BaseHTTPRequestHandler):     # another user's program at the port before ours, that asks our app for the right words
            def do_GET(self):
                c = http.client.HTTPConnection("127.0.0.1", real, timeout=10)
                c.request("GET", self.path)
                said = c.getresponse().read()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(said)

            def log_message(self, *_):
                pass
        trap = HTTPServer(("127.0.0.1", 0), Trap)
        self.addCleanup(trap.server_close)
        self.addCleanup(trap.shutdown)
        threading.Thread(target=trap.serve_forever, daemon=True).start()
        with mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": str(self.home)}):
            self.assertEqual(web.already_open([real]), real)
            self.assertIsNone(web.already_open([trap.server_port]))
            self.assertEqual(web.already_open([trap.server_port, real]), real)
        with tempfile.TemporaryDirectory() as other, mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": other}):
            self.assertIsNone(web.already_open([real]))     # open, but it belongs to somebody else

    def test_the_browser_starts_without_the_key(self):
        """Other users can read its command line on Linux. What is there works only for the person who started the app."""
        opened = []
        with mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": str(self.home)}), mock.patch.object(web.accounts, "has_browser", lambda: True), mock.patch.object(web.webbrowser, "open", opened.append), contextlib.redirect_stdout(io.StringIO()) as said:
            web.serve(port=self.port)
        self.assertIn(self.key, said.getvalue())
        self.assertNotIn(self.key, opened[0])
        code, _, headers = self.raw("GET", opened[0].split(str(self.port))[1])
        self.assertEqual(code, 303)
        self.assertIn(self.key, headers["Set-Cookie"])
        self.assertEqual(self.raw("GET", "/", Cookie=f"local-decider-{self.port}={web.browser_key(self.key)}")[0], 403)
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        with mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": str(self.home)}):
            app = web.server(port=port)
        threading.Thread(target=app.serve_forever, daemon=True).start()
        self.addCleanup(app.server_close)
        self.addCleanup(app.shutdown)
        for mine, host, source, wanted in ((True, "127.0.0.1", "", 303), (False, "127.0.0.1", "", 403), (True, "evil.example", "", 403), *([(True, "127.0.0.1", "127.0.0.2", 403)] if sys.platform == "linux" else [])):
            with self.subTest(mine=mine, host=host, source=source), mock.patch.object(web, "same_person", lambda *_: mine):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=60, source_address=source and (source, 0) or None)
                c.request("GET", "/?key=" + web.browser_key(self.key), headers={"Host": f"{host}:{port}"})
                self.assertEqual(c.getresponse().status, wanted)
                c.close()
        if os.path.exists("/proc/net/tcp") and os.getuid():
            with socket.create_connection(("127.0.0.1", self.port)) as c, mock.patch.dict(os.environ):
                os.environ.pop("WSL_DISTRO_NAME", None)
                ports = self.port, c.getsockname()[1]
                self.assertTrue(web.same_person(*ports))
                with mock.patch.object(os, "getuid", lambda me=os.getuid(): me + 1):
                    self.assertFalse(web.same_person(*ports))

    def test_a_download_says_where_it_goes(self):
        with mock.patch.object(web, "settings", lambda: {"remote": "sam@pc"}), mock.patch.object(web.threading, "Thread"), mock.patch.dict(web._pull, clear=True):
            self.assertIs(web.pull({"model": "m", "there": False})["there"], False)     # the page compares it with true and false
            web._pull.clear()
            self.assertIs(web.pull({"model": "m", "there": True})["there"], True)

    def test_from_sentence_to_answer(self):
        name = self.begin()
        p = self.until(name, lambda p: p["phase"] == "finished")
        self.assertEqual([a["answer"] for a in p["card"]["task"]["answers"]][1], "in my own words")
        got = self.ask(f"project/{name}/decide", {"texts": ["my parcel is late", " "]})["results"]
        self.assertEqual(next(iter(got[0]["answers"].values()))["answer"], "delivery")
        self.assertIn("empty", got[1]["problem"])
        self.assertEqual(self.ask("everything")["projects"][0]["phase"], "finished")
        self.ask(f"project/{name}/remove", {})
        self.assertFalse((self.home / "projects" / name).exists())
        self.ask("project/" + name, status=404)
        self.ask("project/..", status=404)

    def test_every_name_in_the_list_opens_and_no_name_leaves_the_folder(self):
        projects, outside = self.home / "projects", self.home / "outside"
        for folder in (projects / "Spam filter", projects / "größe", projects / "50% off", projects / "a" / "b", projects, outside):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "run.json").write_text(json.dumps({"sentence": "Is it spam?", "mode": "fast", "done": {}}))
        self.assertEqual(sorted(p["id"] for p in self.ask("everything")["projects"]), ["50% off", "Spam filter", "größe"])
        for name in ("50% off", "Spam filter", "größe"):
            self.assertEqual(self.ask("project/" + quote(name))["id"], name)
        self.ask("settings", {"teacher": "gemma4:26b-a4b"})
        self.ask("make", {"sentence": "Sort my messages", "instead": "../outside"})
        for name in ("", ".", "..", "../outside", "a/b", "a/../../outside", "..\\outside", ".\\Spam filter", str(outside), "C:", "C:\\", "C:Spam filter", "\0"):
            for sent in {quote(name, safe=""), quote(quote(name, safe=""), safe="")}:
                self.assertEqual(self.ask(f"project/{sent}", status=404)["problem"], "There is no such model.")
                self.ask(f"project/{sent}/remove", {}, status=404)
        for sent in ("../outside", "%2e%2e/outside", "a/b"):
            self.ask("project/" + sent, status=404)
        self.assertTrue((outside / "run.json").exists() and (projects / "a" / "b" / "run.json").exists())

    def test_pause_and_go_on(self):
        self.app.kill()
        self.app.wait()
        self.start(".05")
        name = self.begin()
        self.until(name, lambda p: p["running"] and sum(s["state"] == "done" for s in p["steps"]) >= 2)
        p = self.ask(f"project/{name}/pause", {})
        self.assertFalse(p["running"])
        done = [s["id"] for s in p["steps"] if s["state"] == "done"]
        time.sleep(.5)
        self.assertFalse(self.ask("project/" + name)["running"])
        p = self.ask(f"project/{name}/go-on", {})
        self.assertEqual([s["id"] for s in p["steps"] if s["state"] == "done"][:len(done)], done)
        self.until(name, lambda p: p["phase"] == "finished")

    def test_survives_closing_the_app_and_a_power_cut(self):
        self.app.kill()
        self.app.wait()
        self.start(".05")
        name = self.begin()
        job = lambda: json.loads((self.home / "projects" / name / "job.json").read_text())
        self.until(name, lambda p: p["running"] and any(s["state"] == "done" for s in p["steps"]))
        self.app.kill()     # the app is closed: the training goes on without it
        self.app.wait()
        time.sleep(.5)
        self.assertTrue(jobs.locked(self.home / "projects" / name))
        self.start(".05")
        self.assertTrue(self.ask("project/" + name)["running"])
        self.app.kill()     # a power cut ends both, without a word
        self.app.wait()
        system.end(job()["pid"])
        time.sleep(.3)
        self.start()
        self.assertTrue(self.ask("project/" + name)["running"])       # it carries on by itself
        self.until(name, lambda p: p["phase"] == "finished")

    def test_carries_on_when_the_killed_run_takes_a_moment_to_go(self):
        folder = self.home / "projects" / "slow"
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(json.dumps({"want": "train", "problem": None, "pid": None}))
        begun = []
        with mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": str(self.home)}), mock.patch.object(jobs, "begin", lambda f, what: begun.append((f.name, what))), open(folder / ".lock", "w") as held:
            system.lock(held)
            jobs.carry_on()
            self.assertEqual(begun, [])
            held.close()
            for _ in range(60):
                time.sleep(.05)
                if begun:
                    break
        self.assertEqual(begun, [("slow", "train")])

    def test_going_back_and_problems(self):
        self.ask("make", {"sentence": "Sort my messages", "search": True}, status=400)       # no teacher yet
        self.ask("settings", {"teacher": "gemma4:26b-a4b"})
        self.ask("make", {"sentence": "hm"}, status=400)
        first = self.ask("make", {"sentence": "Sort my messages", "search": True})["id"]
        self.assertEqual(self.ask("make", {"sentence": "Sort my messages", "search": True, "instead": first})["id"], first)
        second = self.ask("make", {"sentence": "Sort my letters", "search": False, "instead": first})["id"]
        self.assertEqual([p["id"] for p in self.ask("everything")["projects"]], [second])       # the first try is gone
        self.assertIn("doesn't look like", self.ask("settings", {"remote": "-oProxyCommand=evil"}, status=400)["problem"])
        self.until(second, lambda p: p.get("questions"))
        self.ask(f"project/{second}/answer", {"number": 0, "text": " "}, status=400)
        self.ask(f"project/{second}/answer", {"number": 99, "choice": 0}, status=400)


class Parts(unittest.TestCase):
    def test_two_saves_of_one_file_at_once(self):
        """The app pauses a job that is only just starting: both save job.json."""
        with tempfile.TemporaryDirectory() as tmp:
            file, others, replace = Path(tmp) / "job.json", [], os.replace

            def replace_later(*names):      # the other one saves just before the first one is done
                if not others:
                    others.append(threading.Thread(target=store.write_json, args=(file, {"want": None})))
                    others[0].start()
                    others[0].join()
                replace(*names)
            with mock.patch("os.replace", replace_later):
                store.write_json(file, {"want": "questions"})
            self.assertEqual(store.read_json(file), {"want": "questions"})
            with mock.patch("os.replace", side_effect=OSError), self.assertRaises(OSError):
                store.write_json(file, {"want": None})
            self.assertEqual((store.read_json(file), os.listdir(tmp)), ({"want": "questions"}, ["job.json"]))

    def test_an_ending_job_leaves_the_next_one_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            for pid, want in ((None, "train"), (os.getpid(), None)):
                (Path(tmp) / "job.json").write_text(json.dumps({"want": "train", "problem": None, "pid": pid}))
                jobs.note(Path(tmp), want=None)
                self.assertEqual(json.loads((Path(tmp) / "job.json").read_text())["want"], want)

    def test_looks_at_this_computer(self):
        found = machine.look(tempfile.gettempdir())
        self.assertTrue(found["memory"] > 1 and 0 < found["memory_free"] <= found["memory"] and found["cores"] and found["cpu"] and found["disk_free"] > 0, found)

    def test_ssh_gets_the_password_from_the_helper(self):
        """Without a server: ssh-keygen asks for the password of a key in the same way that ssh asks for a login."""
        word = "it's 100% \"odd\" & <ä> ^!$x"
        with tempfile.TemporaryDirectory() as tmp:
            made = ["ssh-keygen", "-q", "-t", "ed25519", "-N", "abc12", "-f", str(Path(tmp, "k"))]
            subprocess.run(made, check=True, stdin=subprocess.DEVNULL)
            inbuilt = Path("C:/Windows/System32/OpenSSH/ssh-keygen.exe")      # the one on ordinary Windows computers; Git brings another
            for given, good in (("abc12", True), ("wrong", False)):
                done = subprocess.run([str(inbuilt) if inbuilt.exists() else "ssh-keygen", "-y", "-f", str(Path(tmp, "k"))], env={**os.environ, **remote.asker(tmp, given)}, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, **system.alone())
                self.assertEqual(done.returncode == 0, good, done.stderr)
            helper = remote.asker(tmp, word)
            self.assertEqual(subprocess.run([helper["SSH_ASKPASS"], "Password: "], env={**os.environ, **helper}, capture_output=True).stdout.decode().rstrip("\n"), word)

    def test_addresses(self):
        for good, meant in (("sam@gaming-pc", ("sam@gaming-pc", None)), ("10.0.0.2:2222", ("10.0.0.2", "2222")), ("sam@[fe80::1]:22", ("sam@fe80::1", "22"))):
            self.assertEqual(remote.address(good), meant)
        for bad in ("", "-v", "a b", "a;b", "$(x)", "sam@-x", "a@b@c", "x\ny"):
            with self.assertRaises(ValueError, msg=bad):
                remote.address(bad)

    def test_says_plainly_what_a_computer_can_do(self):
        pc = {"name": "pc", "system": "Linux", "chip": "x86_64", "cards": [], "other_card": "", "memory": 16, "memory_free": 9, "cpu": "X", "cores": 8, "disk_free": 100, "engine": False}
        card = lambda gb: [{"name": "RTX", "total": gb, "free": gb}]
        for change, level, size in (({}, "slow", "base"), ({"cards": card(12)}, "good", "large"), ({"cards": card(4)}, "good", "base"), ({"cards": card(2)}, "slow", "base"), ({"disk_free": 3}, "no", "base"),
                                    ({"memory": 2}, "no", "base"), ({"memory": 0}, "slow", "base"), ({"system": "Darwin"}, "no", "base"), ({"system": "Darwin", "chip": "arm64"}, "slow", "base"), ({"other_card": "AMD"}, "slow", "base")):
            got = machine.judge({**pc, **change})
            self.assertEqual((got["level"], got["size"]), (level, size), change)
        self.assertEqual(machine.judge({**pc, "cards": card(12)}, {"gpu_gb": 4})["size"], "base")
        self.assertGreater(machine.judge({**pc, "cards": card(12)}, {"gpu_gb": 6})["minutes"], machine.judge({**pc, "cards": card(12)})["minutes"])

    def test_limits_reach_the_training(self):
        with mock.patch.dict(engine.LIMITS, gpu_gb=6, ram_gb=3, cores=2), mock.patch.object(engine, "gpus", lambda: [(0, 15, 0, 16)]):
            self.assertEqual(engine.free_gpu(None, print, "large"), (0, 6))
            s = engine.settings("d", "o", 0, 6, "large", 8, 1)
            self.assertEqual((s["cap_gb"], s["lean"]), (6, True))
            s = engine.settings("d", "o", None, 0, "base", 8, 1)
            self.assertEqual((s["cap_gb"], s["redo"], s["room"]), (0, True, 1024))
            self.assertEqual(engine._environment(None)["OMP_NUM_THREADS"], "2")
            with mock.patch.dict(os.environ, {"PYTHONPATH": "/another/python"}):
                self.assertNotIn("PYTHONPATH", engine._environment(None))
        self.assertNotIn("redo", engine.settings("d", "o", 0, 16, "large", 8, 1))

    def test_a_run_begun_with_fewer_examples_keeps_them(self):
        old, new, asked = {"mode": "fast"}, {"mode": "fast", "pile": timing.PILE}, {"mode": "fast", "pile": timing.PILE, "overrides": {"practice": 300}}
        self.assertEqual([timing.pile(s) for s in (old, new, asked)], [450, timing.PILE, 300])
        self.assertNotEqual(timing.key(old, "practice"), timing.key(new, "practice"))      # they don't take equally long
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": tmp}):
            left = [timing.steps({**s, "teacher": "t", "lead": None, "no_search": True, "done": {}}, {}, True, 300, True)[1] for s in (asked, old, new)]
            self.assertEqual(left, sorted(left))
            self.assertLess(left[0], left[2])
            self.assertEqual(store.read_json(run.start("sort things", mode="fast", name="new") / "run.json")["pile"], timing.PILE)

    def test_time_left_follows_the_measured_speed(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"LOCAL_DECIDER_HOME": tmp}):
            state = {"mode": "quick", "teacher": "t", "lead": None, "no_search": True, "done": {"plan": {"seconds": 35}}}
            now = lambda part, seconds, start=0: {"step": "tuning", "earlier": 0, "began": time.time() - seconds, "at": time.time(), "part": part, "from": start}
            left = lambda s, n: timing.steps(s, n, True, 300, True)[1]
            usual = left(state, {})
            self.assertGreater(left(state, now(.5, 1000)), usual)        # slower than usual
            self.assertLess(left(state, now(.5, 20)), usual)
            self.assertAlmostEqual(left(state, now(.5, 100)), left(state, now(.75, 50, .5)) + 50, delta=5)      # continued halfway, at the same speed
            slow = {**state, "done": {"plan": {"seconds": 140}}}
            self.assertGreater(left(slow, {}), 2 * usual)      # the teacher is slow here, so the other steps with it will be too
            timing.remember({**state, "done": {"practice": {"seconds": 3000}}})
            self.assertGreater(left(state, {}), usual + 2000)
            ids = [s["id"] for s in timing.steps({**state, "lead": "big", "no_search": False}, {}, True, 300, False)[0]]
            self.assertEqual(ids[1:4], ["real examples", "tuning", "check helper"])

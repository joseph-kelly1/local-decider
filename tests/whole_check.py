"""One complete run through the installed app, with the real training on the processor. Only the teacher is a stand-in, behind the same
door as Ollama. It pauses and continues the training, kills the app while it trains, and uses the finished model.
    python tests/whole_check.py [the local-decider program]        LOCAL_DECIDER_ENGINE=<python> uses an engine that is already there"""
import http.client, json, os, re, shutil, subprocess, sys, tempfile, threading, time      # noqa: E401
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.stdout.reconfigure(errors="replace")
from tests.fakes import FakeTeacher      # noqa: E402

PROGRAM, HOME, BEGAN = (sys.argv[1:] or [shutil.which("local-decider")])[0], Path(tempfile.mkdtemp(prefix="a home ")), time.time()
say = lambda *x: print(f"{time.time() - BEGAN:5.0f} s ", *x, flush=True)


class Ollama(BaseHTTPRequestHandler):
    def reply(self, value):
        data = json.dumps(value).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        self.reply({"/api/version": {"version": "0"}, "/api/tags": {"models": [{"name": "stand-in", "size": 1}]}, "/api/ps": {"models": []}}[self.path])

    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.reply({"response": json.dumps(FakeTeacher().ask(q["prompt"], q["format"], q["options"]["seed"])) if "format" in q else ""} if "prompt" in q else {})

    log_message = lambda *_: None


ollama = ThreadingHTTPServer(("127.0.0.1", 0), Ollama); threading.Thread(target=ollama.serve_forever, daemon=True).start()
ENV = {**os.environ, "LOCAL_DECIDER_HOME": str(HOME), "OLLAMA_HOST": f"http://127.0.0.1:{ollama.server_address[1]}", "LOCAL_DECIDER_GPU": "none"}


class App:
    def __init__(self):
        start = time.time(); self.process = subprocess.Popen([PROGRAM, "open", "--no-browser"], stdout=subprocess.PIPE, env=ENV, encoding="utf-8", errors="replace")
        for line in self.process.stdout:
            found = re.search(r"http://127\.0\.0\.1:(\d+)/\?key=(\S+)", line)
            if found:
                break
        self.port, self.key = int(found[1]), found[2]; say(f"the app opened in {time.time() - start:.1f} s")

    def ask(self, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        c.request("GET" if body is None else "POST", "/api/" + path, None if body is None else json.dumps(body), {"Cookie": f"local-decider-{self.port}={self.key}", "Content-Type": "application/json"})
        r = c.getresponse(); said = r.read(); assert r.status == 200, (r.status, said[:500])
        return json.loads(said)

    def until(self, good, seconds=1500):
        end = time.time() + seconds
        while time.time() < end:
            p = self.ask("project/" + NAME)
            assert not p.get("problem"), p["problem"]
            if good(p):
                return p
            time.sleep(.5)
        raise AssertionError(f"waited too long: {p}")


def seen():
    log = HOME / "projects" / NAME / "engine.log"
    return [int(n) for n in re.findall(r"^step (\d+)/", log.read_text(encoding="utf-8"), re.M)] if log.exists() else []


try:
    app = App(); say(app.ask("machine", {})["title"]); app.ask("settings", {"teacher": "stand-in", "limits": {"gpu_gb": 1}})
    NAME = app.ask("make", {"sentence": "Sort texts by colour", "search": False})["id"]
    questions = app.until(lambda p: p.get("questions") and not p["running"])["questions"]
    state = HOME / "projects" / NAME / "run.json"; state.write_text(json.dumps({**json.loads(state.read_text(encoding="utf-8")), "overrides": {"practice": 100, "tuning": 30, "exam": 30}, "always_train": True}), encoding="utf-8")
    for n in range(len(questions)):
        app.ask(f"project/{NAME}/answer", {"number": n, "choice": 0, "begin": n == len(questions) - 1})
    app.until(lambda p: len(seen()) >= 3); say("training has begun")
    start = time.time(); assert not app.ask(f"project/{NAME}/pause", {})["running"]; at = seen()[-1]; time.sleep(8)
    assert seen()[-1] == at and (HOME / "projects" / NAME / "model.part" / "stopped.pt").exists(); say(f"paused at step {at}, saving took {time.time() - start - 8:.0f} s")
    # the steps it did while the pause was on its way are saved, but not in the log
    app.ask(f"project/{NAME}/go-on", {}); app.until(lambda p: seen()[-1] > at); saved = int(re.findall(r"continuing at step (\d+)/", (HOME / "projects" / NAME / "engine.log").read_text(encoding="utf-8"))[-1]); assert at <= saved <= at + 4 and saved + 1 in seen(), (at, saved); say(f"went on from step {saved}")
    app.process.kill(); app.process.wait(); at = seen()[-1]; time.sleep(3); [time.sleep(.5) for _ in range(80) if seen()[-1] == at]; assert seen()[-1] > at, "it stopped together with the app"; say("training goes on without the app")
    app = App(); assert app.ask("project/" + NAME)["running"]
    p = app.until(lambda p: p["phase"] == "finished"); steps = seen(); assert len(steps) == len(set(steps)), "it did something twice"
    say("finished:", p["card"]["verdict"], {k: round(m["accuracy"], 2) for k, m in p["card"]["exam"].items()})
    start = time.time(); got = app.ask(f"project/{NAME}/decide", {"texts": ["amber boat candle about-green", "ember fjord about-blue ä 漢字"]})["results"]
    say(f"decided in {time.time() - start:.1f} s:", [next(iter(g["answers"].values())) for g in got]); assert [next(iter(g["answers"].values()))["answer"] for g in got] == ["green", "blue"]
    said = subprocess.run([PROGRAM, "decide", NAME, "velvet willow about-red"], env=ENV, capture_output=True); assert b"red" in said.stdout, said; say("the command line works too")
    app.ask(f"project/{NAME}/remove", {}); assert not (HOME / "projects" / NAME).exists(); say("all good")
except BaseException:
    for f in sorted(HOME.glob("projects/*/*.log")):
        print(f"--- {f.name}\n" + "\n".join(f.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]))
    raise
finally:
    app.process.kill()

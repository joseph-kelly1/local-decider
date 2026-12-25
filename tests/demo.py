"""The browser app with stand-ins for the teacher, the training and the accounts, for looking at the pages and for test_web.py.
    python -m tests.demo <folder for its files> [port]"""
import json, os, random, shutil, sys, time      # noqa: E401
from pathlib import Path
from unittest import mock

HERE = Path(__file__).parent
if __name__ == "__main__":
    os.environ["LOCAL_DECIDER_HOME"] = sys.argv[1]
from local_decider import accounts, engine, find, jobs, run, teacher, web      # noqa: E402
from local_decider.store import home                                  # noqa: E402
from tests.fakes import FakeEngine, FakeTeacher                       # noqa: E402

SPEED = float(os.environ.get("DEMO_SECONDS", ".15"))
QUESTIONS = [("A customer wants money back because the parcel came late. Who gets the message?", "It fits two of your groups, so this decides many messages", ["delivery", "billing", "returns"]),
             ("Someone asks where their refund is. Which answer should that get?", "It is about money and about a return", ["billing", "returns"]),
             ("Where do these messages come from?", "It decides how the practice messages are written", ["A contact form on our website", "Emails to our shop", "A chat window"])]


class Teacher(FakeTeacher):
    model = "gemma4:26b-a4b"

    def ask(self, prompt, schema, seed=0, temperature=0):
        time.sleep(SPEED)
        if "ask" in schema["properties"]:
            time.sleep(10 * SPEED)
            return {"answers_are": "named", "ask": [{"about": "close call", "question": q, "why": w, "answers": a} for q, w, a in QUESTIONS]}
        return super().ask(prompt, schema, seed, temperature)

    def task(self):
        t = super().task()
        t["title"] = "Customer messages"
        t["questions"][0].update(instructions="Which team should get this message?", options=[{"name": n, "meaning": f"about {n}"} for n in ("delivery", "billing", "returns")])
        return t


class Engine(FakeEngine):
    def train(self, data, out, gpu, free, size, rounds, seed, logfile, log, on_step):
        for i in range(100):
            time.sleep(SPEED)
            on_step(i + 1, 100)
        super().train(data, out)
        (out / "decider.json").write_text("{}")


class Decider:
    def __init__(self, *_, **__):
        self.process = mock.Mock(poll=lambda: None)
        time.sleep(5 * SPEED)

    def ask(self, record):
        words = {"billing": "money refund charge pay invoice".split(), "delivery": "parcel late arrive where".split(), "returns": "return back wrong size".split()}
        return {"scores": {k: {o: 1.7 * sum(w in record["text"].lower() for w in words.get(o, [])) + random.random() * .3 for o in q["options"]} for k, q in record["questions"].items()}}

    def close(self):
        pass


def patch():
    def quick(self, *a, **k):
        first(self, *a, **{**k, "teacher": Teacher(), "engine_module": Engine()})
        self.p.state["overrides"] = {"practice": 60, "tuning": 30, "exam": 40}
        self.p.save()
    first = run.Run.__init__
    run.Run.__init__ = quick
    find.sources = lambda *a: []
    engine.Decider, engine.setup, engine.installed = Decider, lambda *a: None, lambda: True
    begin = jobs.subprocess.Popen
    jobs.subprocess.Popen = lambda args, **k: begin([sys.executable, "-m", "tests.demo", str(home()), "work", *args[4:]], **{**k, "cwd": HERE.parent}) if "work" in args else begin(args, **k)
    web.ollama = lambda host=None: {"running": True, "models": [{"id": "gemma4:26b-a4b", "name": "gemma4:26b-a4b", "gb": 17, "good": True}, {"id": "gpt-oss:120b", "name": "gpt-oss:120b", "gb": 65, "good": True}]}
    teacher.connect = lambda *a: Teacher()
    # never the real accounts, programs or installers of whoever runs this
    fakes = home() / "fake-programs"
    fakes.mkdir(parents=True, exist_ok=True)
    os.environ.update(HOME=str(fakes), PATH=f"{fakes}:/usr/bin:/bin")
    put = lambda name: (shutil.copy(HERE / "fake_program.py", fakes / name), (fakes / name).chmod(0o755))
    put("claude"), put("codex")
    accounts.Provider.add_program = lambda self, log=None: (time.sleep(10 * SPEED), put(self.program), setattr(self, "_status", None))
    if os.environ.get("DEMO_OPEN"):       # lets one test page show many of ours in frames, without the key
        web.Handler.known, web.Handler.end_headers = lambda self: True, lambda self: (self._headers_buffer.__setitem__(slice(None), [h for h in self._headers_buffer if b"X-Frame" not in h and b"Security-Policy" not in h]), web.BaseHTTPRequestHandler.end_headers(self))[1]


if __name__ == "__main__":
    patch()
    if sys.argv[2:3] == ["work"]:
        jobs.work(*sys.argv[3:])
    else:
        web.serve(port=int((sys.argv[2:] or ["4999"])[0]), browser=False)

"""A stand-in teacher and engine, so the whole run can be tested in seconds without a GPU or Ollama."""
import hashlib
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path

WORDS = "amber boat candle drift ember fjord grape hollow iris jungle kettle lemon marble nectar orbit pebble quartz ribbon saddle timber umbrella velvet willow yonder zephyr".split()


def fake_program(folder, name):
    """Put a stand-in for a provider's program there (fake_program.py). Windows only starts real .exe files, so there it goes into one."""
    source = Path(__file__).with_name("fake_program.py")
    if sys.platform != "win32":
        shutil.copy(source, folder / name)
        return (folder / name).chmod(0o755)
    import io
    import zipfile
    from pip._vendor import distlib
    pack = io.BytesIO()
    with zipfile.ZipFile(pack, "w") as z:
        z.writestr("__main__.py", source.read_text(encoding="utf-8"))
    (folder / f"{name}.exe").write_bytes(Path(distlib.__file__).with_name("t64.exe").read_bytes() + f'#!"{sys.executable}"\r\n'.encode() + pack.getvalue())


def only_these(folder):
    """The settings with which none of the real programs, accounts or files of whoever runs the tests can be found."""
    system = f"{os.environ.get('SystemRoot')}\\System32" if sys.platform == "win32" else "/usr/bin:/bin"
    return {"PATH": f"{folder}{os.pathsep}{system}", "HOME": str(folder), "USERPROFILE": str(folder), "LOCALAPPDATA": str(folder)}


class FakeTeacher:
    model, is_local, asks = "fake", False, False

    def __init__(self, question="choice", die_after=None, split=.1):
        self.question, self.die_after, self.split, self.calls, self.mixes_up = question, die_after, split, 0, {}

    def loaded(self):
        return []

    def ask(self, prompt, schema, seed=0, temperature=0):
        self.calls += 1
        if self.die_after is not None and self.calls > self.die_after:
            os._exit(9)     # like kill -9: no clean-up of any kind
        rng = random.Random(hashlib.sha256(f"{prompt}|{seed}".encode()).hexdigest())
        if "ask" in schema["properties"]:
            return {"answers_are": "named", "ask": [{"about": "toss-up", "question": "Pointless?", "why": "w", "answers": ["a", "b"]}] + [{"about": "close call", "question": f"Question {i}?", "why": "it matters", "answers": [f"guess {i}", f"second {i}"]} for i in range(3)]}
        if schema["properties"].keys() == {"question"}:       # whether the inputs are questions; only then the run would look in the library
            return {"question": self.asks}
        if all("useful" in v.get("enum", ()) for v in schema["properties"].values()):
            return {k: "useful" for k in schema["properties"]}
        if "answers" in schema["properties"]:
            return {"answers": "with_input" if self.question == "pick" else "fixed"}
        if "areas" in schema["properties"]:
            return {"title": "t", "input_is": "a text", "written_by": "someone", "option_is": "a reply", "instructions": "Which?", "fewest_options": 4, "most_options": 2,
                    "areas": [f"area {i}" for i in range(8)], "traps": ["looks right"] * 5, "rules": ["r1", "r2", "r3"], "assumptions": ["a"]}
        if "plan" in schema["properties"]:
            return {"problems": [], "plan": self.task()}
        if "questions" in schema["properties"]:
            return self.task()
        return self.fill(schema, rng, prompt)

    def task(self):
        names = {"choice": ["red", "green", "blue"], "many": ["red", "green", "blue", "pink", "grey", "teal", "gold"], "two": ["red", "green", "blue"], "yes_no": ["yes", "no"], "scale": ["low", "middle", "high"]}[self.question]
        return {"title": "t", "input_is": "a text", "written_by": "someone", "rules": ["r1", "r2", "r3"], "assumptions": ["a"],
                "questions": [{"id": "Main One", "type": "choice" if self.question in ("many", "two") else self.question, "instructions": "Which?", "options_named_in_sentence": True, "options": [{"name": n, "meaning": f"about {n}"} for n in names]}]
                + ([{"id": "sure", "type": "yes_no", "instructions": "Sure?", "options_named_in_sentence": False, "options": [{"name": n, "meaning": n} for n in ("yes", "no")]}] if self.question == "two" else [])}

    def fill(self, schema, rng, prompt, key=""):
        kind = schema["type"]
        if kind == "object":
            return {k: self.fill(v, rng, prompt, k) for k, v in schema["properties"].items()}
        if kind == "array":
            about = re.search(r'whose correct answer is "(.+?)"', prompt)    # ideas for one answer
            return [self.fill(schema["items"], rng, prompt, f"x. {about[1]}" if about else "") for _ in range(schema["minItems"])]
        if kind == "integer":
            return rng.randint(5, 30)
        if "letter of the one best candidate" in prompt:     # the input and its right option end in the same digit
            text, options = re.search(rf"^\[{key}\] (.*)\n((?:  [A-H]\. .*\n?)+)", prompt, re.M).groups()
            right = next(o.split(".")[0].strip() for o in options.splitlines() if o.endswith("right for " + text[-1]))
            return rng.choice(schema["enum"]) if rng.random() < self.split else right
        if "enum" in schema:    # labelling: read the answer the text gives away, sometimes disagree
            line = re.search(rf"^\[{key}\] (.*)$", prompt, re.M)
            right = next((n for n in schema["enum"] if line and f"about-{n}" in line[1]), schema["enum"][0])
            right = self.mixes_up.get(right, right)
            return rng.choice(schema["enum"]) if rng.random() < self.split else right
        answer = key.split(". ", 1)[-1].replace("_", " ")
        return " ".join(rng.choices(WORDS, k=8)) + f" about-{answer}"


class FakeEngine:
    SIZES = {"large": ("fake-large", "1"), "base": ("fake-base", "1")}

    def __init__(self, untrained=.6, trained=.9):
        self.skill, self.trained_times = {"untrained": untrained, "trained": trained}, 0

    def free_gpu(self, teacher, log, size, scoring=False):
        return 0, 16

    def best_size(self):
        return "large"

    def gpus(self):
        return [(0, 16, 0, 16)]

    def epochs(self, examples):
        return 8

    def score(self, run, pairs, gpu, logfile):
        skill = self.skill["untrained" if run in self.SIZES else "trained"]
        for source, target in pairs:
            rows = []
            for n, line in enumerate(Path(source).read_text().splitlines()):
                r, rng = json.loads(line), random.Random(f"{n}{run in self.SIZES}")
                scores = {}
                for qid, q in r["questions"].items():
                    keys, right = list(q["options"]), q["answer"]
                    good = rng.random() < skill
                    pick = right if good else rng.choice([k for k in keys if k != right])
                    scores[qid] = {k: (rng.uniform(2, 5) if good else rng.uniform(.5, 2)) if k == pick else 0.0 for k in keys}
                rows.append(scores)
            Path(target).write_text(json.dumps({"rows": rows, "ms_each": 1.0}))

    def train(self, data, out, gpu, free, size, *rest, after=(), held=()):
        self.trained_times += 1
        out.mkdir(exist_ok=True)
        self.score(out, after, gpu, None)
        self.score(size, [(a, b) for a, b, _ in held], gpu, None)
        self.score(out, [(a, c) for a, _, c in held], gpu, None)

    def set_temperature(self, run, value):
        (run / "temperature").write_text(str(value))

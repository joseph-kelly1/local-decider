"""Use a finished model from your own program:

    from local_decider import load
    model = load("spam")
    model("You have won a prize!")       # {"answer": "yes", "confidence": 0.98, "sure": True, "probabilities": {...}}
"""
import sys

from . import engine, examples, pick, report
from .run import projects_dir
from .store import read_json


class Model:
    def __init__(self, name, cpu=False):
        self.name, folder = name, projects_dir() / name
        self.card, choice = read_json(folder / "scorecard.json"), read_json(folder / "choice.json")
        if not (folder / "run.json").exists():
            raise SystemExit(f"There is no project called {name}. See: local-decider list")
        if not self.card:
            raise SystemExit(f"{name} isn't finished. Continue it with: local-decider resume {name}")
        if "size" not in self.card:
            raise SystemExit(f"{name} was made by an older version, whose models no longer run. Make it again with: local-decider make \"{self.card['task']['sentence']}\" --name another-name")
        self.task = read_json(folder / "task.json")
        self.changing = pick.is_pick(self.task)
        gpu = next((g[0] for g in engine.gpus() if g[1] > 3), None) if not cpu else None
        self.short = gpu is None and (self.card.get("short") or {}).get("use")
        self.settings = self.card["short"] if self.short else self.card
        engine.setup(lambda line: print(line, file=sys.stderr))      # a model trained on another computer may be the first one here
        trained, log = choice["model"] == "trained", folder / "engine.log"
        try:
            self.model = engine.Decider(folder / "model" if trained else self.card["size"], gpu, log)
        except engine.EngineError:
            if trained:
                raise
            self.model = engine.Decider(self.card["size"], gpu, log, offline=False)       # the ready-made model isn't on this computer yet

    def decide(self, text, options=None):
        """{question: {"answer", "confidence", "probabilities", "needs_review"}}"""
        text = str(text)
        if not text.strip():
            raise ValueError("There is nothing to decide on: the text is empty.")
        if self.changing and len(set(options or [])) < max(2, len(options or [])):
            raise ValueError("This model picks from at least two different options that you give it.")
        if options and not self.changing:
            raise ValueError("This model has its own fixed options, so leave out the options.")
        record = examples.record(self.task, text, options=options)
        got, answers = self.model.ask(examples.shorten(record) if self.short else record), {}
        for q in (examples.asked(q, options) for q in self.task["questions"]):
            p = report.softmax(got["scores"][q["id"]], self.settings["temperature"])
            best = max(p, key=p.get)
            cutoff = self.settings["cutoffs"][q["id"]]
            answers[q["id"]] = {"answer": best, "confidence": round(p[best], 4), "probabilities": {k: round(v, 4) for k, v in p.items()}, "needs_review": cutoff is None or p[best] < cutoff}
        return answers

    def __call__(self, text, options=None):
        answers = {k: {"answer": a["answer"], "confidence": a["confidence"], "sure": not a["needs_review"], "probabilities": a["probabilities"]} for k, a in self.decide(text, options).items()}
        return next(iter(answers.values())) if len(answers) == 1 else answers

    def close(self):
        self.model.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

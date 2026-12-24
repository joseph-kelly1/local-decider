"""local-decider: one sentence in, a small local decision model out."""
import argparse
import json
import sys

from . import engine, examples, report
from .run import MODES, Run, projects_dir, start
from .store import read_json


def find(name):
    folder = projects_dir() / name
    if not (folder / "run.json").exists():
        raise SystemExit(f"There is no project called {name}. See: local-decider list")
    return folder


def make(a):
    folder = start(a.sentence, a.mode, a.name, a.teacher, a.seed, a.always_train)
    finish(folder, a)


def finish(folder, a):
    print(f"Project: {folder}\nThis needs nothing from you. If it stops, continue it with: local-decider resume {folder.name}\n")
    Run(folder, a.ollama, not a.no_restore).go()
    print("\n" + (folder / "scorecard.md").read_text(encoding="utf-8"))
    print(f'Try it: local-decider decide {folder.name} "some text"')


def show(a):
    card = find(a.name) / "scorecard.md"
    if not card.exists():
        raise SystemExit(f"{a.name} isn't finished. Continue it with: local-decider resume {a.name}")
    print(card.read_text(encoding="utf-8"))


def listing(a):
    for run in sorted(projects_dir().glob("*/run.json")):
        state, card = read_json(run), read_json(run.with_name("scorecard.json"))
        print(f"{run.parent.name:45} {card['verdict'] if card else 'unfinished':16} {state['sentence'][:70]}")


def decide(a):
    folder = find(a.name)
    card, choice = read_json(folder / "scorecard.json"), read_json(folder / "choice.json")
    if not card:
        raise SystemExit(f"{a.name} isn't finished. Continue it with: local-decider resume {a.name}")
    task, trained = read_json(folder / "task.json"), choice["model"] == "trained"
    gpu = next((i for i, free, _ in engine.gpus() if free > 5), None) if not a.cpu else None
    model = engine.Decider(folder / "model" if trained else engine.START, gpu, folder / "engine.log")
    short = gpu is None and (card.get("short") or {}).get("use")
    settings = card["short"] if short else card
    try:
        for text in [a.text] if a.text is not None else (line.rstrip("\n") for line in sys.stdin):
            if not text.strip():
                raise SystemExit("There is nothing to decide on: the text is empty.")
            got = model.ask(examples.shorten(examples.record(task, text)) if short else examples.record(task, text))
            answers = {}
            for q in task["questions"]:
                p = report.softmax(report.by_name(q, got["logits"][q["id"]]), settings["temperature"])
                pick = max(p, key=p.get)
                cutoff = settings["cutoffs"][q["id"]]
                answers[q["id"]] = {"answer": pick, "confidence": round(p[pick], 4), "probabilities": {k: round(v, 4) for k, v in p.items()}, "needs_review": cutoff is None or p[pick] < cutoff}
            print(json.dumps({"model": a.name, "answers": answers}, ensure_ascii=False), flush=True)
    finally:
        model.close()


def main():
    top = argparse.ArgumentParser(prog="local-decider", description=__doc__)
    sub = top.add_subparsers(dest="command", required=True)

    def running(p):
        p.add_argument("--ollama", help="Ollama's address, if it isn't on this machine")
        p.add_argument("--no-restore", action="store_true", help="don't reload the models that were pinned in Ollama before")

    p = sub.add_parser("make", help="make a decision model from one sentence")
    p.add_argument("sentence")
    p.add_argument("--mode", choices=MODES, default="quick", help="quick: 300 practice examples; full: 1,200")
    p.add_argument("--name", help="project name (default: from the sentence)")
    p.add_argument("--teacher", help="the Ollama model that writes and labels the examples")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--always-train", action="store_true", help="train even if the untrained model is already good enough")
    running(p)
    p.set_defaults(run=make)
    p = sub.add_parser("resume", help="continue a stopped run")
    p.add_argument("name")
    running(p)
    p.set_defaults(run=lambda a: finish(find(a.name), a))
    p = sub.add_parser("decide", help="use a finished model on one text, or on one text per line from standard input")
    p.add_argument("name")
    p.add_argument("text", nargs="?")
    p.add_argument("--cpu", action="store_true", help="don't use the GPU")
    p.set_defaults(run=decide)
    p = sub.add_parser("show", help="print a scorecard")
    p.add_argument("name")
    p.set_defaults(run=show)
    sub.add_parser("list", help="list projects").set_defaults(run=listing)
    sub.add_parser("setup", help="install the engine now instead of on the first run").set_defaults(run=lambda a: engine.setup())
    a = top.parse_args()
    try:
        a.run(a)
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Everything so far is saved.") from None
    except engine.EngineError as error:
        raise SystemExit(f"The engine failed: {error}") from None


if __name__ == "__main__":
    main()

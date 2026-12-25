"""local-decider: one sentence and a few answers in, a small local decision model out."""
import argparse
import json
import sys
import time

from . import accounts, ask, engine, examples, pick, report
from .run import MODES, Run, projects_dir, start
from .store import read_json


def find(name):
    folder = projects_dir() / name
    if not (folder / "run.json").exists():
        raise SystemExit(f"There is no project called {name}. See: local-decider list")
    return folder


def make(a):
    folder = start(a.sentence, a.mode, a.name, a.teacher, a.seed, a.always_train, a.size, a.no_search, a.lead)
    finish(folder, a)


def finish(folder, a):
    print(f"Project: {folder}\nIf it stops, continue it with: local-decider resume {folder.name}")
    state = read_json(folder / "run.json")
    here = "plan" not in state["done"] and sys.stdin.isatty() and sys.stdout.isatty() and not a.no_questions
    print("I'll ask a few questions first. After that it needs nothing from you.\n" if here else "It needs nothing from you.\n")
    Run(folder, a.ollama, not a.no_restore, answer=in_terminal if here else None).go()
    print("\n" + (folder / "scorecard.md").read_text(encoding="utf-8"))
    print(f'Try it: local-decider decide {folder.name} "some text"')


def in_terminal(question, number, total):
    print(f"\n{number} of {total}. {question['question']}\n   ({question['why'].rstrip('.')})")
    for i, text in enumerate(question["answers"], 1):
        print(f"   {i}. {text}" + ("  (my guess)" if i == 1 else ""))
    while True:
        try:
            answer = ask.understand(question, input("   Your answer (a number, or your own words; Enter for 1): "))
        except EOFError:
            raise KeyboardInterrupt from None
        if answer is not None:
            break
        print(f"   Choose from 1 to {len(question['answers'])}, or type your own answer.")
    if number == total:
        print("\nThat's all I need. You can leave this running.\n")
    return answer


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
    if "size" not in card:
        raise SystemExit(f"{a.name} was made by an older version, whose models no longer run. Make it again with: local-decider make \"{card['task']['sentence']}\" --name another-name")
    task, trained = read_json(folder / "task.json"), choice["model"] == "trained"
    gpu = next((g[0] for g in engine.gpus() if g[1] > 3), None) if not a.cpu else None
    model = engine.Decider(folder / "model" if trained else card["size"], gpu, folder / "engine.log")
    short = gpu is None and (card.get("short") or {}).get("use")
    settings, changing = card["short"] if short else card, pick.is_pick(task)
    if changing and a.text is not None and len(set(a.options or [])) < max(2, len(a.options or [])):
        raise SystemExit('This model picks from at least two different options that you give it: local-decider decide ' + a.name + ' "text" --options "first" "second"')
    if a.options and not changing:
        raise SystemExit("This model has its own fixed options, so leave out --options.")
    try:
        for text in [a.text] if a.text is not None else (line.rstrip("\n") for line in sys.stdin):
            options = a.options
            if changing and a.text is None and text.strip():
                text, options = with_options(text)
            if not text.strip():
                raise SystemExit("There is nothing to decide on: the text is empty.")
            record = examples.record(task, text, options=options)
            got = model.ask(examples.shorten(record) if short else record)
            answers = {}
            for q in (examples.asked(q, options) for q in task["questions"]):
                p = report.softmax(got["scores"][q["id"]], settings["temperature"])
                best = max(p, key=p.get)
                cutoff = settings["cutoffs"][q["id"]]
                answers[q["id"]] = {"answer": best, "confidence": round(p[best], 4), "probabilities": {k: round(v, 4) for k, v in p.items()}, "needs_review": cutoff is None or p[best] < cutoff}
            print(json.dumps({"model": a.name, "answers": answers}, ensure_ascii=False), flush=True)
    finally:
        model.close()


def with_options(line):
    """One line of standard input for a model whose options change: {"text": ..., "options": [...]}"""
    try:
        got = json.loads(line)
        text, options = got["text"], [str(o) for o in got["options"]]
        if not isinstance(text, str):
            text = json.dumps(text, ensure_ascii=False)
        if len(options) < 2 or len(set(options)) < len(options):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise SystemExit('Each line must look like {"text": "...", "options": ["first", "second"]}, with at least two different options.') from None
    return text, options


def connect(a):
    """Sign in with an AI account through the provider's own program. Without a name: what is connected."""
    if not a.account:
        for key, p in accounts.PROVIDERS.items():
            s = p.status()
            print(f"{key:9} {p.name:8} {'connected' + (f' ({s["plan"]})' if s['plan'] else '') if s['signed_in'] else 'not connected'}")
        return
    p = accounts.PROVIDERS[a.account]
    print(f"{p.about}\nThis app never sees your password or login.\n\nWorth knowing: {p.note}\n")
    if not p.path():
        if input(f"{p.name}'s program ({p.program}) isn't installed. Install it with the official installer? [y/N] ").strip().lower() not in ("y", "yes"):
            raise SystemExit("Nothing was changed.")
        p.add_program(print)
    if not p.status(fresh=True)["signed_in"]:
        attempt = accounts.SignIn(p, here=not a.elsewhere and accounts.has_browser())
        try:
            follow(attempt)
        finally:
            attempt.stop()
    models = ", ".join(f"{a.account}:{m['id']}" for m in p.models())
    print(f"{p.name} is connected. Models: {models}\nUse one like this: local-decider make \"...\" --teacher {a.account}:{p.suggested('helper')} --lead {a.account}:{p.suggested('lead')}")


def follow(attempt):
    """Show what the person has to do until the sign-in is over."""
    shown = False
    while True:
        s = attempt.state
        if s["phase"] == "failed":
            raise SystemExit(s["message"])
        if s["phase"] in ("done", "stopped"):
            return
        if s["phase"] == "waiting" and not shown:
            shown = True
            print(f"Open this page and sign in:\n\n  {s['url']}\n" + (f"\nType this code there: {s['code']}\n" if s["code"] else ""))
            while attempt.state["wants_code"]:
                try:
                    attempt.answer(input("Paste the code from that page: "))
                except ValueError as error:
                    print(error)
        time.sleep(.2)


def disconnect(a):
    p = accounts.PROVIDERS[a.account]
    if p.status(fresh=True)["signed_in"]:
        if input(f"This signs {p.program} out for everything on this computer that uses it, not only this app. Go on? [y/N] ").strip().lower() not in ("y", "yes"):
            raise SystemExit("Nothing was changed.")
        p.sign_out()
    print(f"{p.name} is not connected.")


def main(words=None):
    top = argparse.ArgumentParser(prog="local-decider", description=__doc__)
    sub = top.add_subparsers(dest="command", required=True)

    def running(p):
        p.add_argument("--ollama", help="Ollama's address, if it isn't on this machine")
        p.add_argument("--no-restore", action="store_true", help="don't reload the models that were pinned in Ollama before")
        p.add_argument("--no-questions", action="store_true", help="don't ask anything; the teacher guesses what you mean")

    p = sub.add_parser("make", help="make a decision model from one sentence")
    p.add_argument("sentence")
    p.add_argument("--mode", choices=MODES, default="quick", help="quick: 300 practice examples; full: 1,200")
    p.add_argument("--name", help="project name (default: from the sentence)")
    p.add_argument("--teacher", help="the model that writes and labels the examples: one in Ollama, or an account such as claude:sonnet")
    p.add_argument("--lead", help="a stronger model that asks the questions, plans and checks the teacher's work (default: the teacher)")
    p.add_argument("--size", choices=engine.SIZES, help="large: more accurate. base: about four times faster without a graphics card. Default: large if this machine's graphics card can train it")
    p.add_argument("--no-search", action="store_true", help="don't look for real examples in public datasets; the teacher writes everything")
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
    p.add_argument("--options", nargs="+", help="the options to pick from, for a model whose options change with each input")
    p.add_argument("--cpu", action="store_true", help="don't use the GPU")
    p.set_defaults(run=decide)
    p = sub.add_parser("show", help="print a scorecard")
    p.add_argument("name")
    p.set_defaults(run=show)
    sub.add_parser("list", help="list projects").set_defaults(run=listing)
    p = sub.add_parser("connect", help="use your Claude, ChatGPT or Google account as the teacher")
    p.add_argument("account", nargs="?", choices=accounts.PROVIDERS)
    p.add_argument("--elsewhere", action="store_true", help="your web browser is on another computer than this one")
    p.set_defaults(run=connect)
    p = sub.add_parser("disconnect", help="sign out of an account")
    p.add_argument("account", choices=accounts.PROVIDERS)
    p.set_defaults(run=disconnect)
    sub.add_parser("setup", help="install the engine now instead of on the first run").set_defaults(run=lambda a: engine.setup())
    a = top.parse_args(words)
    try:
        a.run(a)
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Everything so far is saved.") from None
    except accounts.TeacherError as error:
        raise SystemExit(str(error)) from None
    except engine.EngineError as error:
        raise SystemExit(f"The engine failed: {error}") from None


if __name__ == "__main__":
    main()

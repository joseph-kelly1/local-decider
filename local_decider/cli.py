"""local-decider: one sentence and a few answers in, a small local decision model out."""
import argparse
import json
import sys
import time

from . import accounts, ask, engine, jobs, use
from .run import MODES, Run, projects_dir, start
from .store import read_json
from .timing import pile


def find(name):
    folder = projects_dir() / name
    if not (folder / "run.json").exists():
        raise SystemExit(f"There is no project called {name}. See: local-decider list")
    return folder


def enough(text):
    if not text.isdigit() or not 100 <= int(text) <= 5000:
        raise argparse.ArgumentTypeError("choose between 100 and 5000")
    return int(text)


def make(a):
    folder = start(a.sentence, a.mode, a.name, a.teacher, 1 if a.seed is None else a.seed, a.always_train, a.size, a.no_search, a.lead, **({"overrides": {"practice": a.examples}} if a.examples else {}))
    same_settings(folder, a)
    finish(folder, a)


def same_settings(folder, a):
    """Repeating a command continues its project, which keeps the settings it began with. So don't take others without a word."""
    state = read_json(folder / "run.json")
    typed = {"teacher": a.teacher, "lead": a.lead, "size": a.size, "seed": a.seed, "examples": a.examples, "no_search": a.no_search or None, "always_train": a.always_train or None}
    saved = {**state, "examples": pile(state) if state["mode"] == "fast" else (state.get("overrides") or {}).get("practice", MODES[state["mode"]]["practice"])}
    other = []
    for k, want in typed.items():
        has = saved.get(k)
        if want is None or want == has or want in accounts.PROVIDERS and str(has).startswith(f"{want}:"):      # "claude" became "claude:opus"
            continue
        flag = "--" + k.replace("_", "-")
        other.append(f"without {flag}" if want is True else f"with {flag} {has}" if has else f"with the usual {flag[2:]}")
    if other:
        raise SystemExit(f"{folder.name} already exists, {' and '.join(other)}. Continue it like that with: local-decider resume {folder.name}\nFor a new one with your settings, add another --name.")


def finish(folder, a):
    print(f"Project: {folder}\nIf it stops, continue it with: local-decider resume {folder.name}")
    state = read_json(folder / "run.json")
    kept = {k: getattr(a, k) or state.get(k) for k in ("ollama", "no_restore", "no_questions")}
    here = "plan" not in state["done"] and sys.stdin.isatty() and sys.stdout.isatty() and not kept["no_questions"]
    print("I'll ask a few questions first. After that it needs nothing from you.\n" if here else "It needs nothing from you.\n")
    run = Run(folder, kept["ollama"], not kept["no_restore"], answer=in_terminal if here else None)
    run.p.state.update(kept)        # so that "resume" needs none of them again
    run.p.save()
    run.go()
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
    if a.options and len(set(a.options)) < max(2, len(a.options)):
        raise SystemExit("Give at least two different options.")
    with use.Model(a.name, a.cpu) as model:
        for text in [a.text] if a.text is not None else (line.rstrip("\n") for line in sys.stdin):
            options = a.options
            if a.text is None and not text.strip():     # still one line out for each line in, so that they can be matched
                print(json.dumps({"model": a.name, "problem": "This line is empty."}), flush=True)
                continue
            if model.changing and a.text is None:
                text, options = with_options(text)
            try:
                answers = model.decide(text, options)
            except ValueError as error:
                raise SystemExit(f"{error}" + (f' For example: local-decider decide {a.name} "text" --options "first" "second"' if model.changing else "")) from None
            print(json.dumps({"model": a.name, "answers": answers}, ensure_ascii=False), flush=True)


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
            plan = f" ({s['plan']})" if s["plan"] else ""
            print(f"{key:9} {p.name:8} {'connected' + plan if s['signed_in'] else 'not connected'}")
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
                code = input("Paste the code from that page: ")
                if not attempt.state["wants_code"]:      # the sign-in ended in the meantime; the next round says why
                    break
                try:
                    attempt.answer(code)
                except ValueError as error:
                    print(error)
        time.sleep(.2)


def opened(a):
    from . import web
    web.serve(a.address, a.port, not a.no_browser)


def disconnect(a):
    p = accounts.PROVIDERS[a.account]
    if p.status(fresh=True)["signed_in"]:
        if input(f"This signs {p.program} out for everything on this computer that uses it, not only this app. Go on? [y/N] ").strip().lower() not in ("y", "yes"):
            raise SystemExit("Nothing was changed.")
        p.sign_out()
    print(f"{p.name} is not connected.")


def main(words=None):
    for out in (sys.stdout, sys.stderr):        # an old Windows terminal can't show every letter; that must not end a run
        if hasattr(out, "reconfigure"):
            out.reconfigure(errors="replace")
    top = argparse.ArgumentParser(prog="local-decider", description=__doc__)
    sub = top.add_subparsers(dest="command")

    def running(p):
        p.add_argument("--ollama", help="Ollama's address, if it isn't on this machine")
        p.add_argument("--no-restore", action="store_true", help="don't reload the models that were pinned in Ollama before")
        p.add_argument("--no-questions", action="store_true", help="don't ask anything; the teacher guesses what you mean")

    p = sub.add_parser("open", help="open the app in your browser (also what happens without a command)")
    p.add_argument("--port", type=int, default=0, help="default: 4870, or the next free one")
    p.add_argument("--address", default="127.0.0.1", help="who can reach it. Default: only this computer")
    p.add_argument("--no-browser", action="store_true", help="only show the address")
    p.set_defaults(run=opened)
    p = sub.add_parser("work")      # started by the browser app: one run in the background
    p.add_argument("name")
    p.add_argument("what", choices=["questions", "train"])
    p.set_defaults(run=lambda a: jobs.work(a.name, a.what))
    p = sub.add_parser("make", help="make a decision model from one sentence")
    p.add_argument("sentence")
    p.add_argument("--mode", choices=MODES, default="fast", help="fast: a few minutes, with one set of 900 examples for practice and exam in turns; quick: separate sets, 300 practice examples; full: 1,200")
    p.add_argument("--examples", type=enough, help="how many practice examples. In fast mode 450 instead of 900 takes about half the time and costs about 1 to 2 points of accuracy")
    p.add_argument("--name", help="project name (default: from the sentence)")
    p.add_argument("--teacher", help="the model that writes and labels the examples: one in Ollama, or an account such as claude:sonnet")
    p.add_argument("--lead", help="a stronger model that asks the questions, plans and checks the teacher's work (default: the teacher)")
    p.add_argument("--size", choices=engine.SIZES, help="large: more accurate. base: about four times faster without a graphics card. Default: large if this machine's graphics card can train it")
    p.add_argument("--no-search", action="store_true", help="don't look for real examples in public datasets; the teacher writes everything")
    p.add_argument("--seed", type=int, help="default: 1")
    p.add_argument("--always-train", action="store_true", help="train even if the untrained model is already good enough (fast mode always trains)")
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
    words = sys.argv[1:] if words is None else words
    a = top.parse_args(words or ["open"])
    try:
        a.run(a)
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Everything so far is saved.") from None
    except accounts.TeacherError as error:
        raise SystemExit(str(error)) from None
    except engine.EngineError as error:
        raise SystemExit(f"The engine failed: {error}") from None

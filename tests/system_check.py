"""Slower checks of the parts that the ordinary tests replace with stand-ins, for a machine that nobody uses (see .github/workflows/system.yml):
    python tests/system_check.py engine       install the engine, train the small model on the processor, stop, continue, decide
    python tests/system_check.py programs     install the providers' programs and get as far as their sign-in page. No account is used.
Both install things. Set LOCAL_DECIDER_HOME for the first one; don't run the second one on your own computer."""
import json, os, subprocess, sys, tempfile, time      # noqa: E401
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.stdout.reconfigure(errors="replace")
from local_decider import accounts, engine, machine      # noqa: E402
from local_decider.store import home                      # noqa: E402

TEXTS = {"billing": ["I was charged twice.", "Refund please", "The invoice is wrong"], "delivery": ["Where is my parcel?", "It should have been here on Monday.", "The courier never came"],
         "returns": ["I want to send these shoes back.", "How do I return this?", "Wrong size, can I exchange it?"]}
ASK = {"ask": "What is it about?", "options": {"billing": "money", "delivery": "parcels", "returns": None}}


def alive(pid):
    if sys.platform == "win32":
        return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
    return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()[:1] not in ("", "Z")


def check_engine():
    print(json.dumps(machine.look(str(home())))); print(machine.judge(machine.look(str(home()))))
    start = time.time(); engine.setup(); print(f"installed in {time.time() - start:.0f} s")
    here = Path(tempfile.mkdtemp(prefix="with space ")); data, out, log = here / "rows.jsonl", here / "trained", here / "engine.log"
    rows = [{"text": t, "questions": {"q": {**ASK, "answer": a}}} for a, some in TEXTS.items() for t in some] * 5
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    steps, saved = [], out.with_name("trained.part") / "stopped.pt"

    def train(until=None):
        def step(n, of):
            steps.append((n, time.time()))
            if n == until:
                raise KeyboardInterrupt
        engine.train(data, out, None, 0, "base", 2, 1, log, print, step)
    try:
        train(4)
        raise AssertionError("it wasn't stopped")
    except KeyboardInterrupt:
        assert saved.exists(), log.read_text(encoding="utf-8")[-2000:]
    # the program that started it is killed: the training must end too, and save
    child = subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(ROOT)!r}); from local_decider import engine; from pathlib import Path\n"
                              f"def step(n, of): print(n, engine.BUSY[0].pid, flush=True)\nengine.train(Path({str(data)!r}), Path({str(out)!r}), None, 0, 'base', 2, 1, Path({str(log)!r}), lambda x: None, step)"], stdout=subprocess.PIPE, text=True)
    n, pid = map(int, child.stdout.readline().split())
    assert n >= 5, n
    before = saved.stat().st_mtime; child.kill(); until = time.time() + 60
    while alive(pid) and time.time() < until:
        time.sleep(.5)
    assert not alive(pid) and saved.stat().st_mtime > before, "the training went on alone, or didn't save"
    del steps[:]; train()
    assert steps[0][0] > n, steps[0]
    print(f"{(steps[-1][1] - steps[0][1]) / (len(steps) - 1):.2f} s a step of short texts;", (out / "decider.json").read_text())
    decider = engine.Decider(out, None, log); start = time.time()
    for a, some in TEXTS.items():
        got = decider.ask({"text": some[0] + " äöü 漢字", "questions": {"q": ASK}})
        scores = got["scores"]["q"]; print(a, scores, f"{got['ms']} ms"); assert max(scores, key=scores.get) == a
    decider.close(); print(f"decided in {time.time() - start:.1f} s")


def check_programs():
    for p in accounts.PROVIDERS.values():
        start = time.time(); p.add_program(print); print(p.path(), p.status(fresh=True), f"{time.time() - start:.0f} s")
        assert p.path() and not p.status()["signed_in"]
        for here in (True, False):
            attempt = accounts.SignIn(p, here); until = time.time() + 90
            while attempt.state["phase"] == "starting" and time.time() < until:
                time.sleep(.2)
            state = attempt.state; print(p.name, "same computer" if here else "elsewhere", {**state, "url": (state["url"] or "")[:60], "code": bool(state["code"])}, f"{time.time() - start:.0f} s", flush=True)
            assert state["phase"] == "waiting" and list(accounts._links(state["url"], p.hosts)), state
            attempt.stop(); attempt.thread.join(10); assert not attempt.process or attempt.process.poll() is not None


if __name__ == "__main__":
    {"engine": check_engine, "programs": check_programs}[sys.argv[1]]()
    print("all good")

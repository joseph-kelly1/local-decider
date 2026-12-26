"""Runs in the background for the browser app. Each is a process of its own, so closing the page or the app doesn't stop it.

job.json in the project folder says what should be happening: {"want": "questions", "train" or null, "problem": what went wrong, "pid" and
"started": the process that does it}"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import engine, system
from .engine import EngineError
from .run import Run, projects_dir
from .store import home, read_json, write_json
from .teacher import TeacherError

_children = {}


def running(folder):
    """Is a process working on this project, whoever started it?"""
    child = _children.get(folder.name)
    return bool(child and child.poll() is None) or locked(folder)


def locked(folder, name=".lock"):
    try:
        with open(folder / name) as f:
            return not system.lock(f)
    except FileNotFoundError:
        return False


def begin(folder, what):
    write_json(folder / "job.json", {"want": what, "problem": None, "started": what == "train"})
    with open(folder / "job.log", "a", encoding="utf-8") as log:
        _children[folder.name] = subprocess.Popen([sys.executable, "-m", "local_decider", "work", folder.name, what], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                                  cwd=home(), **system.alone(), env={**os.environ, **system.utf8(), "PYTHONPATH": os.pathsep.join(filter(None, [str(Path(__file__).parents[1]), os.environ.get("PYTHONPATH")]))})


def stop(folder, wait=90):
    """Pause. The run saves where it is and gives the graphics card back."""
    until = time.time() + wait
    while True:
        job = read_json(folder / "job.json", {})
        if job.get("want"):         # looked at each time, because one that was only just starting writes it once more
            write_json(folder / "job.json", {**job, "want": None})
            if job.get("pid") and running(folder):
                system.interrupt(job["pid"])
        if not running(folder) or time.time() > until:
            break
        time.sleep(.2)
    return not running(folder)


def carry_on():
    """After this app or the computer was restarted: continue what was going on."""
    def stopped(path):
        job = read_json(path, {})
        return bool(job.get("want") and not job.get("problem") and not running(path.parent))
    going = []
    for path in sorted(projects_dir().glob("*/job.json")):
        if stopped(path):
            begin(path.parent, read_json(path)["want"])
        else:
            going.append(path)

    def look_again():       # one that was just killed can seem to run for a moment longer
        for _ in range(20):
            time.sleep(1)
            for path in [p for p in going if p.exists() and stopped(p)]:
                going.remove(path)
                begin(path.parent, read_json(path)["want"])
    if going:
        threading.Thread(target=look_again, daemon=True).start()


def note(folder, **new):
    """Say how this process ended, unless another one has been asked for since."""
    job = read_json(folder / "job.json", {})
    if job.get("pid") == os.getpid():
        write_json(folder / "job.json", {**job, **new})


def work(name, what):
    """The background process itself."""
    folder = projects_dir() / name
    job = {"want": what, "problem": None, "started": what == "train", "pid": os.getpid()}
    if read_json(folder / "job.json", job).get("want") is None:     # paused before it had even begun
        return
    write_json(folder / "job.json", job)
    over, turn = [], open(home() / "training.lock", "w")
    system.stop_when(lambda: not over and read_json(folder / "job.json", {}).get("want") is None, lambda: engine.BUSY)
    try:
        if what == "train":     # one at a time: two would fight over the same memory
            system.lock(turn, wait=True)
        while True:     # the one that thought of the questions may still be cleaning up
            try:
                run = Run(folder)
                break
            except SystemExit as error:
                if "already running" not in str(error):
                    raise
                time.sleep(.5)
        if what == "questions":
            run.only_questions()
        else:
            drafts = read_json(folder / "drafts.json", [])
            if drafts and "plan" not in run.p.state["done"]:
                run.p.state["answers"] = [d for d in drafts if d]
                run.p.save()
            run.go()
        over.append(1)
        note(folder, want=None)
    except KeyboardInterrupt:
        pass        # paused: job.json already says that nothing is wanted
    except (SystemExit, EngineError, TeacherError) as error:
        note(folder, problem=str(error)[:600])
        raise
    except BaseException as error:
        note(folder, problem=f"Something unexpected went wrong ({type(error).__name__}: {str(error)[:300]}). Everything so far is saved.")
        raise
    finally:
        turn.close()

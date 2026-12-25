"""Runs in the background for the browser app. Each is a process of its own, so closing the page or the app doesn't stop it.

job.json in the project folder says what should be happening: {"want": "questions", "train" or null, "problem": what went wrong}"""
import fcntl
import os
import signal
import subprocess
import sys
import time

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
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def begin(folder, what):
    write_json(folder / "job.json", {"want": what, "problem": None, "started": what == "train"})
    with open(folder / "job.log", "a", encoding="utf-8") as log:
        _children[folder.name] = subprocess.Popen([sys.executable, "-m", "local_decider", "work", folder.name, what], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                                  start_new_session=True, cwd=home(), env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)})


def stop(folder, wait=90):
    """Pause. The run saves where it is and gives the graphics card back."""
    job = read_json(folder / "job.json", {})
    write_json(folder / "job.json", {**job, "want": None})
    if job.get("pid") and running(folder):
        try:
            os.killpg(job["pid"], signal.SIGINT)
        except (ProcessLookupError, PermissionError):
            pass
    until = time.time() + wait
    while running(folder) and time.time() < until:
        time.sleep(.2)
    return not running(folder)


def carry_on():
    """After this app or the computer was restarted: continue what was going on."""
    for path in sorted(projects_dir().glob("*/job.json")):
        job = read_json(path, {})
        if job.get("want") and not job.get("problem") and not running(path.parent):
            begin(path.parent, job["want"])


def work(name, what):
    """The background process itself."""
    folder = projects_dir() / name
    job = {"want": what, "problem": None, "started": what == "train", "pid": os.getpid()}
    write_json(folder / "job.json", job)
    turn = open(home() / "training.lock", "w")
    try:
        if what == "train":     # one at a time: two would fight over the same memory
            fcntl.flock(turn, fcntl.LOCK_EX)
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
        write_json(folder / "job.json", {**job, "want": None})
    except KeyboardInterrupt:
        pass        # paused: job.json already says that nothing is wanted
    except (SystemExit, EngineError, TeacherError) as error:
        write_json(folder / "job.json", {**job, "problem": str(error)[:600]})
        raise
    except BaseException as error:
        write_json(folder / "job.json", {**job, "problem": f"Something unexpected went wrong ({type(error).__name__}: {str(error)[:300]}). Everything so far is saved."})
        raise
    finally:
        turn.close()

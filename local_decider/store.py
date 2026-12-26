"""A project folder that survives being stopped at any moment."""
import json
import os
import re
import threading
import time
from pathlib import Path

from . import system


def home():
    base = os.environ.get("LOCAL_DECIDER_HOME")
    if base:
        return Path(base).expanduser()
    if system.WINDOWS and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"], "local-decider")
    return Path.home() / ".local" / "share" / "local-decider"


def write_text(path, text):
    """Write to a side file and rename, so a reader never sees half a file. The app and a run may save the same file at once, so each has its own side file."""
    path = Path(path)
    side = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.part")
    try:
        side.write_text(text, encoding="utf-8")
        system.patiently(lambda: os.replace(side, path))
    except BaseException:
        side.unlink(missing_ok=True)
        raise


def write_json(path, value):
    write_text(path, json.dumps(value, indent=1, ensure_ascii=False))


def read_json(path, default=None):
    path = Path(path)
    return json.loads(system.patiently(lambda: path.read_text(encoding="utf-8"))) if path.exists() else default


def append_line(path, value):
    """One finished batch per line. A kill can only damage the last line, which read_lines drops."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_lines(path):
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    rows, good = [], 0
    for line in raw.splitlines(keepends=True):
        try:
            if not line.endswith(b"\n"):
                raise ValueError("unfinished line")
            rows.append(json.loads(line))
        except ValueError:
            break
        good += len(line)
    if good < len(raw):   # cut the damaged tail off, or the next append would join onto it
        with open(path, "r+b") as f:
            f.truncate(good)
    return rows


def write_jsonl(path, rows):
    write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def slug(text, limit=40):
    words = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return words[:limit].rstrip("-") or "decider"


class Project:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.state = read_json(self.dir / "run.json")
        self.now, self.part, self._told = {}, 0.0, 0.0

    def path(self, name):
        return self.dir / name

    def save(self):
        write_json(self.dir / "run.json", self.state)

    def done(self, step):
        return step in self.state["done"]

    def finish(self, step, seconds, **info):
        self.state["done"][step] = {"seconds": round(seconds, 1), **info}
        self.save()

    # how far the current step is, for whoever is watching: {"step", "earlier" seconds, "began", "at", "part" done, "from", "what", "done", "of"}

    def begin(self, step):
        before = read_json(self.dir / "progress.json", {})
        earlier = before["earlier"] + before["at"] - before["began"] if before.get("step") == step else 0
        self.now, self.part = {"step": step, "earlier": earlier, "began": time.time(), "at": time.time(), "part": 0, "from": None}, 0.0
        write_json(self.dir / "progress.json", self.now)

    def tell(self, part, what="", done=None, of=None):
        """`part`: how much of the step is done, 0 to 1. Written at most once a second."""
        self.part = max(self.part, min(1, part))
        if not self.now:
            return
        if self.now["from"] is None:      # a continued step starts further on; what it did before says nothing about the speed now
            self.now["from"] = self.part
        self.now.update(part=round(self.part, 4), what=what, done=done, of=of, at=time.time())
        if time.time() - self._told > 1:
            self._told = time.time()
            write_json(self.dir / "progress.json", self.now)

    def spent(self):
        return self.now["earlier"] + time.time() - self.now["began"]

    def log(self, message):
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        with open(self.dir / "run.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def lock(self):
        """Refuse to run the same project twice at once. The lock goes away with the process."""
        self._lock = open(self.dir / ".lock", "w")
        if not system.lock(self._lock):
            self._lock.close()
            raise SystemExit(f"{self.dir.name} is already running.")

    def unlock(self):
        self._lock.close()

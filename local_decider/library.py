"""A collection of 3 million questions that people typed into a search engine (GooAQ), kept on this computer. For a special subject there
is hardly ever a dataset of its own, but this one has questions on nearly everything, and searching it here tells nobody what is searched for.

As a program of its own it makes the collection:  uv run --with pyarrow python library.py <file>"""
import re
import sqlite3
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

ID, LICENCE = "allenai/gooaq", "apache-2.0"
FILES = [f"https://huggingface.co/datasets/sentence-transformers/gooaq/resolve/b089f728748a068b7bc5234e5bcf5b25e3c8279c/pair/train-0000{i}-of-00002.parquet" for i in (0, 1)]
READER = "pyarrow==22.0.0"
LONGEST_WAIT = 900      # seconds for the download
ONCE = threading.Lock()


def place():
    from .store import home
    return home() / "library" / "questions.db"


def get(log):
    """Download and prepare it, once. False if that can't be done; a run can do without."""
    from . import engine
    with ONCE:
        if place().exists():
            return True
        uv = engine.find_uv()
        if not uv:
            return False
        log("  getting a collection of 3 million questions to look for examples in (once; downloads 0.6 GB, keeps 0.3 GB)")
        place().parent.mkdir(parents=True, exist_ok=True)
        try:
            done = subprocess.run([uv, "run", "-q", "--no-project", "--python", "3.12", "--with", READER, "python", __file__, str(place())], capture_output=True, text=True, timeout=LONGEST_WAIT)
        except (OSError, subprocess.SubprocessError) as error:
            log(f"  couldn't get it ({type(error).__name__})")
            return False
        if done.returncode:
            log(f"  couldn't get it ({(done.stderr.strip().splitlines() or ['?'])[-1][:200]})")
        return place().exists()


def search(lists, most):
    """What the searches find, the best of each first: [text]. lists: [[search]], one list for every answer."""
    out, rows = {}, []
    try:
        db = sqlite3.connect(f"{place().resolve().as_uri()}?mode=ro", uri=True)
        try:
            for turn in range(max(map(len, lists), default=0)):
                for some in lists:
                    words = re.findall(r"\w+", some[turn]) if turn < len(some) else []
                    if words:
                        rows.append([r[0] for r in db.execute("select q from questions where questions match ? order by rank limit ?", (" ".join(f'"{w}"' for w in words), most))])
        finally:
            db.close()
    except sqlite3.Error:       # a Python without full-text search, or a damaged file
        return []
    for at in range(most):
        for found in rows:
            if at < len(found):
                out.setdefault(" ".join(found[at].lower().split()), found[at])
    return list(out.values())


def build(target):
    import os
    import tempfile

    import pyarrow.parquet as parquet
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        new = Path(folder, "new.db")
        db = sqlite3.connect(new)
        db.execute("create virtual table questions using fts5(q, tokenize='porter')")
        for i, url in enumerate(FILES):
            path = Path(folder, f"{i}.parquet")
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "local-decider"}), timeout=60) as reply, open(path, "wb") as f:
                while part := reply.read(1 << 20):
                    f.write(part)
            with parquet.ParquetFile(path) as file:
                for batch in file.iter_batches(50_000, columns=["question"]):
                    db.executemany("insert into questions values (?)", ((q,) for q in batch["question"].to_pylist() if q))
            path.unlink()
        db.commit()
        db.close()
        os.replace(new, target)


if __name__ == "__main__":
    build(Path(sys.argv[1]))

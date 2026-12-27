"""The open collection of search questions (GooAQ) as a local index: data/goo/index.db. uv run --with pyarrow python goo.py"""
import sqlite3, re
from pathlib import Path
F = Path(__file__).resolve().parent / "data/goo"
def find(db, words, most):
    q = " ".join(f'"{w}"' for w in re.findall(r"\w+", words)); return [r[0] for r in db.execute("select q from t where t match ? order by rank limit ?", (q, most))] if q else []
if __name__ == "__main__":
    import pyarrow.parquet as pq
    db = sqlite3.connect(F / "index.db"); db.execute("create virtual table t using fts5(q, tokenize='porter')"); seen = 0
    for i in (0, 1):
        q = pq.read_table(F / f"{i}.parquet", columns=["question"])["question"].to_pylist(); seen += len(q); db.executemany("insert into t values(?)", ((x,) for x in q))
    db.commit(); print(seen); 
    for w in ("sicilian defense", "terraria boss", "deadlift form", "creeper"): print(w, find(db, w, 5))

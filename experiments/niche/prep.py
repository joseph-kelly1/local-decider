"""Variants of the practice examples of the baseline runs -> data/try/. python3 prep.py"""
import json, os, random, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parents[1]), str(HERE)]; os.environ["LOCAL_DECIDER_HOME"] = str(HERE / "data/home")
from local_decider import examples, teacher
from local_decider.store import read_json, read_lines, write_json, write_jsonl
from tasks import WORK
from run import matched
T = teacher.Ollama("gemma4:26b-a4b-it-qat"); T.at_once = 8; OUT = HERE / "data/try"; OUT.mkdir(exist_ok=True)
def rec(task, rows): return [examples.record(task, r["text"], r["answers"]) for r in rows]
def terms(task, q, o):
    p = f"""Task: "{task['sentence']}"\nOne input is: {task['input_is']}. The possible answers: {', '.join(x['name'] for x in q['options'])}.
List 60 different words, names or short phrases that people write in such inputs and that point to the answer "{o['name']}" and to none of the other answers. The specific vocabulary of this subject, which only somebody who knows it well would list: names of things, people, places, moves, tools, abbreviations, slang. The most common ones first.\nWrite one per line, with its number and nothing else."""
    got = examples.numbered(T.plain(p, 700, 5, .6)); return list(dict.fromkeys(re.sub(r"\s*\(.*?\)|[*`\"]", "", x).strip() for x in got.values()))
if __name__ == "__main__":
    def one(name):
        P = HERE / "data/home/projects" / f"{name}-base-1"; task = read_json(P / "task.json"); q = task["questions"][0]; more = HERE / f"data/more/{name}.jsonl"
        g = OUT / f"{name}.terms.json"
        if not g.exists(): write_json(g, {o["name"]: terms(task, q, o) for o in q["options"]})
        g = read_json(g); print(name, {k: (len(v), v[:6]) for k, v in g.items()}, flush=True)
        if more.exists():
            rows = read_lines(more)[:600]; same = matched([o["name"] for o in q["options"]], sorted({r["label"] for r in rows}))
            said = examples.label_all(T, {**task, "questions": [q]}, [r["text"] for r in rows], OUT / f"{name}.more.votes", 5, lambda m: None, 1)
            write_jsonl(OUT / f"{name}.human.jsonl", rec(task, [{"text": r["text"], "answers": {q["id"]: same[r["label"]]}} for r in rows][:450]))
            write_jsonl(OUT / f"{name}.real.jsonl", rec(task, [{"text": r["text"], "answers": {q["id"]: v[q["id"]][0]}} for r, v in zip(rows, said)][:450]))
        for many in (12,):      # the subject's own words behind each meaning
            t2 = json.loads(json.dumps(task))
            for o in t2["questions"][0]["options"]: o["meaning"] = o["meaning"].rstrip(".") + ". Typical words: " + ", ".join(g[o["name"]][:many]) + "."
            write_jsonl(OUT / f"{name}.words{many}.jsonl", rec(t2, read_lines(P / "practice.rows.jsonl"))); ex = read_lines(P / "people.jsonl"); ans = [r["questions"][q["id"]]["answer"] for r in ex]
            write_jsonl(OUT / f"{name}.words{many}.exam.jsonl", rec(t2, [{"text": r["text"], "answers": {q["id"]: a}} for r, a in zip(ex, ans)]))
    with ThreadPoolExecutor(3) as ex: list(ex.map(one, WORK))

"""Other questions from the same sites as the exam, with people's topics -> data/more/<task>.jsonl. Only to measure the best case, never for the app."""
import json, random, sys
from pathlib import Path
import get as g
from tasks import WORK
D = g.D / "more"; D.mkdir(exist_ok=True)
for name, (site, part, _, tags) in WORK.items():
    if site == "hf" or (D / f"{name}.jsonl").exists(): continue
    exam = {json.loads(l)["text"] for l in open(g.D / f"{name}.jsonl")}; rows = []
    for label, tag in tags.items():
        x = g.ask(site=site, tagged=tag, nottagged=";".join(t for t in tags.values() if t != tag), pagesize=100, page=3, order="desc", sort="creation", filter="withbody")
        if len(x["items"]) < 60: x = g.ask(site=site, tagged=tag, nottagged=";".join(t for t in tags.values() if t != tag), pagesize=100, page=1, order="desc", sort="creation", filter="withbody")
        for i in (i for i in x["items"] if g.one(i, tags)):
            t = g.html.unescape(i["title"]); t = f"{t}\n{g.plain(i['body'])}" if part == "body" else t
            if 12 <= len(t) <= 1500 and t not in exam: rows.append({"text": t, "label": label})
    random.Random(name).shuffle(rows); (D / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)); print(name, len(rows), x["quota_remaining"], flush=True)

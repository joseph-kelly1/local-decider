"""Downloads the questions (CC BY-SA, Stack Exchange) -> data/<task>.jsonl with {"text", "label", "link"}. python3 get.py"""
import gzip, html, json, random, re, time, urllib.parse, urllib.request
from pathlib import Path
from tasks import WORK, KEPT
D = Path(__file__).parent / "data"
def ask(**q):
    with urllib.request.urlopen("https://api.stackexchange.com/2.3/questions?" + urllib.parse.urlencode(q), timeout=30) as r: b = r.read(); x = json.loads(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)
    time.sleep(max(.3, x.get("backoff", 0))); return x
SITES = {t[0] for t in {**WORK, **KEPT}.values()} - {"hf"}
def one(i, tags): return len(set(i["tags"]) & set(tags.values())) == 1      # "nottagged" lets questions through that have two of our topics, so two right answers
def plain(t): return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<(pre|blockquote).*?</\1>", " ", t, flags=re.S))).split())
if __name__ == "__main__":
    for name, (site, part, _, tags) in {**WORK, **KEPT}.items():
        out = D / f"{name}.jsonl"
        if out.exists() or site not in SITES: continue
        rows, R = [], random.Random(name)
        for label, tag in tags.items():
            got = []
            for page in (1, 2):
                x = ask(site=site, tagged=tag, nottagged=";".join(t for t in tags.values() if t != tag), pagesize=100, page=page, order="desc", sort="creation", filter="withbody"); got += x["items"]
                if not x["has_more"]: break
            some = {}
            for i in (i for i in got if one(i, tags)):
                t = html.unescape(i["title"]); body = plain(i["body"])
                if part == "body": t = f"{t}\n{body}"
                if 12 <= len(t) <= 1500: some[t] = {"text": t, "label": label, "link": i["link"]}
            some = list(some.values()); R.shuffle(some); rows += some[:50]; print(name, label, len(some), "left", x["quota_remaining"], flush=True)
        R.shuffle(rows); out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    # two sets from Hugging Face: what happened is in the match record, and a Steam reviewer says yes or no with a click
    def page(dataset, offset, config="default", split="train"):
        with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": 100}), timeout=60) as r: return json.loads(r.read())
    def save(name, rows, each):
        R, out, seen = random.Random(name), [], set(); rows = [r for r in rows if not (r["text"] in seen or seen.add(r["text"]))]; R.shuffle(rows)
        for l in sorted({r["label"] for r in rows}): out += [r for r in rows if r["label"] == l][:each]; print(name, l, sum(r["label"] == l for r in rows))
        R.shuffle(out); (D / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    if not (D / "cricket.jsonl").exists():
        KIND, rows = {"no run": "no run", "run": "run", "four": "four", "six": "six", "out": "wicket"}, []
        n = page("VinitT/Cricket-Commentary", 0)["num_rows_total"]
        for o in random.Random(1).sample(range(0, n - 100), 40):
            for r in page("VinitT/Cricket-Commentary", o)["rows"]:
                m = re.search(r"play type description is (.*?) batting team", r["row"]["input"]); t = plain(r["row"]["output"])
                if m and m[1] in KIND and len(t) > 15: rows.append({"text": t, "label": KIND[m[1]]})
        save("cricket", rows, 60)
    if not (D / "steam.jsonl").exists() or not (D / "steam.jsonl").stat().st_size:      # uv run --with pyarrow get.py
        import io, pyarrow.parquet as pq
        with urllib.request.urlopen("https://huggingface.co/datasets/SebastianHops/steam-reviews-english/resolve/main/part.100.parquet", timeout=100) as r: t = pq.read_table(io.BytesIO(r.read()), columns=["game", "review", "voted_up"]).to_pylist()
        save("steam", [{"text": x, "label": "yes" if r["voted_up"] else "no", "game": r["game"]} for r in t if 25 <= len(x := plain(r["review"] or "")) <= 1500 and x.isascii()], 150)

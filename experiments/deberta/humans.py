"""Fresh sets labelled by people, never used while anything here was being developed. They only check finished models.
Downloads go in data/fresh (links in the README). Each output line is {"text", "label"}, plus "options" for stories."""
import csv, html, io, json, random, zipfile
from pathlib import Path
D = Path(__file__).parent / "data/fresh"; R = random.Random(0); csv.field_size_limit(10**9)
def table(path): z = zipfile.ZipFile(path); return [r for n in z.namelist() if n.endswith(".csv") and "MACOSX" not in n for r in csv.DictReader(io.TextIOWrapper(z.open(n), "utf-8-sig"))]
def clean(t): return " ".join(html.unescape(t).replace("\ufeff", "").split())
def save(name, rows):
    R.shuffle(rows); (D / f"human_{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)); words = sorted(len(r["text"].split()) for r in rows)
    print(name, len(rows), "words: middle", words[len(words) // 2], "longest", words[-1])
def pick(rows, each):
    rows = sorted(set(rows)); R.shuffle(rows); return [{"text": t, "label": l} for name in sorted({l for _, l in rows}) for t, l in [r for r in rows if r[1] == name][:each]]

# US government complaint archive, July and August 2025 (public domain, CC0): people wrote the complaint and chose what it is about themselves
NAMES = {"Credit card": "credit card", "Credit reporting or other personal consumer reports": "credit report", "Debt collection": "debt collection", "Checking or savings account": "bank account", "Mortgage": "mortgage",
         "Money transfer, virtual currency, or money service": "money transfer", "Vehicle loan or lease": "car loan", "Payday loan, title loan, personal loan, or advance loan": "personal loan", "Student loan": "student loan"}
save("complaints", pick([(clean(r["Consumer complaint narrative"]), NAMES[r["Product"]]) for r in table(D / "cfpb/2025.zip") if r["Product"] in NAMES and len(r["Consumer complaint narrative"].split()) > 5], 67))
# YouTube Spam Collection (UCI, CC BY 4.0)
save("comments", pick([(clean(r["CONTENT"]), "yes" if r["CLASS"] == "1" else "no") for r in table(D / "yt/yt.zip")], 300))
# Stanford Politeness Corpus, Stack Exchange half (CC BY 4.0): the label is people's average score
z = zipfile.ZipFile(D / "polite/stack.zip"); rows = [json.loads(l) for l in z.open("stack-exchange-politeness-corpus/utterances.jsonl")]
rows = sorted({(clean(r["text"]), r["meta"]["Normalized Score"]) for r in rows}); R.shuffle(rows); save("politeness", [{"text": t, "label": l} for t, l in rows[:600]])
# Cosmos QA (CC BY 4.0): 600 questions that M2 did not use, about other stories
used = {json.loads(l)["text"].split("\n\nQuestion: ")[0] for l in open(D.parents[2] / "m2/data/human_cosmos.jsonl")}
rows = [r for r in csv.DictReader(open(D.parents[2] / "m2/data/cosmos.csv", encoding="utf-8")) if " ".join(r["context"].split()) not in {" ".join(u.split()) for u in used}] if used else []
out = [{"text": f"{r['context']}\n\nQuestion: {r['question']}", "options": [r[f"answer{i}"] for i in range(4)], "label": r[f"answer{r['label']}"]} for r in rows]
R.shuffle(out); save("stories", [r for r in out if len(set(r["options"])) == 4][:600])
# TREC question classification (Li and Roth, 2002): what kind of answer does a question want?
KIND = {"HUM": "person", "LOC": "place", "NUM": "number", "DESC": "description", "ABBR": "abbreviation", "ENTY": "thing"}
def joined(t):       # the archive has a space before every sign
    for a, b in ((" ?", "?"), (" ,", ","), (" .", "."), (" '", "'"), ("`` ", '"'), (" ''", '"')): t = t.replace(a, b)
    return t.strip()
rows = [l.split(" ", 1) for l in open(D / "trec/train_5500.label", encoding="latin-1")]
save("asks", pick([(joined(clean(t)), KIND[k.split(":")[0]]) for k, t in rows], 100))

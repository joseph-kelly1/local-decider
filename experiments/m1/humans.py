"""Prepare human-labelled sets that Kev's model card doesn't list as training data. They are only ever used to check
finished models. Downloads (see README) go in data/. Each output line is {"text", "label"}."""
import csv, io, json, random, sys, tarfile, zipfile
from pathlib import Path
D = Path(__file__).parent / "data"
R = random.Random(0)

def save(name, rows):
    R.shuffle(rows)
    (D / f"human_{name}.jsonl").write_text("".join(json.dumps({"text": t, "label": l}, ensure_ascii=False) + "\n" for t, l in rows))
    print(name, len(rows), {l: sum(x == l for _, x in rows) for l in sorted({x for _, x in rows}, key=str)} if name != "formality" else "")

# SMS Spam Collection (UCI, CC BY 4.0): 400 of each, after removing repeats
rows = zipfile.ZipFile(D / "sms.zip").read("SMSSpamCollection").decode("utf-8").splitlines()
rows = sorted({(l.split("\t", 1)[1], "yes" if l.startswith("spam") else "no") for l in rows}); R.shuffle(rows)
save("spam", [r for r in rows if r[1] == "yes"][:400] + [r for r in rows if r[1] == "no"][:400])

# MASSIVE en-US test split (CC BY 4.0): ten of its eighteen scenarios, at most 90 of each
NAMES = {"alarm": "alarms", "calendar": "calendar", "email": "email", "lists": "lists", "music": "music", "news": "news", "iot": "smart home", "takeaway": "takeaway", "transport": "transport", "weather": "weather"}
rows = [json.loads(l) for l in tarfile.open(D / "massive.tar.gz").extractfile("1.0/data/en-US.jsonl")]
rows = sorted({(r["utt"], NAMES[r["scenario"]]) for r in rows if r["partition"] == "test" and r["scenario"] in NAMES}); R.shuffle(rows)
save("commands", [r for n in NAMES.values() for r in [x for x in rows if x[1] == n][:90]])

# Pavlick & Tetreault formality (CC BY 3.0): the label is people's average score, from -3 (informal) to 3 (formal)
rows = list(csv.DictReader(io.StringIO((D / "formality.csv").read_text())))
key = next(k for k in rows[0] if "score" in k.lower() or "formality" in k.lower())
rows = sorted({(r[next(k for k in r if k.lower() in ("text", "sentence"))], float(r[key])) for r in rows}); R.shuffle(rows)
save("formality", rows[:600])

# M0's exam (CLINC150, CC BY 3.0): 900 bank messages, 30 options
bank = Path(__file__).parents[1] / "m0" / "data" / "exam.json"
if bank.exists(): save("bank", [tuple(r) for r in json.loads(bank.read_text())])

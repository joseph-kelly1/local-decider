"""How fast does the server read? 48 requests of about 1,000 tokens that start alike, with a short answer. As in labelling.
    python3 read.py <teacher> <slots> <name> <settings of llama-server ...>"""
import json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
import llama
from pathlib import Path
sys.path.insert(0, str(llama.HERE.parents[1]))
from local_decider.store import read_lines
texts = [r["text"] for r in read_lines(llama.HERE.parent / "deberta/data/fresh/human_complaints.jsonl")]; rng = random.Random(3)
model, n, name, more = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
def prompt(i): return "Label each text with a letter: A bank, B loan, C card, D report, E debt.\n" + "\n".join(f"[{k}] {t[:400]}" for k, t in enumerate(rng.sample(texts, 10), 1)) + "\n\nWrite ten lines with number and letter, like: 1 B"
try:
    llama.start(model, n, more, gpus=os.environ.get("CARDS", "all")); llama.ask("hi", n_predict=2); P = [prompt(i) for i in range(48)]; t = time.time()
    with ThreadPoolExecutor(n) as p: got = list(p.map(lambda i: llama.ask(P[i], seed=i, n_predict=45, temperature=.1), range(48)))
    s = time.time() - t; r = sum(g["tokens_evaluated"] for g in got); print(json.dumps({"teacher": model, "slots": n, "name": name, "read_s": round(r / s), "read": r, "wrote": sum(g["tokens_predicted"] for g in got), "seconds": round(s, 1)}), flush=True)
finally: llama.sh("docker", "rm", "-f", llama.NAME)

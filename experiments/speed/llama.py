"""The program under Ollama, started directly with other settings: how fast can it write when many requests come at once?
    python3 llama.py <teacher in Ollama> <requests at once> <name> <settings of llama-server ...>       results: data/llama.jsonl"""
import json, os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent; NAME = "llama-bench"
model, n, name, more = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
def sh(*a): return subprocess.run(a, capture_output=True, text=True).stdout.strip()
def start(model, slots, more, gpus="all", port=11501, name=NAME, context=4096):
    look = json.loads(sh("docker", "inspect", "ollama"))[0]; models = next(m["Source"] for m in look["Mounts"] if m["Destination"].endswith("/models")); sh("docker", "rm", "-f", name)
    path = next(l.split()[1] for l in sh("docker", "exec", "ollama", "ollama", "show", "--modelfile", model).splitlines() if l.startswith("FROM /"))
    subprocess.run(["docker", "run", "-d", "--name", name, "--gpus", gpus, "-p", f"127.0.0.1:{port}:8080", "-v", f"{models}:/root/.ollama/models:ro", "-e", "LD_LIBRARY_PATH=/usr/lib/ollama:/usr/lib/ollama/cuda_v12", "-e", "GGML_BACKEND_PATH=/usr/lib/ollama/cuda_v12/libggml-cuda.so", "--entrypoint", "/usr/lib/ollama/llama-server", look["Image"],
        "--model", path, "--host", "0.0.0.0", "--port", "8080", "--offline", "-c", str(context * slots), "-np", str(slots), "-ngl", "999", *more], stdout=subprocess.DEVNULL, check=True)
    for _ in range(240):
        try:
            if b"ok" in urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read(): return
        except OSError: pass
        if name not in sh("docker", "ps", "--format", "{{.Names}}"): sys.exit(subprocess.run(["docker", "logs", "--tail", "15", name], capture_output=True, text=True).stderr[-1500:])
        time.sleep(.5)
    sys.exit("it didn't start")
def ask(prompt, port=11501, **more):
    prompt = f"<|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps({"prompt": prompt, "n_predict": 300, "temperature": .8, "top_k": 40, **more}).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))
if __name__ == "__main__":
    from local_schema import S, P, ABOUT
    try:
        start(model, n, more, gpus=os.environ.get("CARDS", "all"))
        for way in ("json", "plain"):
            t = time.time()
            with ThreadPoolExecutor(n) as p: got = list(p.map(lambda i: ask(P % ABOUT[i % 16] + ("" if way == "json" else " One per line, nothing else."), seed=i, **({"json_schema": S} if way == "json" else {})), range(max(16, n))))
            s = time.time() - t; out = {"teacher": model, "at_once": n, "name": name, "way": way, "tokens_s": round(sum(g["tokens_predicted"] for g in got) / s), "seconds": round(s, 1), "tokens": sum(g["tokens_predicted"] for g in got)}
            open(HERE / "data/llama.jsonl", "a").write(json.dumps(out) + "\n"); print(json.dumps(out), flush=True)
        print(" ", repr(got[1]["content"][:150]))
    finally: sh("docker", "rm", "-f", NAME)

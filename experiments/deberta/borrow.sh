#!/bin/bash
# borrow.sh <command ...> : run a command with the GPUs free. Models pinned in Ollama are unloaded first, only if nobody is
# using them, and loaded again exactly as they were afterwards, also after a failure.
cd "$(dirname "$0")"; . ../m1/env.sh
api(){ python3 - "$@" <<'PY'
import json, sys, time
from local_decider import engine
from local_decider.teacher import _call, find_ollama
url, what, note = find_ollama(), sys.argv[1], sys.argv[2]
ps = lambda: _call(url, "/api/ps", timeout=30)["models"]
if what == "out":
    if any(max((g[2] for g in engine.gpus()), default=0) >= 10 for _ in range(8) if not time.sleep(1)): sys.exit("somebody is using the GPU")
    pinned = [{"model": m["name"], "keep_alive": -1, "options": {"num_ctx": m["context_length"]}} for m in ps() if m["expires_at"] > "2100"]
    json.dump(pinned, open(note, "w"))
    for m in ps(): _call(url, "/api/generate", {"model": m["name"], "keep_alive": 0})
    time.sleep(4)
else:
    want = json.load(open(note))
    for m in ps():
        if m["name"] not in [w["model"] for w in want]: _call(url, "/api/generate", {"model": m["name"], "keep_alive": 0})
    for w in want: _call(url, "/api/generate", w, timeout=1800)
    print("in Ollama again:", [(m["name"], m["context_length"], m["expires_at"][:4]) for m in ps()])
PY
}
NOTE=$(mktemp); api out "$NOTE" || exit 1
trap 'api back "$NOTE"' EXIT
"$@"

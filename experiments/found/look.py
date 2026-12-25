"""Only the search: which datasets does the app find for a project? python3 look.py <project> ..."""
import sys, time
from local_decider import find, run
from local_decider.store import read_json
from local_decider.teacher import Ollama
t = Ollama("gemma4:26b-a4b")
for name in sys.argv[1:]:
    f = run.projects_dir() / name; start = time.time(); print("==", name)
    got = find.sources(t, read_json(f / "task.json"), run.wanted_words(read_json(f / "run.json")), 1 * 100000 + 700, print)
    print("chosen:", [(d["id"], d["score"], round(d.get("fits", 1), 2)) for d in got], round(time.time() - start), "s")

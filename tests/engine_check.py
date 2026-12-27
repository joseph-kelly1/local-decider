"""Checks on the real engine, without a graphics card. Not part of the ordinary tests: it needs the engine and the small model.
    local-decider setup; <engine's python> tests/engine_check.py [name of one check]
Without a name it runs them all, several at once."""
import functools, json, os, random, re, shutil, signal, subprocess, sys, tempfile, time
from pathlib import Path
HERE = Path(__file__).parent; sys.path.insert(0, str(HERE.parent)); os.environ["CUDA_VISIBLE_DEVICES"] = ""
from local_decider import engine_worker as w      # noqa: E402
from local_decider.machine import usual_cores      # noqa: E402
CORES = os.cpu_count() or 2; os.environ.setdefault("OMP_NUM_THREADS", str(usual_cores(CORES)))      # as in the app; PyTorch's own choice is every core
A = {"model": "base", "device": "cpu", "epochs": 2, "rate": 3e-5, "seed": 1, "lean": False, "room": 512, "freeze": True, "cap_gb": 0, "most_options": 0, "save_every": 600}
Q = {"q": {"ask": "What is it about?", "options": {"billing": "money", "delivery": "parcels", "returns": None}, "answer": "billing"}}
TEXTS = ["I was charged twice.", "Where is my parcel? It should have been here on Monday.", "I want to send these shoes back.", "Refund please"]
ROWS = [{"text": t, "questions": {"q": {**Q["q"], "answer": a}}} for t, a in zip(TEXTS * 3, ["billing", "delivery", "returns", "billing"] * 3)]
STARTED = []
SAVED, USED = 3.0, 3.1      # GB of files a check keeps at most, and GB of memory it works with: the highest we measured
AT_ONCE = max(1, CORES // int(os.environ["OMP_NUM_THREADS"]))


def place(checks):
    """The folder where this many checks at once keep their models. In memory if they fit: on a disk, saves of over 1 GB hold up
    every other program that waits for a write. A temporary folder that the person chose comes first."""
    usual, memory = tempfile.gettempdir(), "/dev/shm"
    if any(os.environ.get(x) for x in ("TMPDIR", "TEMP", "TMP")) or not (os.path.isdir(memory) and os.access(memory, os.W_OK)): return usual
    free = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) / 2**20
    return memory if shutil.disk_usage(memory).free / 2**30 > checks * SAVED and free > checks * (SAVED + USED) else usual


def tidy_when_stopped():
    """Ends the script in a way that still removes its folders, which may be in memory. A second signal can't break that off."""
    signals = [getattr(signal, s) for s in ("SIGTERM", "SIGINT", "SIGHUP") if hasattr(signal, s)]
    def stop(*_):
        for s in signals: signal.signal(s, signal.SIG_IGN)
        sys.exit("stopped")
    for s in signals: signal.signal(s, stop)


def started(settings):
    STARTED.append(subprocess.Popen([sys.executable, w.__file__, "train", settings], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True))
    return STARTED[-1]


def in_a_folder(check):
    """Gives the check a folder that is gone afterwards, also when the check fails or is stopped. The models in it are up to 1.4 GB each."""
    @functools.wraps(check)
    def run():
        tidy_when_stopped()
        with tempfile.TemporaryDirectory(prefix="engine-check-", dir=sys.argv[2] if sys.argv[2:] else place(1)) as d:
            try: check(Path(d))
            finally:
                for p in STARTED: p.kill(); p.wait()       # a training that goes on would make its folder again
    return run


def parts_learn_the_same_as_the_whole():
    import torch
    grads = []
    for room in (4096, 40):       # everything together, then only two options at a time
        m = w.Model("base", "cpu"); t = w.Trainer(m, {**A, "room": room})      # without dropout, so that the two can be compared
        loss = sum(t.learn(g, 4) for g in w.grouped([w.prepared(m.pairs(r), r, None, 0) for r in ROWS[:4]], room))
        grads.append((loss, m.net.classifier.weight.grad.clone(), m.net.deberta.encoder.layer[0].attention.self.query_proj.weight.grad.clone()))
    assert abs(grads[0][0] - grads[1][0]) < 1e-4, grads
    for a, b in zip(grads[0][1:], grads[1][1:]): assert torch.allclose(a, b, atol=1e-5, rtol=1e-3), (a - b).abs().max()


@in_a_folder
def stopped_training_ends_the_same(d):
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS[:8])); got = []
    for name, stop in (("whole", False), ("broken", True)):
        a = json.dumps({**A, "epochs": 3, "data": str(d / "rows.jsonl"), "out": str(d / name), "save_every": 0}); (d / name).mkdir()
        p = started(a)
        for line in p.stdout:
            if stop and line.startswith("step 2/"): p.kill()
        p.wait()
        if stop:
            p = started(a); out = p.stdout.read(); assert "continuing at step" in out and p.wait() == 0, out
        got.append(w.Model(str(d / name), "cpu").scores(w.Model("base", "cpu").pairs(ROWS[0])))
    assert all(abs(x - y) < .02 for x, y in zip(*got)), got


def long_text_is_an_error_and_no_text_comes_out():
    m = w.Model("base", "cpu")
    m.scores(m.pairs({**ROWS[0], "text": "word " * 950}))
    try: m.pairs({**ROWS[0], "text": "word " * 1100})
    except w.TooLong as e: print(e)
    else: raise AssertionError("cut off without a word")
    assert not [n for n, x in m.net.named_modules() if getattr(x, "out_features", 0) >= m.net.config.vocab_size]
    assert m.net(**m.tok("hello", return_tensors="pt")).logits.shape == (1, 2)


@in_a_folder
def two_questions_are_both_learned(d):
    topics = {"billing": "Money", "delivery": "Parcels"}; words = {"billing": "I was charged twice", "delivery": "My parcel is late"}; moods = {"calm": "thanks for looking into it", "angry": "this is a disgrace"}
    rows = [{"text": f"{words[t]}, {moods[m]}. {n}", "questions": {"topic": {"ask": "Which team?", "options": {"team A": None, "team B": None}, "answer": "team B" if t == "billing" else "team A"},
             "mood": {"ask": "How upset, from 1 to 3?", "options": {"1": None, "2": None, "3": None}, "answer": "1" if m == "calm" else "3"}}} for n in range(8) for t in topics for m in moods]
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))      # the team names mean nothing, so only training can teach them
    a = {**A, "epochs": 6, "data": str(d / "rows.jsonl"), "out": str(d / "model")}
    subprocess.run([sys.executable, w.__file__, "train", json.dumps(a)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    m = w.Model(str(d / "model"), "cpu"); right = {"topic": 0, "mood": 0}
    for r in rows[:4]:
        scores = iter(m.scores(m.pairs(r)))
        for q, x in r["questions"].items():
            s = {o: next(scores) for o in x["options"]}; right[q] += max(s, key=s.get) == x["answer"]
    assert right == {"topic": 4, "mood": 4}, right


@in_a_folder
def rotation_learns_and_can_be_stopped(d):
    got = []       # the team names mean nothing, so only training can teach them
    rows = [{"text": f"{words} {n}", "questions": {"q": {"ask": "Which team?", "options": {"team A": None, "team B": None}, "answer": team}}} for n in range(8) for words, team in (("I was charged twice", "team B"), ("My parcel is late", "team A"))]
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for name, stop in (("whole", False), ("broken", True)):
        files = [str(d / f"{name}.{x}.json") for x in ("before", "after")]
        a = json.dumps({**A, "epochs": 6, "batch": 6, "folds": 2, "most_options": 4, "cut": 5, "rate": 1e-4, "data": str(d / "rows.jsonl"), "out": str(d / name), "save_every": 600, "held": [[str(d / "rows.jsonl"), *files]]})
        p = started(a)
        for line in p.stdout:
            if stop and line.startswith("step 14/"): p.terminate()
        p.wait()
        if stop:
            assert p.returncode, "it wasn't stopped"
            p = started(a); out = p.stdout.read(); at = re.search(r"continuing at step (\d+)", out)      # the round itself begins at 12
            assert at and int(at[1]) >= 14 and p.wait() == 0, out
        else:       # the app was gone before it could take the model: nothing is done again
            p = started(a); out = p.stdout.read(); assert "step" not in out and p.wait() == 0, out
        speeds = [json.load(open(f))["ms_each"] for f in files]; assert speeds[0] == speeds[1] > 0, speeds
        own = json.load(open(files[1]))["rows"]; m = w.Model(str(d / name), "cpu"); new = [m.scores(m.pairs(r)) for r in rows[:4]]
        assert sum(max(s["q"], key=s["q"].get) == r["questions"]["q"]["answer"] for s, r in zip(own, rows)) >= 14, own
        assert [x[0] > x[1] for x in new] == [False, True] * 2, new
        got.append(new)
    assert all(abs(x - y) < .02 for a, b in zip(*got) for x, y in zip(a, b)), got


@in_a_folder
def rotation_asks_only_models_that_did_not_see_the_example(d):
    """The last round's examples get the other answer. Their scores must stay the same, because the model that gives them never saw those answers."""
    last, got = set(random.Random(A["seed"]).sample(range(len(ROWS)), len(ROWS))[1::2]), []
    for name in ("first", "second"):
        rows = [{**r, "questions": {"q": {**r["questions"]["q"], "answer": "delivery" if name == "second" and i in last else "billing"}}} for i, r in enumerate(ROWS)]
        (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        p = started(json.dumps({**A, "batch": 6, "folds": 2, "cut": 96, "rate": 1e-4, "data": str(d / f"{name}.jsonl"), "out": str(d / "model"), "held": [[str(d / f"{name}.jsonl"), str(d / "before.json"), str(d / f"{name}.json")]]}))
        assert p.wait() == 0; got.append(json.load(open(d / f"{name}.json"))["rows"]); shutil.rmtree(d / "model")
    moved = [max(abs(x["q"][o] - y["q"][o]) for o in x["q"]) for x, y in zip(*got)]
    print("last round", max(moved[i] for i in last), "others", min(m for i, m in enumerate(moved) if i not in last))
    assert max(moved[i] for i in last) < .02 < min(m for i, m in enumerate(moved) if i not in last), moved


CHECKS = [stopped_training_ends_the_same, two_questions_are_both_learned, rotation_learns_and_can_be_stopped, rotation_asks_only_models_that_did_not_see_the_example, parts_learn_the_same_as_the_whole, long_text_is_an_error_and_no_text_comes_out]      # slowest first


def all_of_them():
    tidy_when_stopped(); folder = place(min(AT_ONCE, len(CHECKS)))
    waiting, running, failed = [c.__name__ for c in CHECKS], {}, []
    try:
        while waiting or running:
            while waiting and len(running) < AT_ONCE:
                name = waiting.pop(0); running[name] = subprocess.Popen([sys.executable, __file__, name, folder])
            time.sleep(.2)
            for name in [n for n, p in running.items() if p.poll() is not None]:
                if running.pop(name).returncode: failed.append(name); print("FAILED", name, flush=True)
    finally:
        for p in running.values(): p.terminate()       # so that each removes its folder
        for p in running.values(): p.wait()
    return failed


if sys.argv[1:]:
    start = time.time(); globals()[sys.argv[1]](); print("ok", sys.argv[1], round(time.time() - start), "s", flush=True)
else:
    sys.exit(bool(all_of_them()))

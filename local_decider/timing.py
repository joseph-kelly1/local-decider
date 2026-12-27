"""How long the rest of a run takes: first from earlier runs, then from the speed measured in this one."""
import time

from .store import home, read_json, write_json

# step: (words while it runs, words when done, kind, seconds in our own quick runs with Gemma 4 on two V100 cards)
STEPS = {
    "install": ("Getting the training program ready", "Got the training program ready", "setup", 240),
    "plan": ("Planning the task", "Planned the task", "think", 35),
    "real examples": ("Looking for real examples online", "Looked for real examples online", "find", 420),
    "tuning": ("Writing the warm-up examples", "Wrote the warm-up examples", "write", 210),
    "check helper": ("Checking the helper's work", "Checked the helper's work", "think", 60),
    "clarify": ("Checking that the rules are clear", "Checked that the rules are clear", "think", 20),
    "exam set": ("Writing the final exam", "Wrote the final exam", "write", 300),
    "score untrained": ("Testing the model before training", "Tested the model before training", "train", 25),
    "practice": ("Writing practice examples", "Wrote practice examples", "write", 330),
    "train": ("Training the model", "Trained the model", "train", 300),
    "exam": ("Taking the final exam", "Took the final exam", "train", 1),
}
PILE = 900      # examples in fast mode. Twice 450 made models 1.4 points better in full runs, and still more didn't help (experiments/onego)
TEACHER = ("plan", "real examples", "tuning", "check helper", "clarify", "exam set", "practice")
FAST = {"plan": 45, "real examples": 35, "practice": 130, "train": 90}      # what takes another time in fast mode, which has one set of examples
FULL = {"real examples": 2, "exam set": 1.6, "practice": 4, "train": 2}       # full mode has more examples


def pile(state):
    """How many examples a run in fast mode makes. One that was begun before the number went up keeps the old one."""
    return (state.get("overrides") or {}).get("practice") or state.get("pile", 450)


def key(state, step):
    """Runs that share this key take about equally long."""
    mode = state["mode"] + (f" {pile(state)}" if state["mode"] == "fast" else "")
    if step in TEACHER:
        return f"{step}|{state.get('teacher')}|{state.get('lead')}|{mode}"
    limits = state.get("limits") or {}
    return f"{step}|{state.get('remote')}|{state.get('size')}|{limits.get('gpu_gb')}|{limits.get('cores')}|{mode}"


def remember(state):
    """After a finished run: keep how long its steps took."""
    path = home() / "timing.json"
    known = read_json(path, {})
    known.update({key(state, s): d["seconds"] for s, d in state["done"].items() if s in STEPS and s != "install" and d["seconds"] > 1})
    write_json(path, known)


def steps(state, now, running, training_seconds, installed):
    """[{"id", "words", "kind", "state": done, now or later, "seconds": taken or expected, "done", "of", "what"}] and the seconds left.
    `now`: progress.json, `training_seconds`: a first guess for this computer."""
    known, done = read_json(home() / "timing.json", {}), state["done"]
    wanted = [s for s in STEPS if not (s == "install" and (installed or "plan" in done) and s not in done) and not (s == "real examples" and state.get("no_search"))
              and not (s == "check helper" and not (state.get("lead") and state.get("lead") != state.get("teacher")))]
    fast = state["mode"] == "fast" and not state.get("options_change")
    if fast:
        wanted = [s for s in wanted if s in FAST or s in ("install", "check helper", "exam")]
    if "score untrained" in done and "practice" not in done and done["score untrained"].get("skip"):
        wanted = [s for s in wanted if s not in ("practice", "train")]
    current = next((s for s in wanted if s not in done), None)

    def usual(step):
        if fast and step in FAST:
            return known.get(key(state, step)) or FAST[step] * (pile(state) / PILE if step != "plan" else 1) * (training_seconds / STEPS["train"][3] if step == "train" else 1)
        guess = training_seconds if step == "train" else STEPS[step][3]
        return known.get(key(state, step)) or guess * (FULL.get(step, 1) if state["mode"] == "full" else 1)
    # is this run's teacher faster or slower than usual?
    past = [s for s in wanted if s in done and s in TEACHER and s != "clarify"]
    speed = min(8, max(.2, sum(done[s]["seconds"] for s in past) / sum(usual(s) for s in past))) if past else 1
    expected = lambda s: usual(s) * (speed if s in TEACHER else 1)
    out, left = [], 0
    for s in wanted:
        words, past_words, kind, _ = STEPS[s]
        line = {"id": s, "words": words, "kind": kind}
        if s in done:
            line.update(state="done", words=past_words, seconds=done[s]["seconds"])
            if s == "real examples":
                n = done[s].get("found", 0)
                line["words"] = f"Found {n} real examples online" if n else "Found no suitable examples online"
        elif s == current:
            mine = now if now.get("step") == s else {}
            here = max(0, (time.time() if running else mine["at"]) - mine["began"]) if mine else 0
            part, since = mine.get("part", 0), mine.get("part", 0) - (mine.get("from") or 0)
            rest = expected(s) * (1 - part)
            if since > .03 and here > 5:      # measured: the further it is, the more it counts
                weight = min(1, 3 * since)
                rest = weight * (1 - part) * max(1, mine["at"] - mine["began"]) / since + (1 - weight) * rest
                rest -= min(rest, max(0, time.time() - mine["at"]) if running else 0)
            elif not part:
                rest = max(rest - here, .1 * rest)
            line.update(state="now", seconds=mine.get("earlier", 0) + here, done=mine.get("done"), of=mine.get("of"), what=mine.get("what"))
            left += rest
        else:
            line.update(state="later", seconds=expected(s))
            left += line["seconds"]
        out.append(line)
    return out, left

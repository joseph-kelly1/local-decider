"""Turn raw scores into confidence, accuracy and a plain-language scorecard."""
import math
from collections import Counter

from .examples import asked, names

TARGET = .95        # how often the model should be right when it decides alone
GRID = [math.exp(math.log(.25) + i * (math.log(16) / 120)) for i in range(121)]


def softmax(scores, temperature=1.0):
    top = max(scores.values())
    e = {k: math.exp((v - top) / temperature) for k, v in scores.items()}
    total = sum(e.values())
    return {k: v / total for k, v in e.items()}


def judged(task, rows, scores, temperature=1.0):
    """One line per question of every example: what the model said, how sure it was, and the teacher's answer."""
    out = []
    for r, s in zip(rows, scores):
        for q in (asked(q, r.get("options")) for q in task["questions"]):
            p = softmax(s[q["id"]], temperature)
            pick = max(p, key=p.get)
            order = names(q)
            out.append({"q": q["id"], "text": r["text"], "pick": pick, "sure": p[pick], "p": p, "answer": r["answers"][q["id"]], "clear": r["clear"][q["id"]],
                        "right": pick == r["answers"][q["id"]], "off": abs(order.index(pick) - order.index(r["answers"][q["id"]])) if q["type"] == "scale" else None,
                        "guess": 1 / len(order) if q["type"] == "pick" else None})
    return out


def log_loss(lines):
    return -sum(math.log(max(j["p"][j["answer"]], 1e-9)) for j in lines) / len(lines)


def fit_temperature(task, rows, scores):
    """The confidence setting that best fits the tuning set. Never below 1: tuning examples are easier than real ones, so
    a good fit there must not make the model surer of itself than it already is."""
    return min((t for t in GRID if t >= .999), key=lambda t: log_loss(judged(task, rows, scores, t)))


def fit_cutoff(lines, target=TARGET):
    """The lowest confidence at which the tuning set is still answered right often enough, with one standard error to
    spare so that a lucky tuning set doesn't let the model decide too much alone. None if there isn't one."""
    ranked = sorted(lines, key=lambda j: -j["sure"])
    best, right = None, 0
    for n, j in enumerate(ranked, 1):
        right += j["right"]
        last_of_ties = n == len(ranked) or ranked[n]["sure"] < j["sure"]
        rate = right / (n + 1)      # n + 1: even a perfect score on a few examples isn't certainty
        if last_of_ties and rate - math.sqrt(rate * (1 - rate) / n) >= target:
            best = j["sure"]
    return best


def share(lines, key="right"):
    return sum(bool(j[key]) for j in lines) / len(lines) if lines else None


def margin(p, n):
    """Half the width of the 95% Wilson interval, which stays sensible near 0% and 100%."""
    z = 1.96
    return z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))


def calibration_error(lines):
    bins = {}
    for j in lines:
        bins.setdefault(min(9, int(j["sure"] * 10)), []).append(j)
    return sum(abs(share(b) - sum(j["sure"] for j in b) / len(b)) * len(b) for b in bins.values()) / len(lines)


def measure(lines, cutoff):
    alone = [j for j in lines if cutoff is not None and j["sure"] >= cutoff]
    clear, unclear = [j for j in lines if j["clear"]], [j for j in lines if not j["clear"]]
    off = [j["off"] for j in lines if j["off"] is not None]
    accuracy = share(lines)
    return {"n": len(lines), "accuracy": accuracy, "margin": margin(accuracy, len(lines)), "log_loss": log_loss(lines), "calibration_error": calibration_error(lines),
            "alone_share": len(alone) / len(lines), "alone_accuracy": share(alone), "clear_accuracy": share(clear), "unclear_accuracy": share(unclear), "unclear_share": len(unclear) / len(lines),
            "within_one_level": sum(o <= 1 for o in off) / len(off) if off else None, 
            # what a model that learned nothing would get: the most common answer, or a guess when the options change
            "most_common": sum(j["guess"] for j in lines) / len(lines) if lines[0].get("guess") else max(Counter(j["answer"] for j in lines).values()) / len(lines)}


def verdict(m):
    if m["accuracy"] - m["margin"] >= .85 and m["alone_share"] >= .6 and (m["alone_accuracy"] or 0) >= .93:
        return "ready"
    useful = m["accuracy"] - m["margin"] >= .75 and m["accuracy"] >= m["most_common"] + .1
    if useful or m["alone_share"] >= .25 and (m["alone_accuracy"] or 0) >= .9:
        return "use with review"
    return "not reliable"


VERDICTS = {"ready": "Ready. Let it decide alone when it is confident, and check the rest.",
            "use with review": "Use with review. It is often right, but a person should check the answers it is less sure of.",
            "not reliable": "Not reliable enough to use. A clearer sentence or a stronger teacher may help."}


PICK_WARNING = ("**Don't rely on this score.** It compares the model with the teacher on examples the teacher wrote. For models whose options change with each input, "
                "those examples are still much easier than real ones: in our test a model scored 83% here and 45% on questions from people. Try it on your own examples first.")


def pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def scorecard(card):
    """card: the dictionary saved as scorecard.json."""
    t = card["task"]
    out = [f"# {t['title']}", "", f"> {t['sentence']}", "", f"**{VERDICTS[card['verdict']]}**", "",
           PICK_WARNING if any(q["type"] == "pick" for q in t["questions"]) else "Scores compare the model with the teacher, not with people. On real inputs, expect a lower score.", ""]
    for q in t["questions"]:
        m, base = card["exam"][q["id"]], card["untrained_exam"][q["id"]]
        out += [f"## {q['instructions']}", "", f"- **Matches the teacher {pct(m['accuracy'])} of the time** (±{100 * m['margin']:.0f}, {m['n']} exam examples)"]
        if m["within_one_level"] is not None:
            out.append(f"- Within one level of the teacher {pct(m['within_one_level'])} of the time")
        out.append(f"- Before training: {pct(base['accuracy'])}. {'Guessing' if q['type'] == 'pick' else 'Always giving the most common answer'}: {pct(m['most_common'])}")
        if card["cutoffs"][q["id"]] is None:
            out.append("- It is never sure enough to decide alone")
        else:
            out.append(f"- Confident on {pct(m['alone_share'])} of examples; matches the teacher on {pct(m['alone_accuracy'])} of those")
        if card.get("short") and card["short"]["use"]:
            out.append(f"- Without a GPU it reads option names only, which is faster: matches the teacher {pct(card['short']['exam'][q['id']]['accuracy'])} of the time")
        out += [""] if card.get("rotation") else [f"- The teacher disagreed with itself on {pct(m['unclear_share'])} of the exam", ""]        # it was asked only once
        if q["type"] == "pick":
            out += [f"The options come with each input. Each one is {t['option_is']}. It practised with {t['fewest_options']} to {t['most_options']} at a time.", ""]
            continue
        out += ["| Answer | What it means |", "|---|---|"]
        out += [f"| {o['name']} | {o['meaning']} |" for o in q["options"]] + [""]
    if t.get("answers"):
        out += ["## What you told me", ""] + [f"- {a['question']} **{a['answer']}**" for a in t["answers"]] + [""]
    out += ["## What I assumed", ""] + [f"- {a}" for a in t["assumptions"]] + ["", "## Rules for close calls", ""] + [f"- {r}" for r in t["rules"]]
    for title, rows in (("Examples it got right", card["right"]), ("Examples it got wrong", card["wrong"])):
        if rows:
            out += ["", f"## {title}", ""]
            out += [f"- \"{' '.join(j['text'].split())[:200]}\" → **{j['pick']}** ({pct(j['sure'])} sure)" + ("" if j["right"] else f"; the teacher said {j['answer']}") for j in rows]
    out += ["", "## How it was made", "", f"- {teachers(card)}. Base model: `{card['base']}`",
            f"- {card['practice']} examples; {made_of(card)}. Each was used for practice and for the exam, but always answered by a model that had not practised on it" if card.get("rotation") and card["trained"]
            else f"- {card['practice']} practice, {card['tuning']} tuning and {card['exam_size']} exam examples; {made_of(card)}" if card["trained"] else "- Not trained: " + card["why_untrained"],
            f"- About {card['ms_each']:.0f} ms per decision on this machine's {'GPU' if card['device'] == 'gpu' else 'processor'}", f"- Time: {card['minutes']:.0f} minutes"]
    if card.get("sources"):
        out += ["", "## Where the real examples came from", "", "Public datasets on Hugging Face, with the licence their publishers state. Only the texts were used, with contact details and names replaced; the teacher gave the answers.", ""]
        out += [f"- [{d['id']}](https://huggingface.co/datasets/{d['id']}): {d['used']} examples, licence {d['licence']}" for d in card["sources"]]
        if any("-sa" in d["licence"] or d["licence"] in ("odbl", "cdla-sharing-1.0") for d in card["sources"]):
            out += ["", "If you pass on the example texts themselves, some of these ask you to name the source and use the same licence."]
    return "\n".join(out) + "\n"


def teachers(card):
    if not card.get("lead"):
        return f"Teacher: `{card['teacher']}`"
    return (f"Planned and checked by `{card['lead']}`. The examples come from `{card['teacher']}`, " + ("labelled by the first because the two disagreed too often" if card.get("lead_labels") else f"and the two agreed on {pct(card['helper_agrees'])} of a sample"))


def made_of(card):
    real, total = sum(card.get("real", {}).values()), card["practice"] + (0 if card.get("rotation") else card["tuning"] + card["exam_size"])
    if not real:
        return "all written by the teacher"
    return f"{real} of them are real texts found online" + ("" if real == total else ", the rest written by the teacher")

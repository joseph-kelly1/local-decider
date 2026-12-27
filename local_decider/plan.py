"""One sentence -> a full task: questions, options, what each option means, tie-break rules and assumptions."""
import json
import re

from .teacher import Aside, ask_checked

TEXT = {"type": "string"}
MAX_OPTIONS = 40
ANSWERED = "\n\nThe same person then answered these questions. Where the sentence is less clear, their answers decide:"       # the app's own words, see ask.request


def wish(task):
    """What the person asked for: their sentence, with their answers to the questions if there were any."""
    return task.get("request") or task["sentence"]


def listing(item, low, high):
    return {"type": "array", "items": item, "minItems": low, "maxItems": high}


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields)}


OPTION = obj(name=TEXT, meaning=TEXT)
QUESTION = obj(id=TEXT, type={"type": "string", "enum": ["yes_no", "choice", "scale"]}, instructions=TEXT,
               options_named_in_sentence={"type": "boolean"}, options=listing(OPTION, 2, MAX_OPTIONS))
TASK = obj(title=TEXT, input_is=TEXT, written_by=TEXT, questions=listing(QUESTION, 1, 3), rules=listing(TEXT, 3, 8), assumptions=listing(TEXT, 1, 6))

GUIDE = """How to fill it in:
- input_is: what one input is, in a few words, such as "an email sent to a shop's support address". Keep to the sentence's own word for it and never widen it with "or": a "question" is a question that people ask, not "a question or prompt", and a "review" isn't "a review or comment". written_by: the people who most likely write it, such as "customers of an online shop" or "people who look something up". Always make a guess; "a user", "a system" or "unspecified" says nothing.
- questions: use ONE question unless the sentence clearly asks for separate decisions, such as a topic and also whether the writer is upset. Then give each decision its own question; never combine two decisions into options like "billing, upset". Never more than three.
- type: "yes_no" for a yes/no decision, "choice" to pick one of several options, "scale" for an ordered rating.
- instructions: the question itself, short and direct, such as "Which team should handle this message?"
- options for "yes_no": exactly two, named "yes" and "no".
- options for "scale": 3 to 5 levels, ordered from lowest to highest.
- options for "choice": if the sentence names the options, use exactly those, with the same names, and add none. If it doesn't, choose the fewest options that cover nearly every likely input without overlapping, and make the last one "other" if some inputs would fit none.
- option names: 1 to 3 plain words. meaning: one sentence of at most 25 words saying what belongs there.
- rules: how to decide inputs that seem to fit two options or are unclear. Every input gets exactly one answer to each question, so each rule names the one answer to give. "other" is for inputs that fit no option, not for unclear ones. Follow the ordinary meaning of the option names, the way most people would sort things by hand: never invent an exception that would surprise the person who wrote the sentence.
- assumptions: what you had to guess about what the person wants."""


def check_task(task):
    ids = set()
    for q in task["questions"]:
        # "a person" is called "person", in the rules too. A capital A can be a letter, as in "A team, B team", unless every name has an article
        each = all(re.match(r"an? \w", o["name"].strip(), re.I) or o["name"].strip().lower() in CATCH_ALL for o in q["options"])
        article = re.compile(r"^(?i:an?) (?=\w)" if each else r"^(?:a|[Aa]n) (?=\w)")
        for name in [o["name"] for o in q["options"] if article.match(o["name"])]:
            task["rules"] = [re.sub(rf"(['\"]){re.escape(name)}\1", lambda m: m[1] + name.split(None, 1)[1] + m[1], r) for r in task.get("rules", [])]
        q["id"] = "_".join(q["id"].lower().split()) or "answer"
        if q["id"] in ids:
            raise ValueError(f"two questions are called {q['id']}")
        ids.add(q["id"])
        for o in q["options"]:
            o["name"], o["meaning"] = article.sub("", " ".join(o["name"].split())), " ".join(o["meaning"].split())
        if q["type"] == "yes_no":
            by_name = {o["name"].lower(): {**o, "name": o["name"].lower()} for o in q["options"]}
            if set(by_name) != {"yes", "no"}:
                raise ValueError("a yes/no question needs exactly the options yes and no")
            q["options"] = [by_name["yes"], by_name["no"]]
        names = [o["name"].lower() for o in q["options"]]
        if len(set(names)) != len(names) or not all(names):
            raise ValueError("option names must be filled in and different from each other")
        if q["type"] == "scale" and not 3 <= len(names) <= 7:
            raise ValueError("a scale needs 3 to 7 levels")
    return task


CATCH_ALL = {"other", "others", "none", "none of these", "something else", "unclear", "unknown", "unsure"}


def stem(word):
    word = word.lower()
    for ending in ("ing", "ies", "es", "s", "y", "e"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[:-len(ending)]
    return word


def in_sentence(name, sentence):
    said = {stem(w) for w in re.findall(r"[^\W_]+", sentence)}
    return all(stem(w) in said for w in re.findall(r"[^\W_]+", name))


def typed(sentence):
    """Only what the person typed themself: the sentence and their answers, without the questions they were asked."""
    first, *answers = sentence.replace(ANSWERED, "").split("\n- ")
    return "\n".join([first] + [a.rpartition(" Answer: ")[2] for a in answers])


def put_back_options(q, first, sentence):
    """When the first draft held exactly the options the sentence spells out, a review may reword what they mean, not drop or rename one."""
    was = [f for f in (first or {"questions": []})["questions"] if f["id"] == q["id"] and f["type"] == q["type"] == "choice"]
    if not was or not all(in_sentence(o["name"], sentence) for o in was[0]["options"]):
        return
    now = {o["name"].lower(): o for o in q["options"]}
    if any(o["name"].lower() not in now for o in was[0]["options"]):
        q["options"] = [now.get(o["name"].lower(), dict(o)) for o in was[0]["options"]]


# What follows a word that is the answer itself, as in "choose other if ...", "assign it to the 'other' category" and "use none of these." In
# "put unclear messages in billing" the word only describes the input, and in "such as other people's parcels" nothing is sent anywhere. A name in quotes is always the answer.
ITSELF = (r"['\"”’*`]*(?<=['\"”’*`])|\s*(?:$|[^\w\s'\"“‘*`-]|-\s|(?:if|when|whenever|where|for|unless|because|since|as|and (?:never|not)|but|not|only|rather|instead|even|over|by|in|on|to|is|with|without|until|"
          r"of (?:the|these|them)|(?:category|option|label|answer|class|group|topic|choice|tag))\b)")


def tidy(task, sentence, first=None):
    """Structure the teacher tends to get wrong, settled by code: no catch-all on a list the sentence spells out or on a
    yes/no question, and a review may not turn a scale into unordered options or lose an option the sentence spells out."""
    sentence = typed(sentence)
    before = {frozenset(o["name"].lower() for o in q["options"]): q["type"] for q in (first or {"questions": []})["questions"]}
    was_scale = [q for q in (first or {"questions": []})["questions"] if q["type"] == "scale"]
    for q in task["questions"]:
        put_back_options(q, first, sentence)
        named = [o for o in q["options"] if o["name"].lower() not in CATCH_ALL]
        extra = [o["name"].lower() for o in q["options"] if o not in named]
        if q["type"] == "choice":
            if {o["name"].lower() for o in named} == {"yes", "no"}:
                q["type"], q["options"] = "yes_no", named
            elif len(task["questions"]) == 1 and len(was_scale) == 1 and len(first["questions"]) == 1 or before.get(frozenset(o["name"].lower() for o in q["options"])) == "scale":
                q["type"], q["options"] = "scale", named
            elif len(named) >= 2 and all(in_sentence(o["name"], sentence) for o in named) and not any(in_sentence(n, sentence) for n in extra):
                q["options"] = named
    # rules that send inputs to an option that doesn't exist, or give one input several answers
    gone = CATCH_ALL - {o["name"].lower() for q in task["questions"] for o in q["options"]}
    names = "|".join(map(re.escape, sorted(gone)))
    sends = re.compile(rf"\b(choose|pick|answer|use|(?<!such )as|select|assign|label|mark|classify|sort|put)\W+((it|them|this|that|the|to|as|in|into|under|input|message)\W+)*({names})\b(?:\W+(?:or|and)\W+(?:{names})\b)*(?={ITSELF})"
                       r"|\ball (that|which) (apply|match|fit)|\b(assign|choose|pick|select|give|use) (all|both|multiple|several|every)\b")
    task["rules"] = [r for r in task["rules"] if not sends.search(r.lower())]
    return check_task(task)


def draft(teacher, sentence, seed, log):
    prompt = f"""Someone wants a small text classifier and wrote this:
"{sentence}"

They can't be asked anything more. Work out what they most likely mean and plan the classifier as JSON.

{GUIDE}"""
    return ask_checked(teacher, prompt, TASK, lambda t: tidy(t, sentence), seed, 0.3, log)


def review(teacher, sentence, task, seed, log):
    """A separate request compares the plan with the original sentence and returns a corrected one."""
    prompt = f"""Someone wrote this to ask for a small text classifier:
"{sentence}"

Another person turned it into this plan:
{json.dumps(task, indent=1, ensure_ascii=False)}

Check the plan against the sentence. Look for: options the sentence names that are missing, renamed or added to; questions nobody asked for; options that overlap; inputs that fit nowhere; rules that contradict the sentence, each other or the ordinary meaning of an option's name; meanings that are vague.
The layout is fixed: every plan has meanings, rules and assumptions, and every question gets exactly one answer. Those are never problems. List only problems that would lead to wrong decisions (an empty list is fine). Then return the whole plan with the problems fixed and everything else unchanged.

{GUIDE}"""

    def check(answer):
        return [p for p in answer["problems"] if p.strip()], tidy(answer["plan"], sentence, task)

    return ask_checked(teacher, prompt, obj(problems=listing(TEXT, 0, 8), plan=TASK), check, seed, 0.2, log)


def put_back_lost(teacher, sentence, first, task, seed, log):
    """A review sometimes drops a decision that the sentence did ask for. Ask about each dropped one on its own."""
    kept = {q["id"] for q in task["questions"]}
    lost = [q for q in first["questions"] if q["id"] not in kept]
    if not lost or len(task["questions"]) >= len(first["questions"]):    # nothing dropped, or only renamed
        return task
    back = []
    for i, q in enumerate(lost):
        prompt = f"""Someone wrote this sentence to ask for a text classifier:
"{sentence}"

Does the sentence itself ask for this decision: "{q['instructions']}" ({' / '.join(o['name'] for o in q['options'])})?
Answer true only if the sentence mentions it. Answer false if it is an extra that somebody added."""
        if ask_checked(teacher, prompt, obj(asked_for={"type": "boolean"}), lambda a: a["asked_for"], seed + i, 0.1, log):
            back.append(q)
    if back:     # a question the draft didn't have is the lost ones merged or renamed, so it makes way for them
        known = {q["id"] for q in first["questions"]}
        task["questions"] = [q for q in task["questions"] if q["id"] in known] + back
    return check_task(task)


def describe(teacher, sentence, task, question, seed, log):
    """Rewrite the option meanings together, so that each says where it ends and its neighbours begin."""
    names = [o["name"] for o in question["options"]]
    now = "\n".join(f"- {o['name']}: {o['meaning']}" for o in question["options"])
    prompt = f"""A small language model will read one input and choose an option using only the option names and descriptions below. It takes them literally, so the descriptions decide how well it works.

Task: "{sentence}"
One input is: {task['input_is']}, written by {task['written_by']}.
Question: {question['instructions']}
Options now:
{now}
Rules:
{chr(10).join('- ' + r for r in task['rules'])}

Rewrite the description of every option:
- Say what the input would be asking for, saying or showing, in the words its writer would use rather than abstract terms.
- For options that are easy to confuse, make the difference explicit in both descriptions.
- Follow the rules above. At most 25 words each. Don't start with the option's name."""
    schema = {"type": "object", "properties": {n: TEXT for n in names}, "required": names}

    def check(answer):
        out = [{"name": n, "meaning": " ".join(answer[n].split())} for n in names]
        if any(not o["meaning"] or len(o["meaning"]) > 400 for o in out):
            raise ValueError("a description is empty or far too long")
        return out

    return ask_checked(teacher, prompt, schema, check, seed, 0.3, log)


def variety(teacher, sentence, task, seed, log):
    """How real inputs differ from each other, so practice text isn't all short, clean and alike."""
    prompt = f"""A classifier will be used on real inputs. Describe how those inputs vary, so that test data can be made to look like them.

Task: "{sentence}"
One input is: {task['input_is']}, written by {task['written_by']}.

- forms: 10 different ways an input can be written or put together (such as a blunt demand, a rambling story, a bare fragment, a forwarded note). Every one of them is still a whole input of this kind (a review stays a review, a question stays a question). They must not hint at any particular answer.
- imperfections: 6 ways real inputs of this kind are messy (such as no punctuation, typos, missing context, an unrelated aside).
- details: 8 kinds of specific detail that often appear (such as an amount, a name, a time).
- short_words, usual_words, long_words: the length in words of a short, an ordinary and a long input of this kind."""
    number = {"type": "integer", "minimum": 1, "maximum": 400}
    schema = obj(forms=listing(TEXT, 10, 10), imperfections=listing(TEXT, 6, 6), details=listing(TEXT, 8, 8), short_words=number, usual_words=number, long_words=number)

    def check(v):
        v["long_words"] = min(v["long_words"], 220)
        v["usual_words"] = min(v["usual_words"], v["long_words"])
        v["short_words"] = min(v["short_words"], v["usual_words"])
        return v

    return ask_checked(teacher, prompt, schema, check, seed, 0.6, log)


def make_plan(teacher, sentence, seed=1, log=print, begun=None):
    """begun(the first draft): with this, the parts that don't depend on each other are done at the same time, and whoever asked can begin with the draft."""
    first = draft(teacher, sentence, seed, log)
    if begun:
        begun(json.loads(json.dumps(first)))
        varied = Aside(variety, teacher, sentence, json.loads(json.dumps(first)), seed + 20, log)
    problems, task = review(teacher, sentence, first, seed + 1, log)
    task = put_back_lost(teacher, sentence, json.loads(json.dumps(first)), task, seed + 5, log)
    for i, q in enumerate(task["questions"]):
        q["options"] = describe(teacher, sentence, task, q, seed + 10 + i, log)
    task["variety"] = varied.result() if begun else variety(teacher, sentence, task, seed + 20, log)
    task["sentence"] = sentence
    task["review"] = {"problems": problems, "first_draft": first}
    return task


def clarify(teacher, task, splits, seed, log):
    """The teacher keeps disagreeing with itself: rewrite the rules and descriptions around the cases it split on."""
    examples = "\n".join(f'- "{s["text"][:300]}" was answered {" and ".join(sorted(set(s["votes"])))} ({s["question"]})' for s in splits[:20])
    prompt = f"""These are the rules for a classification task:
Task: "{wish(task)}"
{questions_text(task)}
Rules:
{chr(10).join('- ' + r for r in task['rules'])}

Different people following them gave different answers to these inputs:
{examples}

Rewrite the rules so that everyone would give the same answer to inputs like these. Keep them general: describe kinds of input, not these exact ones. Every input gets exactly one answer to each question, chosen only from the answers listed above, so each rule names the one answer to give. Stay true to the task."""
    rules = ask_checked(teacher, prompt, obj(rules=listing(TEXT, 3, 10)), lambda a: a["rules"], seed, 0.3, log)
    new = {**task, "rules": rules, "questions": [dict(q) for q in task["questions"]]}
    for i, q in enumerate(new["questions"]):
        q["options"] = describe(teacher, wish(task), new, q, seed + 1 + i, log)
    return tidy(new, wish(task))


def questions_text(task):
    return "\n".join(f"Question ({q['id']}): {q['instructions']}\n" + "\n".join(f"- {o['name']}: {o['meaning']}" for o in q["options"]) for q in task["questions"])

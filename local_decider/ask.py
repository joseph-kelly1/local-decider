"""The few questions the person is asked before a run. Everything after them needs nobody."""
import re

from .plan import TEXT, in_sentence, listing, obj
from .teacher import ask_checked

FEWEST, MOST = 3, 6
KINDS = ["possible answers", "close call", "source of the inputs", "only they know", "fits no answer", "toss-up"]


def questions(teacher, sentence, options_change, seed, log):
    """What to ask about this sentence, most important first: [{"question", "why", "answers"}], the likeliest answer first."""
    changing = "\nEvery input will arrive with its own list of candidates, and the model picks one of them." if options_change else ""
    prompt = f"""Someone wants a small decision model and wrote only this sentence:
"{sentence}"{changing}

The model reads one input and always gives exactly one answer from a fixed list. It can't refuse, skip an input, explain or invent a new answer, and it already says how sure it is. It will learn from examples that you write and answer yourself. You may ask the person a few questions first. After that nobody can ask them anything, so a wrong guess about what they want ends up in the model.

What to ask, most important first:
1. "possible answers", only if they are open: which answers should it choose between? Then each suggested answer is a complete list, such as "refund, delivery, product question, complaint".
2. "close call". This is the most useful kind, so ask 3 of these, each about a different difficulty. Think of a realistic input that many people would sort differently, where the sentence doesn't settle it. It is a whole input of the kind the sentence describes, the way it would really arrive: for a sentence about emails a line from an email, for one about reviews a review, never a single word or name. Quote it in the question and ask which answer it should get. The suggested answers are answers the model can give. Never use an input that nearly everybody would answer the same way.
3. "source of the inputs": where the inputs come from and who writes them, if it isn't clear from the sentence. The suggested answers are different real places or people.
4. "only they know": something that the decision depends on and only this person knows, such as their own situation, policy or taste. Make it specific to this decision.
5. "fits no answer", only if the sentence names the possible answers and many inputs would fit none of them: which of the answers should those get, or should there be an extra answer "other"?
6. "toss-up", only for yes/no decisions: when it could be either, which answer is safer?

Leave out every question that the sentence already settles, whose answer is obvious, or whose answer would change nothing. Don't ask how the model is built, trained, tested or used in software, and don't ask for examples.

First write three whole inputs that this model would really receive (inputs), each at most 40 words. If the sentence sorts questions, each is a complete question; if it sorts emails, each is a line from an email. The inputs you quote later look like these.

Then say where the possible answers come from (answers_are):
- "named": the sentence lists them.
- "yes_no": the sentence asks whether something is so, or to flag, spot or detect something. The answers are yes and no.
- "open": neither, so somebody still has to choose them. A rating without named levels is "open".

For each question:
- about: which of the six kinds it is.
- question: one thing at a time, in plain everyday words, at most 30 words. It makes sense to somebody who knows nothing about AI.
- why: at most 12 words on what the answer changes.
- answers: 2 to 4 likely answers, the one you would guess first. Each is specific, stands on its own and is at most 15 words. They really differ from each other. The person can also type their own, so never suggest "it depends", "both" or "not sure"."""
    item = obj(about={"type": "string", "enum": KINDS}, question={**TEXT, "maxLength": 300}, why={**TEXT, "maxLength": 150}, answers=listing({**TEXT, "maxLength": 150}, 2, 4))

    def check(answer):
        out, seen, given = [], set(), "with_input" if options_change else answer["answers_are"]
        pointless = {"named": {"possible answers", "toss-up"}, "yes_no": {"possible answers", "fits no answer"}, "open": {"fits no answer", "toss-up"},
                     "with_input": {"possible answers", "fits no answer", "toss-up"}}[given]
        for q in answer["ask"]:
            if q["about"] in pointless:
                continue
            if q["about"] == "possible answers" and all(in_sentence(a, sentence) for a in re.split(r",|/|\bor\b|\band\b", q["answers"][0]) if a.strip()):
                continue        # the sentence lists them already
            q = {"question": " ".join(q["question"].split()), "why": " ".join(q["why"].split()), "answers": list(dict.fromkeys(" ".join(a.split()) for a in q["answers"] if a.strip()))}
            if q["question"] and len(q["answers"]) >= 2 and q["question"].lower() not in seen:
                seen.add(q["question"].lower())
                out.append(q)
        return out

    schema = obj(inputs=listing({**TEXT, "maxLength": 400}, 3, 3), answers_are={"type": "string", "enum": ["named", "yes_no", "open"]}, ask=listing(item, FEWEST, MOST))
    asked = ask_checked(teacher, prompt, schema, check, seed, 0.3, log, tries=3, otherwise=[])     # the run can go on without questions
    return drop_useless(teacher, sentence, asked, seed + 1, log) if asked else []


def understand(question, typed):
    """What somebody meant by what they typed: nothing for the first answer, numbers for the answers listed, or their own words."""
    typed, answers = " ".join(typed.split()), question["answers"]
    if not typed:
        return answers[0]
    if re.fullmatch(r"\d+([ ,]+\d+)*", typed):
        picked = [int(n) for n in re.findall(r"\d+", typed)]
        if all(1 <= n <= len(answers) for n in picked):
            return "; ".join(answers[n - 1] for n in dict.fromkeys(picked))
        return typed if len(picked) == 1 and picked[0] > 9 else None      # "3" of 2 is a slip, "30" may be an answer
    return typed


def request(sentence, answers):
    """The sentence and the person's answers as one text, for every request to the teacher."""
    if not answers:
        return sentence
    return sentence + "\n\nThe same person then answered these questions. Where the sentence is less clear, their answers decide:\n" + "\n".join(f"- {a['question']} Answer: {a['answer']}" for a in answers)


def drop_useless(teacher, sentence, asked, seed, log):
    """A second look at every question on its own. It is easier to spot a pointless question than to avoid writing one."""
    keys = [f"question {i}" for i in range(1, len(asked) + 1)]
    prompt = f"""Someone asked for a small decision model that always gives one answer from a fixed list. They wrote only:
"{sentence}"

These are questions we might ask them first:
""" + "\n".join(f"{k}: {q['question']} ({' / '.join(q['answers'])})" for k, q in zip(keys, asked)) + """

Judge each one:
- "settled": the sentence already says it, or nearly everybody would give the same answer.
- "impossible": it offers something such a model can't do, such as refusing, skipping an input, or adding answers later.
- "repeat": an earlier question in the list asks nearly the same.
- "useful": the person might surprise us, and their answer changes what the model should answer."""
    kinds = ["settled", "impossible", "repeat", "useful"]
    schema = obj(**{k: {"type": "string", "enum": kinds} for k in keys})
    verdicts = ask_checked(teacher, prompt, schema, lambda a: [a[k] for k in keys], seed, 0.1, log, tries=2, otherwise=["useful"] * len(keys))
    return [q for q, v in zip(asked, verdicts) if v == "useful"]

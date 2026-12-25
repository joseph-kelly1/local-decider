"""Do clearer rules make the teacher agree more with people? No training. Rules below were written from the "look" half; only "held" is scored.
    . ../m1/env.sh; python3 rules.py <complaints or asks> <before, answers or rewritten> [seed]"""
import copy, json, sys, time
from pathlib import Path
from local_decider import examples, teacher
from local_decider.store import read_json
from split import F, load, split
teacher.CONTEXT = 32768       # the size the pinned model is loaded with, so that it needn't be loaded again
D = Path(__file__).parent / "data"
ANSWERS = {   # what a person could answer to 3 or 4 questions about close calls
"complaints": ["A locked, closed or hacked PayPal, Cash App, Venmo or crypto account, or a payment made through one, is \"money transfer\", not \"bank account\".",
  "A company chasing or reporting a debt the person says isn't theirs, is already settled or can't be proven is \"debt collection\", even if they noticed it on their credit report. Mistakes by the credit bureaus themselves, and unknown inquiries, are \"credit report\".",
  "A payday, instalment or personal lender chasing payments on its own loan is \"personal loan\", not \"debt collection\"."],
"asks": ["Questions that want the name of something, such as a colour, animal, event, language, food, sport, word or a list of kinds, are \"thing\". \"description\" is only for an explanation, a definition, a reason or a way to do something.",
  "Companies, teams, organisations and groups of people are \"person\".",
  "Rivers, oceans, streets, planets, nationalities and websites are \"place\".",
  "What letters or a short form stand for, and what the short form of something is, are both \"abbreviation\"."]}
MEANINGS = {
"complaints": {"bank account": "A checking or savings account at a bank or credit union: fees, deposits, holds, closures, debit cards, checks. Not PayPal, Cash App or similar.",
  "credit report": "What a credit bureau shows or does: wrong personal details, unknown inquiries, mixed files, ignored disputes, or many accounts disputed at once.",
  "debt collection": "A company demanding or reporting a debt: a collector's calls and letters, a charged-off or sold debt, or a debt the person says isn't theirs or can't be proven.",
  "money transfer": "PayPal, Cash App, Venmo, Zelle, wire transfers and crypto: accounts locked or closed there, bonuses, scams and payments sent or received through them.",
  "personal loan": "A payday, instalment, title or other personal loan, including the lender's own calls about payments on it."},
"asks": {"person": "Who: a person, a job or title, or a group of people such as a company, team or organisation.",
  "place": "Where: a city, country, building, river, ocean, street, planet, nationality, address or website.",
  "number": "A count, date, year, price, distance, age, duration, percentage or other figure.",
  "description": "An explanation in words: a definition (\"What is X?\"), a reason, a meaning, or how something works or is done.",
  "abbreviation": "What letters or a short form stand for, or what the short form of something is.",
  "thing": "The name of something that is not a person or place: a colour, animal, event, language, food, sport, product, book, disease, word, or a list of kinds."}}
def task(name, how):
    if name == "complaints": t = read_json(F / "home/projects/complaints/task.json")
    else:      # the plan itself wasn't kept; its question and meanings were
        q = json.loads(open(F / "decide-what-kind-of-answer-a-question-wa-deberta/human.jsonl").readline())["questions"]["target_answer_type"]
        s = "Decide what kind of answer a question wants: a person, a place, a number, a description, an abbreviation or a thing."
        t = {"sentence": s, "request": s, "input_is": "a question", "rules": ["Choose the answer that fits best."],
             "questions": [{"id": "target_answer_type", "type": "choice", "instructions": q["ask"], "options": [{"name": k, "meaning": v} for k, v in q["options"].items()]}]}
    t = copy.deepcopy(t)
    if how != "before": t["rules"] = [r for r in t["rules"] if "cannot be classified" not in r] + ANSWERS[name]
    if how == "rewritten":
        for o in t["questions"][0]["options"]: o["meaning"] = MEANINGS[name].get(o["name"], o["meaning"])
    return t
if __name__ == "__main__":
    name, how, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1; rows, _ = load(name); held = split(name)[1]; t = task(name, how); start = time.time()
    votes = examples.label_all(teacher.Ollama("gemma4:26b-a4b"), t, [rows[i]["text"] for i in held], D / f"{name}.{how}.{seed}.jsonl", 1000 * seed, lambda m: None, votes=1)
    v = [x[t["questions"][0]["id"]][0] for x in votes]; right = [a == rows[i]["label"] for a, i in zip(v, held)]
    (D / f"{name}.{how}.{seed}.json").write_text(json.dumps({"votes": v, "right": right})); print(name, how, seed, len(v), f"{100 * sum(right) / len(right):.1f}%", round(time.time() - start), "s", flush=True)

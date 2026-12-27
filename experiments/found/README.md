# Do real examples from the internet help?

The app looks through public datasets for texts like the ones a task is about. The teacher (Gemma 4) labels them and writes only what is missing. Here we make a project twice with the same plan and rules, once with everything written by Gemma and once with the search on, and check both models on examples labelled by people.

DeBERTa large, 300 practice examples, one run each. Differences under about 3 points can be chance.

| Checked on people's labels | All written by Gemma | Real ones, exam's own collection allowed | Real ones, that collection kept out |
|---|---|---|---|
| Complaints, 9 topics (557) | 64.8% | **68.9%** | too few found, so none were used |
| YouTube comments: spam or not (600) | 93.3% | 94.3% | **87.5%**, and 90.2% with an earlier search |
| What a question asks for, 6 answers (586) | 77.5% | not run | 78.5% |
| Stories, options change with each input (600) | 42.8% | **60.5%** | only one suitable dataset exists, and it is that collection |
| How polite: agreement with people's ranking (600, 1 is perfect) | 0.28 | not run | 0.25, with the earlier search |

"Allowed" means other texts of the same collection may be found. The exam's own texts never are: every one is compared and left out.

## Why it sometimes hurts

It depends on whether **every** answer has real examples:

| Practice set | Answers with plenty of real examples | Short of them | Result |
|---|---|---|---|
| Complaints | 7 of 9 topics | car loan, personal loan | better |
| Comments, collection allowed | not spam (162 real) | spam (52 real, 86 written) | level |
| Comments, collection kept out | not spam (119 real, 31 written) | spam (28 real, 122 written) | clearly worse |
| Politeness | neutral, polite | impolite (none) | slightly worse |

When only some answers have real examples, looking real gives the answer away. A model then learns the difference between real and written texts instead of the task.

**The rule we took from this:** real examples are used only if at most a quarter of the answers are short of them. With two or three answers, none may be. Otherwise Gemma writes everything. The rule was chosen after seeing these results.

**The app has a milder rule now.** If more answers are short of real examples, it no longer drops them all. It keeps at most three times as many for any answer as the answer a quarter of the way up from the rarest has, and Gemma writes the rest. If that answer has none, Gemma still writes everything. The results on this page were made with the first rule.

**A first test on a new task:** "Decide what kind of answer a question wants: a person, a place, a number, a description, an abbreviation or a thing." The search found real Google searches and similar questions for all but one answer (abbreviation), so the rule let them in. The result was level: 78.5% with them and 77.5% without. No text of the exam (TREC questions) was among them. So the rule did no harm here, but it didn't help either. Gemma itself gets 83.3%, and the untrained model 50.2%.

## Where it helps most: options that change

Gemma's own questions about stories taught the small model nothing (42.8%, the same as untrained). With 300 real questions, found by the app and answered by Gemma, it got 60.5%. That is close to the 63.7% that hand-picked real questions gave in [the engine test](../deberta/README.md). The app's own score was 73%, and it rightly said "not reliable". The stories of the exam were left out, but the questions come from the same collection, so this shows the best case. On a task for which nothing suitable is published, Gemma still writes everything.

## What it doesn't fix

**The app's own score.** It said 91% on complaints, where people's labels say 68.9%. The score measures agreement with Gemma, and Gemma is right on only 76% of these complaints. On comments the app said 94% for the model that got 87.5%, and on questions 87% for the one that got 78.5%.

## Files

`look.py` shows only what the search finds. `found.py` makes a project again with the search on and keeps the exam out of it. `team.py` counts the requests when a strong model leads and a cheaper one helps.

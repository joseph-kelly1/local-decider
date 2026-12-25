# Do clearer rules make the teacher better?

**Status: 2026-12-25. Clearer rules help, but the teacher can't find out by itself what is unclear. Correcting a few real texts does work. The app does neither yet. For the trained model, practice texts that are like the real ones matter most: more than Opus 5.6 instead of Gemma, and more than the size of the model.**

On the two weakest sorting tasks, more than half of the trained model's mistakes (64% and 56%) were ones Gemma makes too. Many came from vague rules in the plan: it called a "thing" a physical object, so a question about a colour didn't count as one.

We wrote clearer rules while looking at half of each set labelled by people, and scored Gemma on the other half (average of 2 runs, 95% interval of the change).

| Gemma agrees with people | The app's plan | With 3 or 4 answers about close calls | With the definitions rewritten too |
|---|---|---|---|
| Complaints, 9 topics (281) | 75.6% | 80.2% (+1.6 to +7.7) | **81.5%** (+2.8 to +8.9) |
| What a question asks for, 6 answers (293) | 86.3% | 90.4% (+1.2 to +7.0) | **91.3%** (+1.7 to +8.2) |

- **A few answers give most of the gain.** They are of the kind a person could give before a run, such as "a locked Cash App account is a money transfer".
- **Clearer rules can cost something.** Bank account fell from 88% to 80%, while money transfer rose from 48% to 81%.

## How sure is this?

- The rules were written by somebody who had seen where Gemma and people disagree. The app would have to find those close calls by itself, so expect less.
- We had seen how often answers were mixed up in the whole sets, but not the texts of the scored half.
- Texts that had already been read went into the first half, and most were Gemma's mistakes. So the scored half is a little easier, and its numbers can't be compared with those in other write-ups.
- The plan of the second task wasn't kept. Its question and definitions were, and its rules were replaced by a neutral one.
- Whether the trained model gains as much hasn't been tested.

## Can the app find the unclear parts by itself? No

We let Gemma look at 120 real texts, find the kinds that people would sort differently, and ask about those. A stand-in person answered from people's labels in the first half. Gemma then followed the new plan on the other half (2 plans each).

| Gemma agrees with people | No questions | Close calls it makes up (the app today) | Close calls found in real texts |
|---|---|---|---|
| Complaints | **76.7%** | 74.8% | 74.9% |
| What a question asks for | 83.5% | **85.9%** | 83.7% |

- **Gemma doesn't know where it is wrong.** It makes the same mistakes each time. Only 12 of its 64 mistakes on complaints were among the texts that two separate plans sorted differently.
- **Making the plan waters answers down.** After an answer about top-ups, the plan described "money transfer" as little more than top-ups. On one plan, our own hand-written answers gave 87.0% when the plan was made from them, and 91.1% when they were added to a finished plan (87.7% without any).
- Later versions of these questions named more concrete things, but we only read them and didn't score them. `close.py` is the last one.

## What if the person corrects a few real texts? That helps

The person sees real texts with Gemma's answer filled in and corrects the wrong ones. Simulated with people's labels from the first half, with the most doubtful texts of 100 chosen by Gemma. The plan stays as it was (2 plans each, 95% interval of the change).

| Change in how often Gemma agrees with people | Complaints | What a question asks for |
|---|---|---|
| 12 texts, shown to Gemma as examples when it labels | +2.8 (+0.4 to +5.5) | +5.3 (+2.7 to +7.7) |
| **24 texts, the same way** | **+3.0** (+0.5 to +5.5) | **+7.0** (+4.4 to +9.7) |
| 12 texts, Gemma writes rules from the corrections | -2.0 (-4.1 to +0.4) | +6.5 (+4.1 to +8.7) |
| 24 texts, the same way | +1.6 (-0.5 to +3.7) | +7.5 (+4.8 to +10.2) |

- **Of 24 texts, 7 to 12 needed correcting.**
- **Rules are risky.** From one odd correction Gemma concluded that every unknown account is a personal loan.
- **This is the best case.** The texts looked over come from the same collection as the exam. Texts found online will differ more.
- We tried several ideas on the same scored half, so a final claim needs fresh data.

## What the trained models gain

One run each, checked on the same halves (293 questions, 281 complaints). Changes under about 4 points can be chance.

| | Question types | Complaints |
|---|---|---|
| As the app does it now | 79.5% | 73.0% |
| With 24 texts corrected by the person | 80.5% | 75.8% |
| 1,200 practice examples instead of 300 | 82.3% | not run |
| Both | 84.0%, but see below | not run |

In the last run the app rewrote its rules halfway and lost the 24 texts, so most examples were labelled without them.

## Gemma against Opus 5.6 as the teacher

Question types. Each planned, wrote and labelled 300 practice examples by itself, without texts from the internet. None of their questions is in the human set.

| | Gemma | Opus 5.6 |
|---|---|---|
| The teacher's own labels agree with people | 87.0% | **93.2%** |
| **The trained small model** | 81.2% | 82.6% (-3.8 to +6.5) |
| Time for the examples | 11 min | 9 min |

Gemma labelled 89.1% like people when it followed Opus's plan. Opus may know this public dataset.

**Better labels hardly reached the small model.** So we trained the same small model on real questions, labelled by people, from the same collection as the exam (none of them is in the scored half):

| Practice questions | Right |
|---|---|
| 300 made up by Opus | 82.6% |
| 293 real ones from people | 89.8% |
| 1,043 real ones from people | **95.9%** |

- **The small model can learn this task.** A bigger model isn't what is missing.
- **What is missing is practice texts that look like the real ones,** and enough of them. This is the best case, since practice and exam come from one collection.

## Faults this uncovered, all fixed

- With a Claude account as the teacher, the app couldn't write any examples: Claude refuses field names with spaces.
- The plan called the input "a question or prompt, by a user or system", and the search then brought in instructions for AI models.
- Words in one of our own questions ("sending money to others") could add an answer "other" that nobody asked for.

## Files

| File | What it does |
|---|---|
| `split.py` | splits the sets and shows the mistakes in the first half |
| `rules.py`, `show.py` | the hand-written rules and their results |
| `find_close.py`, `close.py`, `whole.py` | close calls found in real texts, and plans made with them. The table used an earlier `close.py` |
| `where.py` | answers added to a plan, against a plan made from them |
| `review.py` | the person corrects a few texts |
| `trained.py` | trains a model from a plan with and without those texts |
| `versus.py`, `label.py` | Gemma or Opus as the teacher; how well each labels. Opus uses the signed-in Claude account |
| `ceiling.py` | the small model with practice questions from people |

They need the data of [`../deberta`](../deberta/README.md).

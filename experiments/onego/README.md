# The best model from one run

**Status: 2026-12-27. Two of our exams had many wrong answers in them, so our models are better than we reported. Against the corrected exams, 900 practice texts instead of 450 gain 1.4 points in full runs of the app, so 900 is now the default. Nothing else we tried is measurably better than that.**

The rules for this work: the finished model is separate from the teacher, nobody is asked anything after the start, and no labels by people are used for training. People's answers only score the tests.

## The exams were partly wrong

The niche exams use the tags of forum posts as the right answers, and the complaints exam uses the topic that people chose for their own complaint. Many of those are wrong: "How to enable day light cycle?" was tagged *servers*, not *commands*.

Opus 5.6 looked at the texts on which the tag, the teacher and our models didn't all agree. It didn't know who had said what. It named the best answer and every other one that a careful person could defend. A few texts fit no answer and are left out.

| Right | By the old exam | Corrected | Only the judge's best answer |
|---|---|---|---|
| 6 niche subjects kept for the final check, small model (main version) | 74% | 90.4% | not counted |
| The same, `niche-accuracy` version | 75% | 91.2% | not counted |
| Complaints, small model (3 runs) | 67% | 85% | 77% |
| Complaints, Gemma | 76% | 94% | 87% |
| Question types, small model (3 runs) | 78% | 83% | 79% |
| Question types, Gemma | 83% | 91% | 87% |

- **Complaints were mostly the exam's fault.** The judge rejected 49 of the 557 topics.
- **Question types are a real weakness.** The judge rejected only 15 of 586 labels. For "What country has the largest sheep population?" two of three models said *number*.
- **How far to trust this:** it is one judge, and it may know the public question set. We hid 80 texts on which everybody agreed among the others, and it accepted all 80 answers. Texts that weren't disputed count as right without a check.

## What we tried

Seven tasks: question types and the six niche subjects for trying things out. One plan for each, all labels by Gemma, one training unless noted, average on the corrected exams. **Differences under about 1.2 points can be chance.**

| Practice | Right |
|---|---|
| 450 texts of the app, as today | 88.9% |
| 450 varied texts, none of the app's own | 88.8% |
| 900: the same 450 and 450 random others | 89.8%, 90.2% |
| 900: the same 450 and 450 that the first model got wrong or was least sure of | 90.0% |
| 900: half of each | 89.7% |
| 900 others | 90.0% |
| 900, the whole network learns instead of the upper half | 90.0% |
| 900, three quarters of it learn | 89.3% |
| 900, twice as long | 89.3% |
| 900, all of up to 8 answers in every step instead of 4 | 89.0% |
| 900, average of nine trainings | 90.0% |
| 1,400 to 2,200, a group teaches one model (three versions) | 90.2%, 90.3%, 90.6% |

On the six niche subjects only:

| Practice | Right |
|---|---|
| 450 real questions from the exam's own forums, labelled by Gemma | 90.1% |
| 1,400 to 2,200 texts, one round | 89.3% |
| 450, from another starting model (tasksource, zeroshot-v2.0) | 88.4%, 88.0% (89.0% from ours) |
| Gemma itself | 95.1% |

- **A second round on the model's own mistakes is no better than random texts.** We only used texts for which Gemma gave the same answer three times.
- **Realistic texts aren't what is missing on niche subjects.** Real questions from the same forums did no better than what the app makes and finds.
- **The group method beats 450 texts** by 1.7 points (95% range 0.5 to 2.8), but not 900 texts (0.4, range -0.4 to 1.3), and it takes about twice as long.
- **Asking Gemma again doesn't improve its labels:** 82.4% and 81.6% in another order, by the old exams. Letting it think first takes about 6 seconds for each text. Whether it then labels better isn't known: our one test of that mostly ran into its length limit.

## Full runs of the app

The trainings above share one plan and mostly the same texts. So the app also made its models from the start, on the six subjects we had kept out of all of the above. Two runs for each subject and size:

| | dnd | bikes | brewing | photo | garden | outdoors | Average |
|---|---|---|---|---|---|---|---|
| Main version, 450 (one run) | 77.6 | 97.6 | 93.8 | 88.6 | 95.1 | 86.9 | 89.9% |
| This version, 450 | 81.1 | 97.1 | 95.4 | 91.5 | 92.9 | 89.4 | 91.2% |
| This version, 900 | 87.1 | 96.2 | 96.1 | 92.7 | 92.7 | 90.7 | **92.6%** |

- **900 against 450:** 1.4 points better (95% range 0.5 to 2.2). Most of that comes from one subject, dnd. Two subjects got slightly worse.
- **900 against the main version:** 2.7 points better (1.5 to 3.8), with only one run of the main version.
- **The range covers the choice of test texts,** not the choice of subjects. Other subjects can gain more or nothing.
- **Time:** 450 took 189 seconds on average (159 to 230), and 900 took 347 (280 to 423).

## A fault this uncovered, fixed

Short texts in other languages got into the practice examples, 49 of 450 in one saved set. The search now drops texts that have more small words of another language than English ones.

## Question types: what we tried on the weak spot

The small model mixes up *thing* and *description* ("What is the fear of being loved?", "What is titanium?"). Its practice texts looked like the cause: of 52 searched texts that Gemma had labelled *thing*, it called only 4 good when we asked it whether they were real questions with one clear answer. Many were shopping searches ("car tents"). None of these three ideas is in the app:

| Idea | Question types | Six niche subjects |
|---|---|---|
| Leave out every practice text that Gemma calls bad | +1.5 (0.2 to 2.8) | -0.4 (-1.6 to 0.6) |
| The same, only for searched texts | +1.0 (-0.3 to 2.3) | +0.1 (-0.6 to 0.9) |
| Twins: change a text as little as possible until another answer is right | -1.5 (-3.0 to 0.2) | -0.1 (-1.2 to 0.9) |

These are trainings with the same plan, against 900 texts of the usual kind, with the 95% range. Question types had three trainings each, the niche subjects one or two.

- **In full runs, leaving out bad searched texts changed nothing:** 82.9% with it (84.1, 81.2, 83.4) and 82.8% without (87.0, 78.5, 82.8). It took about 30 seconds more, so we took it out again.
- **Runs differ a lot on this task,** by up to 8 points. The plan isn't why: with the seven plans we checked, Gemma itself gets 86.5% to 89.2%.
- **Letting Gemma repair its plan** with texts that it couldn't place didn't help. On question types it gained up to 1.1 points with four plans, lost 0.2 with two and lost 5.0 with one. On cooking it lost 5.5.

## The scripts

| File | What it does |
|---|---|
| `judge.py`, `judge2.py` | the corrected exams, for the niche subjects and for complaints and question types. They use the signed-in Claude account |
| `fair.py`, `together.py`, `sure.py` | scores on them, models that vote, and whether a difference is more than chance |
| `labels.py`, `votes.py` | ways for the teacher to label |
| `mixes.py`, `pool.py`, `round2.py`, `diag.py` | the practice sets |
| `twins.py`, `asksfull.py`, `plans.py` | the three ideas for question types, the full runs on them, and how good each plan is |
| `train.py`, `group.py`, `jobs.sh` | the trainings |
| `kept.sh`, `kept.py` | full runs of the app on the subjects kept for the final check, and their scores |

They need the data of [`../niche`](../niche), [`../speed`](../speed/README.md) and [`../deberta`](../deberta/README.md).

# M2: options that change with each input

**Status: the feature works; the models it makes are not good enough yet (2026-12-24).**

Until now every input got the same options. Some decisions bring their own, such as "which of these replies fits best?" or "which of these moves should I make?" The app now notices this from the sentence (16 of 16 test sentences right) and trains on examples that each have their own options.

**How the examples are made.** Gemma writes them in pairs: one list of options with two inputs that need different answers. The model can't score well by spotting which option looks right; it has to read the input. Blind labelling works as before.

## Result on questions from people

600 questions from [Cosmos QA](https://github.com/wilburOne/cosmosqa) (CC BY 4.0): everyday stories, each with a question and four answers of its own.

| The same small model (0.8B) | Right | With the story hidden |
|---|---|---|
| Guessing | 25% | 25% |
| Untrained | 45.3% (±4.0) | 16.8% |
| Trained on 300 examples from Gemma, given one sentence | 44.5% (±4.0) | 17.8% |
| Trained on 300 examples from people | **64.3%** (±3.8) | 20.0% |
| Trained on 1,200 examples from people | **71.0%** (±3.6) | 29.3% |
| Gemma (`gemma4:26b-a4b`) itself, one vote | 78.2% | |

- **The small model isn't the limit; the teacher's examples are.** The same number of human examples gained 19 points (95% interval: 15 to 23). Gemma's gained nothing (-4 to +2).
- **The app's own score can't be trusted for these tasks.** It said 83%. Gemma's stories are easy: the right answer often restates the story, while people's questions need reading between the lines. The scorecard now says so and never calls such a model "ready".
- **The human examples have an advantage:** they come from the same dataset as the exam, so they share its style. No story is in both.

## Minecraft

| | 12 hand-written situations, 3 option orders each* | The app's own exam (300) |
|---|---|---|
| Guessing | about 9 of 36 | 24% |
| Untrained | 16 | 38% |
| Trained | **23** | **53%** |
| Gemma | 32 | wrote the answers |

Gemma disagreed with itself on 23% of its own Minecraft situations, against 10% for stories. The 12 situations are a small, rough check.

*Situation 9 has the same order twice, so it has 2 different ones.

## What we learned

- **"Different" has to mean opposite.** At first many pairs had two right answers that said the same thing in other words. Asking for a second version in which the first answer is wrong cut Gemma's disagreement with itself from 20% to 10% on the exam.
- **Gemma sometimes writes one endless sentence** until its context is full, which cost about 85 seconds each time and stopped one run. Every field now has a length limit, and a bad batch is skipped.
- A run takes 33 to 38 minutes, because each example has its own options.

## Next

Real questions labelled by Gemma did close much of the gap: 58.2% with 300 and 63.7% with 1,200. Real stories with questions written by Gemma did not (38.7%). See [engines](../engines/README.md).

## Run it

These scripts belong to an older version of the app and don't run with today's. Check out commit `efeb081` first (2026-12-25, before DeBERTa replaced Kev). The `tune` step of `real.py` was added later, so then run `git checkout main -- experiments/m2` in the main folder of the repo.

Download `valid.csv` and `train.csv` from Cosmos QA's `data` folder to `data/cosmos.csv` and `data/cosmos_train.csv`.

| File | What it does |
|---|---|
| `humans.py` | prepares the 600 questions |
| `check.py` | scores a project on them, or on `minecraft12.json`, and on its own exam with the inputs hidden |
| `teacher_score.py` | scores Gemma on the 600 |
| `ceiling.py` | trains on people's examples instead of Gemma's |
| `hidden.py` | scores a model on the 600 with the stories hidden |
| `real.py` | trains on real questions, or real stories, with Gemma's answers; `tune` makes the tuning set for [engines](../engines/README.md) and [deberta](../deberta/README.md) |

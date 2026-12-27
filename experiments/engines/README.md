# Is Kev the right engine, and what holds results back?

**Status: tested 2026-12-24. Real examples help most. DeBERTa, checking one option at a time, is the best replacement for Kev we tried.** The switch was made on 2026-12-25, after [tests on new data](../deberta/README.md).

## Real messages against messages Gemma wrote

Each model trained on 300 examples and was scored on people's answers (margins about ±2 points).

| | Voice commands (858) | Bank messages (900) | Spam (800) |
|---|---|---|---|
| **Kev**, Gemma wrote and labelled | 90.7% | 91.3% | 91.5% |
| **Kev**, real messages, Gemma labelled | 90.4% | 93.6% | **96.8%** |
| **Kev**, real messages, people labelled | 94.2% | 94.6% | 98.1% |
| **DeBERTa**, Gemma wrote and labelled (repeat) | 90.9% (90.8%) | 91.0% | 93.6% (92.8%) |
| **DeBERTa**, real messages, Gemma labelled | **93.6%** | **96.0%** | 96.2% |
| **DeBERTa**, real messages, people labelled | 94.3% | 96.3% | 97.2% |

Gemma's labels on the real messages matched people's 93.0%, 97.7% and 95.0% of the time. **Gemma labels well; its writing is the weaker part.**

## Questions about stories, where the options change each time (600 from Cosmos QA)

| Practice examples | Gemma's labels match people's | Kev (untrained: 45.3%) | DeBERTa |
|---|---|---|---|
| 300 real questions, people's answers (repeat) | | 64.3% | **68.0%** (66.0%) |
| 1,200 real questions, people's answers | | 71.0% | **75.7%** |
| 300 real questions, Gemma's answers | 86.0% | 58.2% | **61.0%** |
| 1,200 real questions, Gemma's answers | 86.2% | 63.7% | **66.5%** |
| 300 real stories, Gemma wrote the question and options | | 38.7% | not run |
| The same, with give-aways removed | | 33.8% | 42.5% |

- **Real stories aren't enough. The questions and options have to be real too.**
- In Gemma's options the right answer was the longest 73% of the time and shared the fewest words with the story 86% of the time (about 26% each in people's questions). Our prompt caused part of that. **Removing both give-aways did not help.**

## Other models

All are small, open and pretrained, and were fully retrained on the same examples Kev had.

| Trained on Gemma's 300 | Commands | Bank | Spam | Stories (people's 300) |
|---|---|---|---|---|
| Kev 0.8B, all options in one input | 90.7% | 91.3% | 91.5% | 64.3% |
| **DeBERTa large (435M), one option at a time** | 90.9% | 91.0% | **93.6%** | **68.0%** |
| DeBERTa base (184M), one option at a time | 89.2% | 90.2% | 89.2% | 56.0% |
| GLiNER2.5-Decide | **91.3%** | failed | 84.8% | 45.7% |
| Laya | 89.0% | 90.3% | not trained | 41.0% |
| ModernBERT large | 87.6% | 85.9% | failed | 49.8% |

Checking one option at a time matters: DeBERTa large with all options in one input got only 89.6% on commands and 54.8% on stories.

"Failed" means training collapsed and the model gave no better than a guess. GLiNER also collapsed on real bank messages, even at half the learning rate. We did not tune these models further, so this doesn't show they can't work.

## Cost of DeBERTa

- **Training:** 3 to 6 minutes for 300 examples on one V100, about the same as Kev. It used up to 14 GB; smaller steps need less, and we haven't looked for the minimum.
- **Without a GPU** (8 threads): 1.3 s per message with 10 options, 3.9 s with 30. The base size takes 0.34 s and 1.0 s. Time grows with the number of options.
- **English only.** Licence: MIT.

## How sure is this?

- DeBERTa beat Kev in 11 of 14 like-for-like comparisons, but most gaps are within the margins and most cells are a single run.
- The real messages come from the same collections as the exams (no text is in both). **Examples found online will probably help less.**
- These exams have now been used several times to choose between models. A final claim needs fresh data.
- DeBERTa's settings (8 passes, 4 for bank and the 1,200 sets) were chosen before the runs, not tuned.

## Next

1. Replace Kev with DeBERTa large, and offer the base size for computers without a GPU.
2. Look up real examples online, have the teacher label them, and only write examples when nothing real turns up.

## Run it

These scripts belong to an older version of the app and don't run with today's. Check out commit `efeb081` first (2026-12-25, before DeBERTa replaced Kev). `cpu.py` and the `tune` step of `real.py` were added later, so then run `git checkout main -- experiments/engines experiments/m2` in the main folder of the repo.

Download the models into the Hugging Face cache first (names at the top of `bench.py`). M1's projects and data, and M2's Cosmos files, must exist.

| File | What it does |
|---|---|
| `bench.py` | trains and scores one model on one set |
| `real_sets.py` | makes the sets of real messages |
| `cpu.py` | the time per message without a GPU |
| [`../m2/real.py`](../m2/real.py) | makes the story sets, and the one that every story model tunes on (`python3 real.py tune`) |

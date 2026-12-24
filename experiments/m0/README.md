# M0: can one sentence become a better local decision model?

**Status: running (started 2026-12-24).**

**Task:** "Sort messages from bank customers by what they want help with", with 30 options, several easy to confuse.

**How it works**
1. `teacher.py` uses `gemma4:26b-a4b` through Ollama to describe each option, write practice messages and label each one three times without seeing its earlier answers.
2. `build.py` removes near-copies and makes the training and tuning sets.
3. `train.sh` fine-tunes [Kev-0.8B](https://github.com/jaredpalmer/kev) on one V100 per run. The best run is chosen on the tuning set.
4. `score.py` scores it on 900 messages written and labelled by people ([CLINC150](https://github.com/clinc/oos-eval), CC BY 3.0). Kev's documentation says it was never trained on this dataset.

**Results so far**

| Model | Correct on the human exam | Handles alone at 95% accuracy |
|---|---|---|
| Untrained, option names only | 78.2% (±2.7) | 61% |
| Untrained, with the teacher's descriptions | 83.3% (±2.4) | 48% |
| Trained | pending | pending |
| Teacher (`gemma4:26b-a4b`), for comparison | 94.2% (±1.5) | not measured |

`nohead.py` confirms the loaded model has no text output layer and can't generate text.

**Run it:** `./fetch.sh`, then `python3 prep.py`, `python3 teacher.py write 1360`, `python3 teacher.py label`, `python3 teacher.py exam` and `./train.sh`. It expects an Ollama container named `ollama` and two GPUs.

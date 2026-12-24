# M0: can one sentence become a better local decision model?

**Status: complete (2026-12-24).**

**Task:** "Sort messages from bank customers by what they want help with", with 30 options, several easy to confuse.

**How it works**
1. `teacher.py` uses `gemma4:26b-a4b` through Ollama to describe each option, write practice messages and label each one three times without seeing its earlier answers.
2. `build.py` removes near-copies and makes the training and tuning sets.
3. `train.sh` fine-tunes [Kev-0.8B](https://github.com/jaredpalmer/kev) on one V100 per run. The best run is chosen on the tuning set.
4. `score.py` scores it on 900 messages written and labelled by people ([CLINC150](https://github.com/clinc/oos-eval), CC BY 3.0). Kev's documentation says it was never trained on this dataset.

## Result

**Yes. Training raised accuracy on 900 real messages from 83.3% to 91.4%.** The gain is 8.1 points (95% interval: 5.9 to 10.3). The model never saw a human-labelled example of this task.

| Model | Correct on the human exam | Handles alone at 95% accuracy* |
|---|---|---|
| Untrained, option names only | 78.2% (±2.7) | 61% |
| Untrained, with the teacher's descriptions | 83.3% (±2.4) | 48% |
| Trained on 300 examples | 88.0% (±2.1) | 84% |
| **Trained on 1,177 examples** | **91.4% (±1.8)** | **91%** |
| Teacher (`gemma4:26b-a4b`), for comparison | 94.2% (±1.5) | not measured |

*The cutoff is found on the exam itself, so these are best cases, useful for comparing rows. With a plain 70% confidence cutoff, the trained model handled 87% of messages and got 96.0% of those right.

- **More data helped.** Going from 300 to 1,177 examples added 3.4 points (1.8 to 5.2). The larger set also used a higher learning rate, so not all of that is due to data.
- **The hands-off score was close to the truth.** The model matched the teacher on 93.3% of tuning examples (150 examples, ±4) and scored 91.4% with real people's labels.
- **Remaining mistakes** are mostly between close pairs, such as "freeze account" and "account blocked".

**Cost on two V100s**

| Step | Time |
|---|---|
| Write 1,360 messages | 7 min |
| Label each three times | 10 min |
| Train on 1,177 examples, two passes | 41 min (one GPU, about 4 GB of memory) |

The trained part is a 63 MB file on top of the base model.

**Speed-up package:** `flash-linear-attention` works on V100s and cut time per example from 0.94 s to 0.64 s in a short test, with identical loss. It needs `triton==3.7.1` and a C compiler, and its first run is slow while it compiles. The ready-made `causal_conv1d` build doesn't support V100s. That step takes only about 6% of the time.

## Running it without a GPU

The trained model (1,177 examples) ran on 4 cores of a 2014 server CPU (Xeon E5-2699 v3) with the GPU hidden. Not yet tried on a real laptop.

| Setup | Input length | Time per decision | Peak memory | Correct (same 300 exam messages) |
|---|---|---|---|---|
| Options with descriptions | 507 tokens | about 3.2 s | 5.6 GB | 92.0% (scored on GPU; CPU gave the same answer on 20 of 20) |
| Option names only | 145 tokens | about 1.1 s | 5.5 GB | 89.7% |
| Option names only, simple 8-bit compression | 145 tokens | about 1.0 s | 8.6 GB while loading | 81.0% |

- **Time depends mostly on input length,** and with 30 options most of the input is the option list.
- **Names only is about three times faster** and costs 2.3 points (0.3 to 5.0), even though this model was trained with descriptions. Training with short options may close the gap; not tested.
- **PyTorch's simple 8-bit compression isn't worth it:** 8.7 points less accurate (5.3 to 12.3) and barely faster on short inputs.
- Other jobs were using the server, so times are approximate. Script: `cpu.py`.

**Limits:** one task, one dataset, one random seed. CLINC150 is public, so the teacher may have seen it before. The option names were given, not invented by the teacher.

`nohead.py` confirms the loaded model has no text output layer and can't generate text.

**Run it:** `./fetch.sh`, then `python3 prep.py`, `python3 teacher.py write 1360`, `python3 teacher.py label`, `python3 teacher.py exam` and `./train.sh`. It expects an Ollama container named `ollama` and two GPUs.

# Progress log

Newest first.

## 2026-12-24

- **M1 works: one sentence in, trained model and scorecard out, with no input.** `local-decider make "..."` plans the task, writes and labels its own examples, trains, calibrates and takes an exam. Killed with `kill -9` during training, it left nothing running and carried on from the same place. Results so far, checked on examples written and labelled by people:

  | Sentence (shortened) | Mode | Before training | After | The app's own score |
  |---|---|---|---|---|
  | Sort voice commands into 10 areas | quick, 14 min | 89.9% | **92.3%** | 91.7% |
  | Tell me if a text message is spam | quick, 15 min | 53.9% | **84.3%** | 86.7% |
  | Sort bank messages into 30 topics (M0's exam) | full, 54 min | 84.2% | **92.6%** | 90.0% |
  | Rate how formal a piece of writing is | quick, 25 min | 0.47* | **0.62*** | no equivalent |

  *Agreement with people's ranking, where 1 is perfect.
  - **The app's own score is now close to the real one.** Its exam uses different situations from practice and is messier and trickier on purpose.
  - The teacher no longer loses its place: labels overrule the writer on 8% of bank messages, down from 26% in M0.
- **A stronger teacher makes a better small model.** With Opus 5.6 as teacher the 0.8B model averaged 94.2% over two runs, against 91.1% with Gemma. Just 300 Opus examples reached 92.3%. The model's score on its own tuning examples was too optimistic, though: 99–100%. [Details](experiments/m0/README.md#does-a-stronger-teacher-help-opus-56-against-gemma).
- **The trained model runs without a GPU.** On 4 older CPU cores it used 5.6 GB of memory and took about 3 seconds per decision, or about 1 second with option names only. [Details](experiments/m0/README.md#running-it-without-a-gpu).
- **Licence added:** Apache-2.0.
- **M0 passed: the idea works.** A 0.8B model trained only on teacher-written examples went from 83.3% to **91.4%** on 900 human-labelled messages. It now handles far more messages with confidence. [Full results](experiments/m0/README.md).
  - Training used about 4 GB of GPU memory and took 41 minutes on one V100.
  - `flash-linear-attention` works on V100s and cuts training time per example by about a third.
- **M0 started.** Testing the full loop on 30 bank-message categories, scored on 900 human-labelled messages.
  - Untrained 0.8B model: 78.2%. With the teacher's option descriptions: 83.3%.
  - Confirmed the model has no text output layer.
  - The teacher wrote 1,360 practice messages in about 7 minutes and labelled each one three times in about 10 minutes, on two V100s.
  - The teacher itself scores 94.2% on the human exam, so its labels are good enough to learn from.
  - Blind relabelling corrected 353 of the 1,360 messages. In about a third of the 20-message batches the teacher lost its place and wrote messages for the wrong category. **Relabelling is essential, not optional.**
  - The first training attempt ran out of memory on a 16 GB GPU. Batch size 2 with checkpointing uses about 4 GB.
- **Teacher chosen.** Compared five local models. `gemma4:26b-a4b` tied on labelling and was about five times faster than `gpt-oss:120b` on our hardware.
- **Design settled.** Fully local, hands-off, account sign-in, and a decision layer instead of a text layer.
- **First spec written.**

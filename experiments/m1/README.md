# M1: one sentence in, a trained model and scorecard out

**Status: works from the command line with Ollama as the teacher (2026-12-24).** The code is in [`local_decider/`](../../local_decider).

## Result

Every run got one sentence and nothing else. The models were then checked on examples written and labelled by people, which the app never saw.

| Task | Before | After | Own score | Decides alone | Right when alone | Names only | Minutes |
|---|---|---|---|---|---|---|---|
| Sort voice commands into 10 areas (858 real examples) | 86.1% | **90.7%** | 93.0% | 85% | 97.0% | 90.1% | 20 |
| The same, second run | 78.4% | **91.3%** | 91.3% | 81% | 96.0% | 90.6% | 20 |
| Tell me if a text message is spam (800) | 60.3% | **91.5%** | 83.7% | 57% | 97.6% | not offered | 18 |
| The same, second run | 57.5% | **87.3%** | 86.0% | 21% | 98.8% | not offered | 18 |
| Sort bank messages into 30 topics (900, M0's exam) | 84.1% | **91.3%** | 89.0% | 84% | 96.8% | 90.0% | 29 |
| Rate how formal a piece of writing is (600) | 0.53 | **0.61** | none | | | | 29 |

- "Before" is the same small model with the app's option descriptions but no training.
- "Own score" is what the app's scorecard reports. It has no human labels to go by.
- "Decides alone" is the share of real examples where the model was confident enough not to ask for review. The aim is to be right on 95% of those.
- "Names only" is the faster form used without a GPU.
- Formality is a rating, so it shows how well the order agrees with people's ratings (rank correlation; 1 is perfect).
- Margins are about ±2 points. All runs used quick mode: 300 practice examples, `gemma4:26b-a4b` as teacher, two V100s.

**The second commands run is a repeat.** At first it reached only 88.9% and was never sure enough to decide alone. The plan review had added a rule to "assign all that apply", which a one-answer model can't follow, and the teacher then disagreed with itself on 40% of examples. The app now blocks such rules. The other rows were made just before that fix, which wouldn't have changed their rules.

## What we learned

- **The app's own score can be trusted more than in M0.** Its exam uses situations the model never practised on, and is trickier and messier on purpose. M0's self-scores ran 2 to 5 points too high.
- **Four times the examples made little difference.** Full mode (1,200 examples) scored 91.8% on the commands against 92.3% for quick mode, and 92.6% on the bank task against 91.3%. Different code versions, so treat this as a rough guide.
- **Asking for ten texts at a time, each under a key that repeats its answer, stops the teacher losing its place.** In a like-for-like test on M0's bank task, blind labels disagreed with the writer on 10% of texts, down from 27%.
- **How the teacher reads the sentence matters more than training settings.** One plan decided that playing music on a kitchen speaker is "smart home". That cost about 1.5 points however the model was trained (`ablate.py`).
- **Blind checks catch the teacher misunderstanding us.** It took "plain situations" for a spam message to mean ordinary messages, so half the spam examples weren't spam. The app now checks every situation and tops up answers that come out short. Spam accuracy went from 84.3% to 87.4%, then to 91.5% and 87.3% in two runs once the request was reworded.
- **Small models can read option names only, if they practised it.** On the bank task that takes 1.0 s per decision instead of 3.6 s on four processor threads, for about 1 point of accuracy. Without practising it, the cost was 3.7 points.
- **A reviewer model fixes meaning but breaks structure.** It turned a scale into unordered options and added "other" to a list the sentence spelled out. Code now enforces those rules. It also deleted a question the sentence asked for, so the app now double-checks every dropped question.
- **The cutoff for deciding alone needs about 200 tuning examples.** With 100, one run let the model decide 97% of cases alone and it got only 91% of them right (`cutoffs.py`).

## Two questions in one sentence

"For each restaurant review, say whether it is mainly about food, service or price, and whether the customer is angry" now gives two separate questions. A small run (80 practice examples) matched the teacher on 97% of each (±5). It has not been checked against people's labels.

## Stopping and resuming

A run was killed with `kill -9` during training. The training process ended with it, and `resume` went straight back to training with every example kept. An automated test kills a run after every few teacher requests and checks that the result is identical to an uninterrupted one. A stop during training repeats the training step (4 to 18 minutes).

## Limits

- The four tasks use public data that the teacher may have seen before.
- While developing, we looked at the spam and commands results, including mistakes on people's examples. No prompt was written from those examples, but these two tasks are not a fully independent test. The bank messages are M0's exam, so they aren't either.
- The spam messages are from around 2005 and half are spam, which is far more than in real life.
- The commands check covers ten of the dataset's eighteen areas.
- Results move by a point or two between runs, because the teacher plans the task differently each time.
- Not built yet: retraining on mistakes, importing real examples, other teachers, and the local API.

## Run it

These scripts belong to an older version of the app and don't run with today's. Check out commit `efeb081` first (2026-12-25, before DeBERTa replaced Kev).

```bash
mkdir -p data && cd data
curl -fsSLo sms.zip https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
curl -fsSLo massive.tar.gz https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz
curl -fsSLo formality.csv https://huggingface.co/datasets/osyvokon/pavlick-formality-scores/resolve/main/test.csv
cd .. && python3 humans.py
./queue.sh 0 "my-spam|quick|spam|1|Tell me if a text message is spam."
python3 table.py my-spam
```

`env.sh` uses the engine installed for M0 (`venv-fast`, see [M0](../m0/README.md)). The app's own engine works too: set `LOCAL_DECIDER_ENGINE` to its Python before you load `env.sh`. `python3 -m local_decider setup` installs it, in this version as `~/.local/share/local-decider/engine/kev/.venv/bin/python`. The data: [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (CC BY 4.0), [MASSIVE](https://github.com/alexa/massive) (CC BY 4.0), [Pavlick formality scores](https://huggingface.co/datasets/osyvokon/pavlick-formality-scores) (CC BY 3.0) and [CLINC150](https://github.com/clinc/oos-eval) (CC BY 3.0).

| File | What it does |
|---|---|
| `humans.py` | prepares the human-labelled sets |
| `queue.sh`, `final.sh` | make projects and check them |
| `check.py`, `table.py` | compare a project's own score with the real one |
| `ablate.py`, `short.py`, `cutoffs.py` | the side experiments above |

# Replacing Kev with DeBERTa

**Status: done, 2026-12-25. DeBERTa is the app's engine now.** It was ahead on two of four new tests, level on one, and about 2 points behind on one.

## New tests, labelled by people

None of these had been used while building the app. Both engines learned from the same 300 practice examples, labelled by Gemma. Gemma also wrote them, except for the stories, which are real questions.

| Checked on | Kev | DeBERTa large | DeBERTa base | Gemma itself |
|---|---|---|---|---|
| Questions about stories, options change each time (600) | 56.5% | **63.7%** | not run | not run |
| The same, with practice answers from people | 60.0% | **70.7%** | not run | |
| YouTube comments: spam or not (600, average of 2 runs) | 91.2% | **93.0%** | 92.5% | 85.0% |
| Complaints to a US agency: 9 topics (557, average of 3 runs) | **68.0%** | 65.9% | 62.7% | 76.3% |
| How polite: agreement with people's ranking (600, 1 is perfect) | 0.27 | 0.28 | not run | 0.29 |

- **Complaints is a real weak spot** (see the next section for the reason). Kev was ahead in all three pairs of runs. The gap is 2.1 points, and chance in which complaints were picked could explain anything from 4.4 behind to 0.2 ahead.
- 46 of the 603 complaints were left out for both engines, because they are longer than 3,000 characters and one or both refuse them.
- The politeness result is poor for everyone, Gemma included. A sentence like "How polite is this?" isn't enough to match one group's scores.

## What holds complaints back: the practice examples, not DeBERTa

Measured 2026-12-26 on the same 557 complaints, one run each unless noted. "People's" means that the topic is the one the writer of the complaint chose.

| Practice examples | Right |
|---|---|
| 300 written and labelled by Gemma (average of 3 runs) | 65.9% |
| 300, of which 251 real, labelled by Gemma | 68.9% |
| 297 real ones, people's topics | 75.6% |
| 999 real ones, people's topics | **77.9%** |
| Gemma itself, without any training | 76.3% |

- **The same small model gains 10 to 12 points from better examples.** It then does as well as Gemma, its teacher.
- **300 good ones do most of it.** Going to 999 added 2.3 points, which can be chance (-0.5 to +5.2).
- **The answers seem to matter more than the texts here.** Real texts labelled by Gemma gained only 3 points. The two sets differ in more than their labels, so this isn't proof.
- We don't know what limits it at about 78%. People choose the topic of their complaint themselves and some choices are debatable, so 100% can't be reached.
- This is the best case: practice and exam come from the same archive. Texts that share 40% or more of their words with an exam text were left out, because many people send the same template letter.
- Training on real complaints is slow because they are long: 29 minutes for 297 and 45 for 999, on one V100 each.

## The app's own score can be far too high

| | The app said | On people's labels | Right when it "decides alone" (aim: 95%) |
|---|---|---|---|
| YouTube comments | 93% | 93% | 94 to 97% |
| Complaints | 83% | 65% | 75 to 79% |

Both engines have this problem. The app's exam is written by Gemma, and Gemma's complaints are clearer than real ones. **Until the exam uses real examples, don't trust the score on messy text.** That is the reason for the next step, finding real examples online.

## The old tests

Trained on 300 examples written by Gemma (stories: 300 from people). Margins are about ±2 points, ±4 for stories.

| | Kev | DeBERTa large | DeBERTa base |
|---|---|---|---|
| Voice commands, 10 areas | 90.7% | **91.5%, 91.3%** | 90.0% |
| Bank messages, 30 topics | 91.3% | **92.4%** | 90.8% |
| Spam texts | 91.5% | **92.4%, 94.1%** | 88.5% |
| Stories | 64.3% | **69.3%, 68.0%** | 57.3% |

## What it needs

| | Large | Base |
|---|---|---|
| Least graphics memory that trained (capped on a V100, longest texts included) | 4 GB (3.5 failed) | 2 GB |
| What the app asks for, to leave room | 6 GB | 3 GB |
| Training on 300 examples, 16 GB card | 2 to 8 minutes | 1 to 2 minutes |
| The same with only 6 GB (voice commands) | 20 minutes instead of 4; 91.0% right | not timed |
| One decision without a graphics card, 8 threads: 2 / 10 / 30 options | 0.6 / 1.7 / 3.7 s | 0.2 / 0.5 / 1.2 s |
| With option names only: 10 / 30 options | 1.1 / 2.4 s | 0.4 / 0.8 s |

**Training without a graphics card works** with the base size: 300 YouTube comments took 17 minutes on 8 threads of a server processor. The run was killed halfway and carried on from its last save. More options take longer: we estimate up to an hour for 10 options. Not tried on a laptop.

Installing takes 6.5 GB with an NVIDIA card and 0.9 GB without, plus 0.8 GB for the large model or 0.4 GB for the base one.

## What we learned while building it

- **Not every option is needed in practice.** Comparing the right answer with 9 others, different each time, was a third faster on 30 topics and no worse: 92.4% in 276 seconds, against 92.1% in 409 seconds with all options. The faster run even went through the examples 8 times, the other one 4 times. A run with only 7 others and 5 times through the examples took 143 seconds and got 90.1%. Each is a single run.
- **Half of the practice examples leave out the option descriptions.** The model can then run on names alone, which is about a third faster. That gave 92.1% on voice commands and 90.9% on bank messages, against 90.9% and 92.7% with the descriptions.
- **Little memory costs time, not quality.** The app splits the work, then recomputes, then moves part of the training state to ordinary memory.
- **Texts over 1,024 tokens (about 750 words) get an error.** Nothing is cut silently.
- Gemma once repeated itself until its limit and ended a whole run. A bad batch is now skipped.

## Not measured

- Languages other than English. The model is English only.
- Real cards with 4 to 12 GB. The memory was capped on a 16 GB card.
- Ordinary laptops, Macs and AMD cards.

## Run it

Files needed: M1's and M2's data, and these in `data/fresh`:

| File | Where it comes from |
|---|---|
| `cfpb/2025.zip` | [complaint archive](https://www.consumerfinance.gov/data-research/consumer-complaints/), [July and August 2025](https://files.consumerfinance.gov/f/documents/CCDB_Export_12_July_2025_through_August_2025.zip) (public domain) |
| `yt/yt.zip` | [YouTube Spam Collection](https://archive.ics.uci.edu/dataset/380/youtube+spam+collection) (CC BY 4.0) |
| `polite/stack.zip` | [Stanford Politeness Corpus](https://convokit.cornell.edu/documentation/stack_politeness.html), the Stack Exchange half (CC BY 4.0) |
| `trec/train_5500.label` | [TREC questions](https://cogcomp.seas.upenn.edu/Data/QA/QC/train_5500.label) (Li and Roth, 2002) |

The scores of Kev also need the old app: `mkdir -p data/kev-app && git -C ../.. archive efeb081 local_decider | tar -x -C data/kev-app`.

| File | What it does |
|---|---|
| `compare.py`, `jobs.sh`, `show.py` | the old tests: one run, a queue of runs, the results |
| `humans.py`, `fresh.py`, `ceiling.py` | the new tests: make the sets, score an engine, score Gemma |
| `kev_stories.py` | Kev's numbers for the stories |
| `complaints.py` | practice on real complaints with the topics people chose |
| `memory.py`, `cpu.py` | the least graphics memory; speed without a graphics card |
| `borrow.sh` | runs a command with Ollama's models unloaded, then puts them back |

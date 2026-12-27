# A much faster run

**Status: in the app since 2026-12-26, as `--mode fast`, which is now the default.** A whole run, from the sentence to the finished model, took 13 to 30 minutes on our server. With the 26B Gemma it now takes about 3, with the same accuracy. With 300 examples instead of 450 it takes about 2.

Everything was measured in the app itself, with the search and all loading. Two V100 cards with 16 GB each. "Right" is on texts that people labelled.

| Seconds for a whole run | Question types | Spam comments | Complaints |
|---|---|---|---|
| Old way, 26B Gemma | 1,279 | 1,278 | 1,817 (without the search) |
| Fast, 26B Gemma | 155 (8.3 times faster) | 156, 173 (7.8) | 177 (10.3) |
| **Fast, 26B Gemma, 300 examples** | **138 (9.3)** | **114 (11.2)** | **122 (14.9)** |
| Fast, 4B Gemma | 160 (8.0) | 161, 120 (9.1) | 173, 174 (10.5) |
| Fast, 4B Gemma, 300 examples | 133 (9.6) | 112 (11.5) | 132 (13.8) |
| Fast, Opus 5.6 through an account | 162, 191 (7.2) | 120 (10.6) | not run |

**With 300 examples the three tasks together took 374 seconds instead of 4,374: 11.7 times faster.** With 450 it is 8.8 times. Question types stayed below 10 times with every teacher.

| Right | Question types | Spam comments | Complaints |
|---|---|---|---|
| Old way, 26B Gemma | 78% | 88 to 93% | 65 to 67% |
| Fast, 26B Gemma, average of 6 to 8 runs | 79% | 90% | 67% |
| Fast, 26B Gemma, 300 examples, one run | 77% | 93% | 65% |
| Fast, 4B Gemma, average of 3 or 4 runs | 74% | 90% | 64% |
| Fast, 4B Gemma, 300 examples, one run | 73% | 86% | 60% |
| Fast, Opus 5.6 | 91% (2 runs) | 89% (1 run) | not run |

The 26B teacher is `gemma4:26b-a4b-it-qat` in the fast runs (16 GB) and `gemma4:26b-a4b` in the old ones (24 GB). The 4B one is `gemma4:e4b`.

**Smaller computers**, with the 4B Gemma as teacher on our cards: with 6 GB of a card for training, a run took 179 seconds (comments, 88%). With training on 16 processor cores it took 7 minutes (comments, 86%) and 12 minutes (question types, 68%).

## What makes it faster

| Change | Why it helps |
|---|---|
| **One pile of 450 examples instead of three sets with 800** | The model trains three times on two thirds of the pile and answers the other third. So every example is practice and exam, and no answer comes from a model that saw the example. The finished model is the average of the three. |
| **Each example is labelled once instead of three times** | The small model evens out single mistakes. |
| **The lower half of DeBERTa stays as it is** | Its output is worked out once and kept, so each training step only runs the upper half. |
| **Quicker attention** | The library multiplies every word with 512 relative positions. A text of 60 tokens has only 119. The result is the same. |
| **Plain lines instead of strict JSON** | Ollama checks a strict format on the processor, word by word. Labelling took 2 to 5 times longer with it, at about the same quality. The app checks the lines and falls back to JSON. |
| **Many requests at once, up to 16** | The app finds out how many Ollama does. |
| **No guessing ahead** | `gemma4:e4b` and `gemma4:12b` come with a small model that guesses the next words. With many requests at once that made `e4b` 4 times slower (60 against 238 to 304 tokens a second), so the app turns it off. |
| **The teacher isn't loaded twice** | Ollama loads a model again if a request has another thread count or guessing setting. That cost 13 seconds. |
| **Things happen at the same time** | The search begins from the first draft of the plan, each batch is labelled as soon as it is written, and the small model loads meanwhile if there is room. A slow batch holds up nothing. |

## Settings for Ollama that matter

The timings above are with these. They are settings of the program under Ollama and not documented by Ollama itself, so they may stop working.

```bash
OLLAMA_NUM_PARALLEL=8            # 16 for a 4B model. Check with `ollama ps` that it says 100% GPU
LLAMA_ARG_CACHE_RAM=0            # don't keep old prompts: reads 65% faster
LLAMA_ARG_CTX_CHECKPOINTS=0
LLAMA_ARG_BACKEND_SAMPLING=1     # pick words on the graphics card: writes about 45% faster
```

**All of the teacher has to fit on the graphics cards.** With only 3% of it on the processor, requests took several times longer. With 32,768 tokens for each request, `gemma4:26b-a4b` (24 GB) stops fitting on our two cards at 3 requests at once, and `gemma4:26b-a4b-it-qat` (16 GB) still fits at 8. The app now loads a teacher again if part of it is on the processor although there is room.

Before we had them, the same runs with the 26B teacher took 210 to 294 seconds. That was also an earlier version of the app, so not all of the difference comes from the settings.

## What we looked for and didn't find: 95% on everything

**Nothing we tried gets every task to 95%.** In the app, the best average on question types is about 91%, on comments about 90%, and on complaints about 67%. In the first trial of the idea (`sprint.py` and `rotate.py`), Opus 5.6 got further on two of them: 91.0, 93.5 and 94.7% on comments, and 74.3% on complaints with one set of examples.

- **The small model isn't what limits it.** With 1,043 real questions labelled by people it reaches 95.9% ([rules](../rules/README.md)). The examples and labels are what is missing.
- **The teacher makes the difference on question types.** Opus 5.6 gave 90.6 and 91.1%, the 26B Gemma 79% on average, the 4B one 74%.
- **How the plan words the answers matters a lot.** With the same texts and labels, other wording alone moved question types from 77.1 to 83.4%. With a plan by Opus, the 4B Gemma reached 85.3% twice. Mixing several wordings didn't help, and neither did letting Gemma make notes before it plans.
- **More examples of the same kind don't help.** 900 were no better than 450. With 200, 300 and 450 the average over six sets was 80.7, 83.0 and 84.2%.
- **The app's own score is too high,** most of all when the teacher wrote everything: on complaints it said 87 to 92% where people's labels say 64 to 67%.

## How sure is this?

- The old times are one run each. Runs of the same task differ by up to 40 seconds and up to 8 points.
- These three tasks were also used to choose the settings, so the accuracy on a new task may be a little lower.
- The exam's own collections were kept out of the search. The old complaints run with the search had used texts from the exam's collection, so its fair comparison is the run without the search.
- One run took 580 seconds, because Ollama had put part of the teacher on the processor. It isn't in the averages. The app now notices this at the start and loads the teacher again. That is tested with a stand-in only.

- **On our everyday Ollama** with the same settings and 32,768 tokens for each request, three runs on question types took 208, 186, 189 seconds and got 79.7, 68.6, 75.6% right. That is slower and a little less accurate than the runs in the tables. The last one includes about 17 seconds for loading the kept teacher again. The lowest score came from a run in which the search found real examples for only 4 of the 6 answers, so the teacher wrote them all.

## The scripts

- `app.py` runs the app itself and scores the model on people's labels. `sprint.py` is the first trial of the whole idea, and `said.py` holds the three sentences.
- `rotate.py`, `fast.py`, `attention.py`, `prof.py`: training. `learner.py` is the half of `sprint.py` that trains.
- `label.py`, `free.py`, `read.py`, `scale.py`, `llama.py`, `plantime.py`, `opus.py`: how fast and how well teachers read, write and label. `local_schema.py` holds the request that `free.py` and `llama.py` time.
- `planner.py`, `swap.py`, `relabel.py`, `mistakes.py`: where the mistakes come from. `show.py`, `labels_show.py` print results.
- `batch.sh` borrows the graphics cards for a file of commands and loads the pinned teacher again. `server.sh` starts a second Ollama.

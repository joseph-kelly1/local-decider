# Several requests to the teacher at once

**Status: in the app since 2026-12-26.** With 4 requests at once, Gemma does the same work 1.5 times faster and labels as well as before. The app finds out by itself how many Ollama does at once.

The app used to send an account 4 requests at once but Ollama only one. Writing and labelling are most of a run, so we measured what Ollama could gain. Gemma 4 (`gemma4:26b-a4b`), two V100 16 GB cards, Ollama 0.40.24, two rounds each in a different order.

| Requests at once | 1 | 2 | 4 |
|---|---|---|---|
| The same work, seconds | 89, 87 | 68, 67 | **58, 58** |
| Speed | 1 | 1.3 times | **1.5 times** |
| Writing 80 questions, seconds | 24 | 17 | 14 |
| Labelling 293 short questions, seconds | 34 | 25 | 21 |
| Labelling 100 long complaints, seconds | 30 | 25 | 23 |
| Graphics memory at the highest, both cards | 25.0 GB | 25.6 GB | 26.7 GB |
| Questions labelled like people (293) | 253, 253 | 249, 249 | 251, 257 |
| Complaints labelled like people (100) | 79, 79 | 79, 80 | 79, 79 |
| Written questions that fit the answer they were meant for (80) | 72, 72 | 72, 70 | 72, 75 |

- **Quality is level.** The differences go both ways and are within chance. No request failed, and all 80 written questions were usable and different in every round.
- **One at a time repeats exactly; several at once doesn't.** The labels were still the same on 98 to 99% of the questions and 97 to 100% of the complaints. Most written questions come out in other words.
- **Long texts gain least** (1.3 times with 4 at once).
- **It only works if Ollama allows it** (`OLLAMA_NUM_PARALLEL`). If it is set to one, extra requests wait in line: writing took 23.9 seconds, against 23.5 and 23.9. So sending 4 costs nothing there, and gains nothing.

## A whole run

Spam comments, the same plan and situations as an earlier run, everything written by Gemma. Our Ollama now does 2 at once, which is what fits with its 32,768 tokens of context. One run each.

| | Before, one at a time | Now, two at once |
|---|---|---|
| Writing and labelling the three sets | 675 s | **485 s** (1.4 times faster) |
| The whole run | 16 minutes | **13 minutes** |
| Requests to Gemma | 216 | 216 |
| Trained model on 600 comments labelled by people | 93.3%, and 92.7% trained again | 92.8% |

## How the app finds the right number

Ollama does one request at a time unless it is told otherwise, and doesn't say what it was set to. Always sending 4 would be a bad idea: on a slow computer the ones in line could run into the time limit, and up to three are wasted whenever a set is finished.

Its replies do show it. The time that a reply doesn't account for (total, less loading, reading and writing) is time spent waiting. The app starts with 2 requests, judges four replies together, and goes to 4 or down to 1.

| What Ollama does at once | Sent | Waiting, as a share of the work (four replies together) |
|---|---|---|
| 4 | 4 | 0.07 to 0.28 |
| 2 | 4 | 0.56 to 1.32 |

The limit is 0.4. A first version judged single replies and wrongly went back to 2 when Ollama did 4 (64 seconds instead of 58): reading a long text in holds the other requests up for a moment.

## A larger context can stop it from fitting

Ollama reserves the context once for every request it allows. The app asks for 8,192 tokens, which is fine. With 32,768 tokens on our two 16 GB cards:

| Requests Ollama allows | Part of Gemma on the cards | Speed of one request |
|---|---|---|
| 2 | all | 95 tokens a second |
| 4 | 97% | 52 and 63 tokens a second |

## Not measured

- A whole run with 4 at once.
- Other teachers, a single card, Macs, and cards where the model only just fits.

## Run it

`../deberta/borrow.sh "$PWD/bench.sh" one:1:1 two:2:2 four:4:4` (name, requests Ollama allows, requests sent; 0 lets the app find out; `CONTEXT=32768` also tries that context). It frees the graphics cards, starts a second, temporary Ollama and removes it afterwards. The settings of the usual one stay as they are. It needs the data of [`../rules`](../rules/README.md).

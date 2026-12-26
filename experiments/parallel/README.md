# Several requests to the teacher at once

**Status: measured, 2026-12-26. Not in the app yet.** With 4 requests at once, Gemma does the same work 1.5 times faster and labels as well as before.

The app sends an account 4 requests at once but Ollama only one. Writing and labelling are most of a run, so we measured what Ollama could gain. Gemma 4 (`gemma4:26b-a4b`), two V100 16 GB cards, Ollama 0.40.24, two rounds each in a different order.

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
- **What a whole run would gain is an estimate:** at most 3 to 4 minutes of the 17 to 32 minutes our runs take, from the steps that write and label sets.

## Not measured

- A whole run, and the trained model's score.
- Other teachers, a single card, Macs, and cards where the model only just fits.
- Contexts above the app's own 8,192 tokens. Ollama reserves the context once for every request it allows, so with 4 at once and 32,768 tokens it needs far more memory.

## Run it

`../deberta/borrow.sh "$PWD/bench.sh" one:1:1 two:2:2 four:4:4` (name, requests Ollama allows, requests sent). It frees the graphics cards, starts a second, temporary Ollama and removes it afterwards. The settings of the usual one stay as they are. It needs the data of [`../rules`](../rules/README.md).

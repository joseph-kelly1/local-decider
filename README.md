# Local Decider

**Describe a decision in one sentence and answer a few questions. Get a small model that makes it on your own computer.**

> **Status: early, but it works.** From one sentence each, it made models that reach about 91% on voice commands, 92% on bank messages and 92 to 94% on spam texts, checked against people's labels. On six hobby subjects it reached 93% against [corrected answers](experiments/onego/README.md). Two kinds of text are harder: real complaints with 9 topics (85%) and question types (83%), also against corrected answers. The score that the app gives itself can be too high. It is English only. Signing in with an AI account is built but hasn't been tried with a real one.

For example: "Sort support messages into billing, shipping or returns."

A larger "teacher" model asks you a few important questions, such as which team should get a message about a discount for a late parcel. It then writes practice examples. The app then trains a small decision model on them. You don't collect examples, label data or write code.

## What makes it different

- **It decides; it can't talk.** The small model has no way to write text. It scores each option you give it and picks one, with a confidence for each.
- **It's local.** The finished model trains and runs on your machine.
- **A few questions, then it's hands-off.** Every question comes with suggested answers, and all of them come at the start.
- **Use the teacher you already have:** a local model in Ollama, or your Claude, ChatGPT or Google account. A strong one can lead while a cheaper one does most of the work.
- **It looks for real examples** in public datasets by itself, and tells you where they came from.

## Try it

You need [uv](https://docs.astral.sh/uv/) and one of these: Linux, Windows, or a Mac with an Apple chip. An NVIDIA card with 6 GB or more trains the better, larger model. Without one the app trains a smaller model on the processor, which is slower and less accurate. It can also train on another computer of yours that runs Linux or macOS.

It was built on Linux. On macOS and Windows a complete small run passes on GitHub's machines, with a stand-in for the teacher. It hasn't been tried on a real laptop yet.

```bash
uv tool install git+https://github.com/joseph-kelly1/local-decider
local-decider
```

This opens the app in your browser. It checks your computer, helps you choose a teacher, asks what you want decided, and shows the progress. The first run also downloads the training engine (about 7 GB with an NVIDIA card, 1 GB without). After that, a run takes [5 to 7 minutes](experiments/onego/README.md) on two V100 GPUs with Ollama set up for speed. It takes longer if the processor does the training. With `--examples 450` it takes [about 3](experiments/speed/README.md), or 7 to 12 with the processor.

**The teacher:** we tested three in [Ollama](https://ollama.com). `gemma4:26b-a4b` wants about 24 GB of graphics memory, `gemma4:26b-a4b-it-qat` about 16 and does as well. `gemma4:e4b` is much smaller, and its models were 0 to 5 points less accurate. Start Ollama with `OLLAMA_NUM_PARALLEL=4` or more if there is memory to spare; [these settings](experiments/speed/README.md#settings-for-ollama-that-matter) make it faster still. With an account, your sentence, answers and examples are sent to that provider, and [its rules](SPEC.md#provider-terms-on-training) are yours to check.

### From the command line

```bash
local-decider make "Tell me if a text message is spam."
local-decider resume <name>                             # carry on after a stop
local-decider decide <name> "You have won a prize! Call now"
local-decider show <name>                               # the scorecard
local-decider connect claude                            # or chatgpt, google
```

It asks its questions first, then needs nothing from you. `--no-questions` lets it guess, `--examples 450` takes about half the time and makes a slightly less accurate model, `--mode quick` is the older, slower way with a separate exam, `--mode full` makes four times its examples, `--no-search` keeps it from looking for examples online, and `--lead` names a stronger model to lead.

**Experimental:** options that change with each input, such as "Pick the best reply from the suggested replies." The app notices this from the sentence, and you give the options with each text. These models are [not good enough to rely on yet](experiments/m2/README.md).

```bash
local-decider decide <name> "Where is my parcel?" --options "It ships today." "Thanks for your order!"
```

A finished model runs without a GPU or an internet connection.

## Progress

| Milestone | Status |
|---|---|
| M0: prove a small model improves from teacher-written examples | **Done: 83.3% → 91.4%** ([details](experiments/m0/README.md)) |
| M1: command-line version | **Works with Ollama** ([results](experiments/m1/README.md)) |
| M2: check reported scores against human labels | Started: 9 tasks checked ([changing options](experiments/m2/README.md), [engines and real examples](experiments/engines/README.md), [new tests](experiments/deberta/README.md)) |
| M3: account sign-in and browser interface | Built; the sign-in still has to be tried with real accounts |
| M4: installer and first release | Not started |

See [PROGRESS.md](PROGRESS.md) for the log and [SPEC.md](SPEC.md) for the full plan.

## Contributing

After cloning, turn on the check that blocks secrets and personal details from being committed:

```bash
git config core.hooksPath .githooks
```

## Licence

Copyright 2026 joseph-kelly1. Licensed under the [Apache License 2.0](LICENSE). The app includes the fonts Inter and JetBrains Mono under the [SIL Open Font License](https://openfontlicense.org).

The experiments download other projects and datasets, which keep their own licences: [DeBERTa zero-shot](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0-c) (MIT), [Kev](https://github.com/jaredpalmer/kev) (Apache-2.0, used until 2026-12-25), [CLINC150](https://github.com/clinc/oos-eval) (CC BY 3.0), [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (CC BY 4.0), [MASSIVE](https://github.com/alexa/massive) (CC BY 4.0), [Pavlick formality scores](https://huggingface.co/datasets/osyvokon/pavlick-formality-scores) (CC BY 3.0), [YouTube Spam Collection](https://archive.ics.uci.edu/dataset/380/youtube+spam+collection) (CC BY 4.0) and [Stanford Politeness Corpus](https://convokit.cornell.edu/documentation/stack_politeness.html) (CC BY 4.0).

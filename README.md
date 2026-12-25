# Local Decider

**Describe a decision in one sentence and answer a few questions. Get a small model that makes it on your own computer.**

> **Status: early, but it works from the command line.** From one sentence each, it made models that reach about 91% on voice commands, 92% on bank messages and 92 to 94% on spam texts, checked against people's labels. Messy texts are harder: on real complaints with 9 topics it got only 65%, while its own score said 83%. There is no graphical app yet, it needs Linux, and it is English only.

For example: "Sort support messages into billing, shipping or returns."

A larger "teacher" model asks you a few important questions, such as which team should get a message about a discount for a late parcel. It then writes practice examples. The app then trains a small decision model on them. You don't collect examples, label data or write code.

## What makes it different

- **It decides; it can't talk.** The small model has no way to write text. It scores each option you give it and picks one, with a confidence for each.
- **It's local.** The finished model trains and runs on your machine.
- **A few questions, then it's hands-off.** Every question comes with suggested answers, and all of them come at the start.
- **Use the teacher you already have.** The plan is to support Ollama, or signing in with an account such as ChatGPT or Claude.

## Try it

You need Linux, [Ollama](https://ollama.com), [uv](https://docs.astral.sh/uv/) and git. An NVIDIA card with 6 GB or more trains the better, larger model. Without one the app trains a smaller model on the processor, which is slower and less accurate. The teacher used so far, `gemma4:26b-a4b`, wants about 24 GB of graphics memory. Smaller teachers are untested.

```bash
ollama pull gemma4:26b-a4b
uv tool install git+https://github.com/joseph-kelly1/local-decider
local-decider make "Tell me if a text message is spam."
```

It asks its questions first, then needs nothing from you. Add `--no-questions` to let it guess. The first run also downloads the training engine (about 7 GB with an NVIDIA card, 1 GB without). After that, a run takes about 15 to 30 minutes on two V100 GPUs. Add `--mode full` for four times the examples. If it stops for any reason, `local-decider resume <name>` carries on from the last saved step.

```bash
local-decider decide <name> "You have won a prize! Call now"
local-decider show <name>      # the scorecard
```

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
| M2: check reported scores against human labels | Started: 8 tasks checked ([changing options](experiments/m2/README.md), [engines and real examples](experiments/engines/README.md), [new tests](experiments/deberta/README.md)) |
| M3: account sign-in and browser interface | Not started |
| M4: installer and first release | Not started |

See [PROGRESS.md](PROGRESS.md) for the log and [SPEC.md](SPEC.md) for the full plan.

## Contributing

After cloning, turn on the check that blocks secrets and personal details from being committed:

```bash
git config core.hooksPath .githooks
```

## Licence

Copyright 2026 joseph-kelly1. Licensed under the [Apache License 2.0](LICENSE).

The experiments download other projects and datasets, which keep their own licences: [DeBERTa zero-shot](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0-c) (MIT), [Kev](https://github.com/jaredpalmer/kev) (Apache-2.0, used until 2026-12-25), [CLINC150](https://github.com/clinc/oos-eval) (CC BY 3.0), [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (CC BY 4.0), [MASSIVE](https://github.com/alexa/massive) (CC BY 4.0), [Pavlick formality scores](https://huggingface.co/datasets/osyvokon/pavlick-formality-scores) (CC BY 3.0), [YouTube Spam Collection](https://archive.ics.uci.edu/dataset/380/youtube+spam+collection) (CC BY 4.0) and [Stanford Politeness Corpus](https://convokit.cornell.edu/documentation/stack_politeness.html) (CC BY 4.0).

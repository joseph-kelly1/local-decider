# Local Decider

**Describe a decision in one sentence. Get a small model that makes it on your own computer.**

> **Status: early research.** There is no app to install yet. The first test worked: a 0.8B model trained only on teacher-written examples went from 83.3% to 91.4% on real, human-labelled messages. With a stronger teacher it averaged 94.2%.

For example: "Sort support messages into billing, shipping or returns."

A larger "teacher" model turns that sentence into practice examples. The app then trains a small decision model on them. You don't answer questions, label data or write code.

## What makes it different

- **It decides; it can't talk.** The layer that writes text is removed and replaced with one that can only choose from the options you give it, with a confidence for each.
- **It's local.** The finished model trains and runs on your machine.
- **It's hands-off.** One sentence in, a working model out.
- **Use the teacher you already have.** The plan is to support Ollama, or signing in with an account such as ChatGPT or Claude.

## Progress

| Milestone | Status |
|---|---|
| M0: prove a small model improves from teacher-written examples | **Done: 83.3% → 91.4%** ([details](experiments/m0/README.md)) |
| M1: command-line version | **Next** |
| M2: check reported scores against human labels | Not started |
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

The experiments download other projects and datasets, which keep their own licences: [Kev](https://github.com/jaredpalmer/kev) (Apache-2.0) and [CLINC150](https://github.com/clinc/oos-eval) (CC BY 3.0).

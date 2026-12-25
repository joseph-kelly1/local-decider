# Local Decider: v1 spec

Status: draft 2, 2026-12-24. The command-line version (M1) works with Ollama; the rest isn't built yet. "Local Decider" is a working name.

## What it is

An open-source app that turns one sentence, and your answers to a few questions, into a small decision model that runs on your own computer.

**Who it's for:** people who don't write code and have ordinary hardware.

**v1 succeeds when:** someone signs in, types one sentence, answers a few questions, walks away, and comes back to a working local model that beats the untrained one. The target is an afternoon, to be confirmed in M0.

## Principles

1. **A few questions, then hands-off.** The app asks up to six important questions about the sentence, all at the start. After that it never needs the user again: no approvals, no labelling. **Users never have to supply examples.**
2. **The decision model is always local.** It trains and runs on the user's machine and doesn't need the internet once downloaded.
3. **It decides; it can't talk.** The text output layer is removed and replaced with a decision layer that can only choose from the options it is given.
4. **Bring your own teacher.** Connect an account you already have, or use Ollama. API keys are optional.
5. **Don't train without a reason.** If the untrained model is already good enough, use it.
6. **Report honestly.** Say what was measured and what wasn't.

## Terms

| Term | Meaning |
|---|---|
| Decision model | The small local model the user ends up with |
| Teacher | The larger model that plans the task, writes practice examples and labels them |
| Task | The decision: its input, questions, possible answers and rules |
| Exam | Examples kept out of training and used only for the final score |

## User flow

1. **Connect a teacher** (first time only).
2. **Type one sentence.** For example, "Sort support messages into billing, shipping or returns."
3. **Answer a few questions.** Each comes with suggested answers and a best guess, so pressing Enter is enough.
4. **Leave.** The app shows progress but needs nothing. It survives closing the browser or restarting the app.
5. **Come back to a finished model** with a scorecard, a box to try it, and a local API that is already running.

**Always optional, never prompted during a run:**
- Open "What I assumed" to see the rules the teacher chose. Changing one starts a new version.
- Mark a wrong decision while trying the model. The next version learns from it.

## What it asks

The teacher reads the sentence and asks only what would change the model's answers:

- Which answers to choose between, if the sentence leaves that open
- Close calls it can't settle alone, such as "If I say 'Play some jazz', is that music or smart home?"
- Where the inputs come from, and preferences only the user knows

The code drops questions of a kind that can't matter for this sentence, and a second teacher request drops ones that are already settled. The answers go into every later request to the teacher and are listed on the scorecard. With nobody at the keyboard, or with `--no-questions`, the teacher guesses and lists its guesses.

## How it works without asking more

| Normally a question | What the app does |
|---|---|
| Anything the questions didn't cover | The teacher makes a sensible guess and lists its assumptions in the results |
| Is this task plan right? | A separate teacher request reviews the plan against the original sentence and fixes it |
| What's the right answer here? | The teacher labels each example several times, independently (see "Labels") |
| Should I train? | Decided by the scores |
| Which model size? | Chosen from the detected hardware |
| Can I free up the GPU? | Handled automatically; explained once on the connect screen |
| How much can I spend? | A default limit, shown and editable on the connect screen |
| It isn't good enough. Now what? | Retries by itself, then delivers the best version with an honest verdict |

## The decision model

This is a firm requirement: the finished model has no way to generate text.

```text
Normal language model:  input -> language layers -> text output layer -> next word
Decision model:         input + options -> language layers -> decision layer -> probability per option
```

1. Start from a small open language model. Its language layers are kept because they do the reading and understanding.
2. Remove the text output layer, the part that picks the next word.
3. Add a small decision layer. It compares the model's reading of the question with its reading of each option and gives each a score.
4. Turn the scores into probabilities that add up to 100% for each question.
5. Train the decision layer together with a small adapter on the language layers.

What this guarantees:
- **Options are required.** A request without options, or a saved task that supplies them, is an error.
- **It can't invent an answer.** The result is always one of the supplied options. It can still pick the wrong one.
- **One pass, no word-by-word writing.** This keeps it fast.
- **Options can change per request,** because the model reads them as input instead of having them fixed in the decision layer.

Kev already works this way: it loads the model without its text output layer and adds a "pointer head" ([code](https://github.com/jaredpalmer/kev/blob/main/kev/model.py)). Designs that keep the text layer and read the scores for "A", "B" or "C" don't meet this requirement and are ruled out.

Removing the layer doesn't shrink the Qwen3.5 models. Their text output layer shares its weights with the input layer, which is still needed for reading.

## Decision types

Text input only, with one to three questions per task: **yes/no**, **pick one**, or **score** on an ordered scale. The teacher picks the types from the sentence. Input that is too long gets a clear error and is never silently cut. Options can also come with each input, such as "which of these replies fits best?"; those tasks have one question and are experimental ([results](experiments/m2/README.md)).

## Connecting a teacher

The connect screen shows one **Connect** button per provider. The user signs in with their own account on the provider's own page. API keys are under "Advanced".

| Button | What happens behind it |
|---|---|
| **ChatGPT** | [OpenAI's sign-in for open-source apps](https://developers.openai.com/siwc/token-sharing-open-source) (preview). Nothing to install. An existing Codex sign-in also works. |
| **Claude** | Runs the official Claude Code program and its own sign-in |
| **Google Antigravity** | Runs the official Antigravity program (`agy`) and its own sign-in |
| **OpenRouter** | [One-click sign-in](https://openrouter.ai/docs/guides/overview/auth/oauth) |
| **Hugging Face** | [Sign-in with the `inference-api` permission](https://huggingface.co/docs/hub/oauth) |
| **Ollama** | No account; found automatically if local, otherwise an address |
| Advanced: API key | Anthropic, or any OpenAI-compatible address |

If Claude Code, Codex or Antigravity is already signed in on the machine, the app finds it and connects without another sign-in.

**Rules for connections that run a provider's program (Claude Code, Codex, Antigravity)**
- If the program is missing, Connect installs it from the provider's official source, then starts its own sign-in.
- Run it unmodified, through its supported non-interactive interface.
- Never read, copy, store or forward its login tokens. That could get users banned.
- Give it whole jobs, such as "write 25 examples for this task", rather than using it as a stand-in for a raw model API.
- Turn off its tools and file access where possible, and check its output against our own schema.
- When a plan limit is reached, pause and resume later, or switch to another connected account.

**What each provider allows**

| Provider | Position | Open concern |
|---|---|---|
| OpenAI | Codex sign-in [is allowed in local or open-source apps, but not commercial or hosted ones](https://learn.chatgpt.com/docs/app-server). OpenAI recommends the newer ChatGPT sign-in. | The newer sign-in is a preview |
| Anthropic | Apps [can't offer their own Claude login, but can run unmodified Claude Code that the user signs in to](https://code.claude.com/docs/en/legal-and-compliance), under its Commercial Terms | Plan limits assume "ordinary, individual usage" |
| Google | Its terms [permit wrapping unmodified Antigravity, headless use, and calling it from another tool](https://antigravity.google/terms) | They forbid using it as "a raw model proxy" or "inference backend", which bulk example writing could resemble |

Antigravity also collects interactions to improve Google's products, depending on plan and settings. The connect screen should say so.

**Before release, ask Anthropic and Google whether unattended example writing is acceptable.** Each connection can be switched off separately if the answer is no.

**ChatGPT details that affect the design**
- Requests must be streamed and can't set `temperature`, so variety has to come from the prompts.
- When the plan's usage limit is reached, the run pauses and resumes by itself later.
- The sign-in returns to the computer running the browser. If the app runs on a separate server, the user must sign in locally and transfer the credentials. OpenRouter and Hugging Face offer code-based sign-in, which is easier there.

**Credentials** go in the operating system's keychain, or a user-only file if there isn't one. They never appear in logs, projects or exports. "Disconnect" deletes them.

**Cost:** paid connections have a default spending limit. At the limit, the app stops requesting examples and finishes with what it has.

## Privacy

- The connect screen says plainly what a cloud teacher receives: the sentence, your answers and the task the teacher builds from them.
- The app has no telemetry.

## Provider terms on training

| Teacher | What its terms say |
|---|---|
| OpenAI API | [Allows training classifiers on output if they are not distributed or sold to others](https://openai.com/policies/services-agreement/) |
| ChatGPT personal plans | [Bars using output to develop models that compete with OpenAI](https://openai.com/policies/terms-of-use/). We found no classifier exception like the API's. **Check with OpenAI before release.** |
| Anthropic | [Allows specialized classifiers that don't compete with its models](https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model) |
| Google Antigravity | Not checked yet for training on output; **check before release** |
| Open-weight models | Depends on each model's licence; the simplest choice for models people want to share |

The app records which teacher made each model and shows a short note on export if sharing may be restricted. This is not legal advice.

## Sharing the GPU

Teaching and training take turns:

1. The teacher finishes its work for the round and saves it.
2. If Ollama is on this machine and holding needed memory, wait for it to be idle and unload its models. Ollama loads them again on the next request. This can be turned off in settings.
3. Check that the memory was freed, then train.

If memory can't be freed, use the other GPU, then a smaller model, then wait and retry. Never stop a process the app didn't start.

## Labels

Because no person checks the answers, labelling must be stricter:

1. The teacher writes an example. The answer it had in mind is saved but not trusted.
2. Separate requests label it several times without seeing that answer, with the options shuffled.
3. **All agree:** use it.
4. **Split:** use the split as the training target, so the model learns to be unsure on unclear cases. Report how common these are.
5. If the answer can be calculated, code decides instead of the teacher.
6. If a second teacher is connected, it labels too. A different model is a better check than asking the same one twice.

**M0 showed why this matters:** relabelling overruled the writer on 353 of 1,360 examples. In about a third of its batches, the teacher had lost its place and written messages for the wrong option.

If the teacher often disagrees with itself, the task rules are unclear. The app has it rewrite the rules and try again, up to twice.

### Early trial: gpt-oss:120b as a local teacher (2026-12-24)

Run on the 2× V100 server while another project was using the CPU heavily.

| Test | Result |
|---|---|
| Labelling Banking77 messages (8 of 77 categories) | 48 of 48 matched the human labels; small, easy sample of a public dataset |
| Writing 20 support messages | Valid output; 8 billing, 7 shipping, 5 returns |
| Two blind labels of those 20 | Agreed with each other 20 of 20, and with the writer's own label 18 of 20 |
| Speed, 16 CPU threads | About 1.5 tokens/s (median) |
| Speed, 8 CPU threads | 8–12 tokens/s; background load varied, so not a controlled comparison |

What this changes:
- **Relabelling works.** In both mismatches the writer's label was wrong and the blind labels were reasonable.
- **Leave CPU cores free.** When a local teacher runs partly on the CPU, default to about half the cores.
- **Style needs explicit control.** The examples were short, polished and similar despite instructions to vary them. Assign tone, length, errors and difficulty to each example.
- **Large local teachers are for overnight runs.** At about 10 tokens/s, 1,000 examples with three labels each takes very roughly 2.5 hours per round.

### Teacher comparison (2026-12-24)

Same server, now with 32 CPU cores and little other load. 84 Banking77 messages across 14 easily confused categories, using category names only; then 20 messages written to assigned styles. Thinking was off, except gpt-oss at its low setting.

| Model | Matches human labels | Writing matches the assigned topic | Labelling 84 took | Tokens/s |
|---|---|---|---|---|
| **gemma4:26b-a4b** | 74% | 20/20 | **14 s** | **92** |
| gemma4:31b | 75% | 20/20 | 37 s | 29 |
| qwen3.8:27b | 75% | 16/20 | 32 s | 32 |
| qwen4:35b-a3b | 74% | 7/20 | 32 s | 26–45 |
| gpt-oss:120b | 76% | 18/20 | 135 s | 18 |

"Matches the assigned topic" is judged by the same model that wrote the message. Label scores have a margin of about ±9 points, so they are a tie.

- **Default local teacher for 24–32 GB of GPU memory: `gemma4:26b-a4b`.** Smaller GPUs still need a recommendation.
- **Assigned styles work.** Messages varied far more than with a general request for variety.

## Example sets

| Set | Used for |
|---|---|
| Practice | Training |
| Tuning | Fitting confidence, setting thresholds, finding mistakes |
| Exam (about 500) | Final score only |

- Exam examples come from separate requests with different scenarios. Near-duplicates may not cross between sets.
- The exam is never used to choose what to train on next.
- Unclear examples stay in the exam and are reported separately. Dropping them would make the score look too good.
- If the user supplied real labelled examples, those form the exam first, and any extras go to training.

## The automatic run

1. **Plan** the task, review it, and list the assumptions.
2. **Build the exam and tuning sets.**
3. **Score the untrained model.** If it already matches at least 95% of the time, skip to step 8.
4. **Write about 1,000 practice examples**, balanced across answers, with hard cases and near-identical pairs that have different answers.
5. **Train** a small adapter on top of the released model, then fit its confidence.
6. **Find mistakes** on the tuning set and write new examples aimed at them.
7. **Repeat** steps 5 and 6 up to three times. Stop when scores stop improving and keep the best version.
8. **Take the exam once** and write the scorecard.
9. **Start the local API.**

If training didn't beat the untrained model, deliver the untrained one and say so. If training runs out of memory, retry with smaller settings, then a smaller model. Every step saves its progress.

## Scorecard

- **Main score:** "Matches the teacher 93% of the time (±2)." It says "matches the teacher", not "is correct".
- The untrained model's score and the most-common-answer score, for comparison
- **How much it can handle alone**, for example "Confident on 70% of messages; matches the teacher on 97% of those"
- How often the task itself was unclear
- What the teacher assumed
- A few right and wrong examples, speed on this machine, and a verdict: ready, use with review, or not reliable

## What the questions can't catch

If the teacher misreads the sentence and doesn't ask about it, the exam will contain the same misreading and the score will still look good. The app reduces this with its questions, the plan review, visible assumptions and an optional second teacher, but can't remove it.

**We check this so users don't have to.** In M2, we run the app on public datasets that people have already labelled, giving it only one sentence. We then compare its reported score with the real one and publish the gap.

## Using the model

The trained options are saved with the model, so callers can send only the input:

```http
POST http://127.0.0.1:7979/v1/models/support-sorter/decide
{"input": "I was charged twice for order 4411."}
```

```json
{
  "model": "support-sorter@2",
  "answers": {
    "team": {
      "answer": "billing",
      "confidence": 0.94,
      "probabilities": {"billing": 0.94, "shipping": 0.02, "returns": 0.04},
      "needs_review": false
    }
  }
}
```

Callers can also supply their own questions and options, as with Jev:

```json
{
  "input": "I was charged twice for order 4411.",
  "questions": {
    "team": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "options": {"billing": "Charges and refunds", "fraud": "Unauthorised payments"}
    }
  }
}
```

The scorecard covers only the trained questions and options. Responses to anything else are marked `"tested": false`.

- The server listens only on this computer by default. Opening it to the network requires an API key.
- **Export** is a folder with the adapter, base model name and exact version, task, confidence settings, scorecard and licence notes. Real examples are left out by default.

## Architecture

```text
Browser UI
   |
App server ---- SQLite + project folders
   |---- Connections: ChatGPT/Codex, Claude Code, Antigravity, OpenRouter,
   |                 Hugging Face, Ollama, API keys
   |---- Job runner: resumable steps, one job per GPU
   '---- Engine interface: score, train, calibrate, serve
              '---- Kev engine (separate managed environment)
```

| Part | Choice | Why |
|---|---|---|
| Server | Python, FastAPI | Same language as the training tools |
| UI | React, shipped prebuilt | Users don't need Node |
| Storage | SQLite and plain folders | Nothing to set up; easy to back up |
| Install | `uvx local-decider` | One command; `uv` also supplies Python |
| Engine | [Kev](https://github.com/jaredpalmer/kev) at a pinned commit | Apache-2.0; includes training, calibration and local serving |

**Why the engine gets its own environment:** Kev isn't on PyPI, and `pip install kev` installs an unrelated package. The correct PyTorch build also depends on the GPU. On first run, the app detects the hardware and installs the pinned engine and matching PyTorch build. This also keeps the engine replaceable.

## Hardware

| Hardware | v1 plan | Status |
|---|---|---|
| NVIDIA, 4–8 GB | Kev-0.8B | Training used about 4.1 GB in M0 with short inputs, so 6 GB or more is safer |
| NVIDIA, 16 GB | Kev-0.8B; 4B experimental | Kev's 4B recipe peaked at 24.6 GB on an H100, so it needs memory savings to fit |
| NVIDIA, 24 GB or more | Kev-4B | To be tested |
| Older NVIDIA without bf16 (such as V100) | Kev-0.8B; 4B only if fp16 works | 0.8B works in fp32 (M0); 4B not tested |
| Apple Silicon | Runs in v1.0; training in v1.1 | Kev supports it; not tested by us |
| Windows | Through WSL, after Linux and Mac | To be tested |
| No GPU, 16 GB RAM | Runs 0.8B; training not offered | 5.6 GB of memory and 1–3 s per decision on 4 older server cores with 30 options; not yet tried on a laptop |

## Not in v1

Images or audio, web browsing or game control, reinforcement learning, multi-GPU training, accounts or team features, hosted services, and a model marketplace. A hosted version would also need separate approval from OpenAI for ChatGPT sign-in.

## Milestones

| | Build | Done when |
|---|---|---|
| **M0** | Training test on one V100 with a public, human-labelled dataset | We know the memory use, speed and accuracy gain for 0.8B and 4B, and have decided whether to use Kev |
| **M1** | Command-line version: one sentence in, trained model and scorecard out, using Ollama or an already signed-in Claude Code or Codex | It runs start to finish with no input and resumes after being stopped |
| **M2** | Check against several human-labelled public datasets | We know how close the reported score is to the real one |
| **M3** | Connect buttons for every provider, and the browser UI | Three people who don't code get a working model without help |
| **M4** | Installer, Mac support for running models, docs, demo task, public release | It installs cleanly on machines we didn't set up |

### M0 details

- Use one GPU with Ollama paused, in a separate environment.
- Pick a dataset whose licence allows reuse. Set aside human-labelled examples first.
- Score Kev-0.8B and Kev-4B untrained.
- Fine-tune 0.8B in fp32, then try 4B in bf16 (emulated on V100) and fp16 (needs a patch).
- Train on 300, 1,000 and 3,000 examples to see how much data is worth creating.
- Record peak memory, time, accuracy, calibration and decision speed.

**Use Kev if** 0.8B trains reliably in under 8 GB and improves by more than the margin of error. Otherwise test [JevAny](https://github.com/SimpleJev/JevAny) with its pointer decision layer, or build our own decision layer on a Qwen base. Also confirm that the loaded model has no text output layer.

## Main risks

| Risk | Response |
|---|---|
| Small models aren't accurate enough | M0 tests this before any UI is built |
| The teacher misreads the sentence | Plan review, visible assumptions, optional second teacher; measured in M2 |
| A small local teacher labels badly | Repeated labelling exposes it; the verdict says so and suggests a stronger teacher |
| A provider changes its sign-in rules | Each connection is separate; Ollama and API keys always work |
| Kev changes or is abandoned | Pinned version behind a small interface |
| GPU setup fails on other machines | Managed environment and a built-in diagnostic report |

## Still open

- Final name
- Demo dataset, chosen in M0
- OpenAI's position on classifiers trained through ChatGPT plan sign-in
- Anthropic's and Google's positions on unattended example writing through a personal plan

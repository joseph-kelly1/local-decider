# Local Decider: v1 spec

Status: draft 3, 2026-12-25. The command line and the browser app work with Ollama. Signing in with an account is built but not yet tried with a real account. "Local Decider" is a working name.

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

`local-decider` opens the app in the browser. Each step fills the page, with a back button and a progress bar.

1. **The computer.** It checks the graphics card, memory, processor and disk, says plainly whether that is enough, and lets the person limit what training may use. Training can also run on another computer (see "Training on another computer").
2. **The teacher.** A local one through Ollama, or an account. One model for everything, or a strong one that leads and a cheaper one that helps.
3. **What it should decide,** in one sentence. For example, "Sort support messages into billing, shipping or returns."
4. **A few questions,** one per page. Each comes with suggested answers and a best guess.
5. **Training.** Every step, the time each took and the time left. It needs nothing and survives closing the browser, closing the app and restarting the computer.
6. **The result:** an honest score, a box to try it, many texts at once, and how to use it elsewhere.

The next model starts at step 3.

**Always optional, never prompted during a run:**
- Open "How it was made" to see what the teacher assumed, its rules, what the model got wrong, and where real examples came from. *Not built yet:* changing a rule to start a new version.
- *Not built yet:* mark a wrong decision while trying the model, so that the next version learns from it.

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
| How much will it use of my plan? | Shown before starting: about 300 requests for one model, about 60 for one that only leads |
| It isn't good enough. Now what? | Retries by itself, then delivers the best version with an honest verdict |

## The decision model

This is a firm requirement: the finished model has no way to generate text.

```text
Normal language model:  input -> language layers -> text output layer -> next word
Decision model:         input + ONE option -> language layers -> decision layer -> one number: how well they fit
                        repeated for every option, then the numbers are compared
```

1. Start from [DeBERTa v3 zero-shot](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0-c) (MIT licence), a small reading model that was never able to write. The version used was trained only on data that allows commercial use.
2. Its decision layer says how well a text and one option fit together. Every option is checked separately.
3. Turn the numbers into probabilities that add up to 100% for each question.
4. Train the whole model, except its word list, on the task's examples.

What this guarantees:
- **Options are required.** A request without options, or a saved task that supplies them, is an error.
- **It can't invent an answer.** The result is always one of the supplied options. It can still pick the wrong one.
- **The order of the options can't matter,** because the model never sees them together.
- **No word-by-word writing.** Time grows with the number of options.
- **Options can change per request,** because the model reads them as input.

Two sizes: **large** (435M) is the default; **base** (184M) is for computers without a suitable graphics card. English only.

Until 2026-12-25 the engine was Kev. [Why it was replaced](experiments/deberta/README.md).

## Decision types

Text input only, with one to three questions per task: **yes/no**, **pick one**, or **score** on an ordered scale. The teacher picks the types from the sentence. Text over about 750 words gets a clear error and is never silently cut. Options can also come with each input, such as "which of these replies fits best?"; those tasks have one question and are experimental ([results](experiments/m2/README.md)).

## Connecting a teacher

A teacher is a model in **Ollama** (free, private, found automatically) or somebody's own **Claude**, **ChatGPT** or **Google** account. The accounts work the way [T3 Code](https://github.com/pingdotgg/t3code) does it: the app runs the provider's official program and that program's own sign-in.

| Account | Official program | Sign-in on this computer | When the browser is on another computer |
|---|---|---|---|
| **Claude** | Claude Code (`claude`) | The page reports back by itself | The page shows a code to paste |
| **ChatGPT** | Codex (`codex`) | The page reports back by itself | The app shows a code to type on the page |
| **Google** | Antigravity (`agy`) | The page shows a code to paste | The same |

If the program is already signed in, nothing has to be done. If it is missing, the app offers to install it with the provider's own installer.

**Rules for these connections**
- Run the program unmodified, through its supported commands for use without a window.
- Never read, copy, store or forward its login tokens. A one-time code is passed straight to the program and never logged.
- Only show sign-in addresses that belong to the provider.
- Drop API keys from the program's environment, so that nothing is billed to another account by surprise.
- Give it whole jobs, such as "write 10 examples for this task". Turn off its tools where it allows that, start it in an empty folder, and check every answer against our own schema.
- When the plan's limit is reached, wait and carry on by itself.

**One model or two.** One model can do everything. Or a stronger **lead** asks the user the questions, plans, writes the rules, picks the datasets, settles every example the other one isn't sure of, and checks 40 of the sure ones. The cheaper **helper** writes the examples and labels them. If the two agree on fewer than 9 of 10, the lead labels everything itself. In a quick run with two local models the lead got 42 requests and the helper 274.

**Later:** OpenRouter, Hugging Face and plain API keys. A spending limit comes with them, because only those cost money per request.

## Privacy

- The connect screen says plainly what a cloud teacher receives: the sentence, your answers and the task the teacher builds from them.
- The app has no telemetry.

## Provider terms on training

Read on 2026-12-25. This is not legal advice. The connect page says the short version, and the user decides about their own account.

| Teacher | What its terms say about training on its answers |
|---|---|
| Claude | The [usage policy](https://www.anthropic.com/legal/aup) of December 2026 asks for permission before training an AI model on answers. An older [help page](https://support.claude.com/en/articles/12326764-can-i-use-my-outputs-to-train-an-ai-model) allows small classifiers that don't compete with Claude. |
| ChatGPT personal plans | [No models that compete with OpenAI](https://openai.com/policies/terms-of-use/), and no automatic extraction of answers. Classifiers aren't mentioned. The [API agreement](https://openai.com/policies/services-agreement/) does allow them if they aren't given to others. |
| Google | The [general terms](https://policies.google.com/terms) name "using AI-generated content from our services to develop machine learning models" as misuse. Antigravity may also use what is sent to improve Google's products, depending on the settings. |
| Open-weight models | Depends on each model's licence; the simplest choice for models people want to share |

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
6. If there is a lead and a helper, the lead checks the helper's labels. A different model is a better check than asking the same one twice.

**M0 showed why this matters:** relabelling overruled the writer on 353 of 1,327 examples, counted after near-copies were removed. In about a third of its batches, the teacher had lost its place and written messages for the wrong option.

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

### Real examples from public datasets

Before anything is written, the app looks for real texts of the same kind in the public dataset library of Hugging Face. The teacher picks the datasets, labels what fits, and then writes only what is missing. When options change with each input, the questions and their options are taken from there too. The person can switch this off.

- **When they are used:** no answer may have many more real examples than the others. Otherwise looking real gives the answer away, which made models worse ([results](experiments/found/README.md)). The app sorts the answers by how many real examples they have and looks at the one a quarter of the way up. No answer keeps more than three times as many as that one has. If that one has none, the teacher writes everything. With two or three answers, that one is the answer with the fewest.
- **Licences:** only datasets with an open licence. The scorecard lists each source and says when a licence asks for the same terms on the texts.
- **What leaves the computer:** a few general search words. Names, numbers, addresses and company names that the person typed are taken out first.
- **What comes in is untrusted.** It arrives as plain text, none of it is run, and the teacher sees it only as numbered material with fixed choices for an answer.
- **Personal details** in the texts, such as names, phone numbers and email addresses, are swapped for made-up ones. This is done by rules and by the teacher, so it can miss some.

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

From the browser app, the command line, or Python:

```python
from local_decider import load
model = load("support-sorter")
model("I was charged twice.")      # {"answer": "billing", "confidence": 0.94, "sure": True, "probabilities": {...}}
```

**A local web address for other programs (the rest of this section) is planned, not built.** The trained options are saved with the model, so callers can send only the input:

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
Browser pages (local_decider/pages)
   |
App server (web.py) ---- project folders
   |---- Teachers: Ollama (teacher.py), Claude Code, Codex, Antigravity (accounts.py)
   |---- Jobs (jobs.py): one background process per project, one training at a time
   '---- Engine: score, train, decide
              |---- on this computer (engine.py)
              '---- on another one over SSH (remote.py)
```

| Part | Choice | Why |
|---|---|---|
| Server | Python's standard library | Nothing to install, and nothing that can break with an update |
| Pages | Plain HTML, CSS and JavaScript, fonts included | No build step; nothing is loaded from the internet |
| Storage | Plain folders | Nothing to set up; easy to back up |
| Install | `uv tool install` | One command; `uv` also supplies Python |
| Engine | Our own small trainer on PyTorch and transformers, pinned versions | Nothing else to install; trains in little memory and carries on after being stopped |

**Who can open the app:** it listens only on this computer, and only for a browser that opened the printed link, which contains a key. Requests from other websites are refused.

**Time left:** the first guess comes from earlier runs, or from ours. Finished steps correct it for a faster or slower teacher, and the current step for its own measured speed.

**Why the engine gets its own environment:** PyTorch is several GB and the right build depends on the hardware. On first use the app installs it separately: about 7 GB with an NVIDIA card, about 1 GB without. This also keeps the engine replaceable.

## Hardware

| Hardware | v1 plan | Status |
|---|---|---|
| NVIDIA, 6 GB or more | Large model | Trained within 4 GB in tests; the app asks for 6. Under 10 GB it is slower. Only tested on a 16 GB card with its memory capped |
| NVIDIA, 3 to 6 GB | Base model | Trained within 2 GB in tests, same caveat |
| Older NVIDIA without bf16 (such as V100) | Both | Works |
| No graphics card | Base model, trained on the processor | Works on 8 server cores ([time](experiments/deberta/README.md#what-it-needs)); not yet tried on a laptop |
| Mac with an Apple chip | Base model, trained on the processor | A complete small run works on GitHub's machines, with a stand-in for the teacher. Its own graphics can't be used: with PyTorch 2.8 this model gets wrong scores there and then hangs (tried 2026-12-25) |
| Mac with an Intel chip | Only by training on another computer | PyTorch no longer supports it |
| Windows | Like Linux, without WSL | The same check as on the Mac. An NVIDIA card on Windows is not tested |
| Windows with an ARM chip | Only by training on another computer | |

**Limits.** Training can be held to a part of the graphics memory, the memory and the processor cores. Without a graphics card it needs 7 GB of memory for full speed and works with 3 (measured peaks: 6.8, 3.7 and 2.7 GB, for the longest texts). With one it always takes about the same. The limits don't cover Ollama.

### Training on another computer

Over SSH, for example to a gaming PC. The other computer needs Linux or macOS. Tested against a Linux container with a password login and from Mac to Mac with a key, on the processor; not yet with a graphics card or a real second machine.

- **Getting in:** with an existing SSH key, or with a password. The password is used once and never saved. With it the app adds its own login key there, because it has to be able to reconnect after a restart.
- **What it leaves there:** the login key and the training program, about 7 GB with an NVIDIA card, in `~/.cache/local-decider`. A project's own files are removed when it is done.
- **It survives a lost connection.** The training runs on its own over there, and this side only follows its log. In the test the network was cut for 25 seconds during training and nothing was lost.
- The other computer's Ollama can be the teacher. Its first connection is trusted, as SSH's `accept-new` does; a changed computer is refused.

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

**Use Kev if** (the rule at the time) 0.8B trains reliably in under 8 GB and improves by more than the margin of error. Otherwise test [JevAny](https://github.com/SimpleJev/JevAny) with its pointer decision layer, or build our own decision layer on a Qwen base. Also confirm that the loaded model has no text output layer.

## Main risks

| Risk | Response |
|---|---|
| Small models aren't accurate enough | M0 tests this before any UI is built |
| The teacher misreads the sentence | Plan review, visible assumptions, optional second teacher; measured in M2 |
| A small local teacher labels badly | Repeated labelling exposes it; the verdict says so and suggests a stronger teacher |
| A provider changes its sign-in rules | Each connection is separate; Ollama and API keys always work |
| A dependency changes or disappears | Pinned versions behind a small interface |
| GPU setup fails on other machines | Managed environment and a built-in diagnostic report |

## Still open

- Final name
- Demo dataset, chosen in M0
- Whether Anthropic, OpenAI and Google accept small classifiers made through personal plans

# Progress log

Newest first.

## 2026-12-27

- **Runs now make 900 examples instead of 450** ([details](experiments/onego/README.md)). In 24 full runs on six subjects that we had kept aside, the models got 92.6% right instead of 91.2%. Most of the gain comes from one subject. A run takes 5 to 7 minutes instead of about 3. `--examples 450` gives the old way, and projects already begun keep their 450.
- **Two of our exams had many wrong answers in them.** The niche exams used forum tags, and the complaints exam used what people chose for their own complaint. With the disputed ones judged again by Opus 5.6, complaints go from 67% to 85% and the niche subjects from about 75% to 91%. Question types only go from 78% to 83%, so they are a real weakness.
- **What didn't help more than extra texts:** a second round on the model's own mistakes, training more of the network or for longer, other starting models, asking Gemma again, and averaging nine trainings.
- **Question types are still the weak spot,** at about 83% in full runs. Leaving out searched texts that aren't real questions, near-copies with another answer, and a repair of the plan didn't help there.
- **Short texts in other languages no longer get into the practice examples.** In one saved set they were 49 of 450.
- **Fixed the small faults from the look through all the code.** The ones you may have noticed:
  - **Runs:** a finished project can be shown again when Ollama is off. The time left no longer jumps to a few seconds when training starts. The scorecard no longer says 0 ms when training didn't help.
  - **Real examples:** answer options are cleaned of names and contact details like the texts, and so are names that run over a line end. Dates such as 2024-05-12 stay. With many answers, the most similar datasets are kept.
  - **Plans:** rules about unclear texts and names such as "A team" are no longer lost.
  - **Sign-in:** one that ends says why, and stopping one ends the provider's program. Links are checked more strictly.
  - **Ollama:** an IPv6 address in brackets works, and so does a model named without its tag.
  - **The browser app:** models with a space or an ö in their name open, one failed answer no longer stops a page, and the answers so far can be saved after a problem. Other users of a Linux computer can no longer read the key in the browser's command line.
  - **Checks:** the engine checks notice when fast mode asks a model about examples it practised on. The numbers in the write-ups were compared with the saved data and corrected where they were wrong or left something out.

## 2026-12-26

- **Looked through all the code for faults and leftovers.** There were few leftovers, and most are gone. The faults that mattered, now fixed:
  - **Training on another computer:** if it finished while the app was closed or had no contact, continuing trained everything again. If the connection was away for a moment, the app took that for "no graphics card" and trained on the processor.
  - A stopped training in the older modes couldn't continue if the free graphics memory had changed a lot. Checked on the processor only.
  - One slow dataset made the search give up on all the others.
  - A company name at the start of a sentence, or one with a hyphen, could be used as a search word.
  - Another user of the same computer could get the link to the app, with the key in it, by waiting at the app's port. The app now checks who answers there first.
  - The teacher's download showed no progress, and the time left was 45 seconds too long.
  - On the command line, `resume` forgot `--ollama` and `--no-questions`, `make` with other settings silently went on with the old project, and `decide` stopped at the first empty line.
- **A run takes about 3 minutes instead of 13 to 30** ([details](experiments/speed/README.md)), with the same accuracy when the 26B Gemma teaches. With `--examples 300` it takes about 2, which is 11.7 times faster over three tasks. One pile of examples now serves as practice and exam in turns, half of DeBERTa stays fixed, and Ollama gets many plain requests at once. It is the default (`--mode fast`).
  - **95% on every task is still out of reach.** Question types get 79% with Gemma and 91% with Opus 5.6, comments about 90%, complaints 67%. The teacher's plan and labels are the limit.
  - **A 4B teacher works too:** level on comments, 3 to 5 points behind on the other two.
  - Fixed on the way: practice could copy the style of exam texts, long texts from the search could end a run, and Ollama loaded the teacher twice.
- **On complaints, too, the practice examples are the limit and not the small model.** With 297 real complaints and the topics people gave them, the same model gets 75.6% right, and with 999 it gets **77.9%**. With 300 examples from Gemma it was 65.9% ([details](experiments/deberta/README.md)). Gemma itself gets 76.3%.
- **Ollama can work 1.5 times faster if it gets 4 requests at once** ([details](experiments/parallel/README.md)). Gemma labels as well as before and needs 1.7 GB more graphics memory. With 2 at once it is 1.3 times faster. **The app now finds out how many Ollama does at once** and sends that many. Ollama does one unless `OLLAMA_NUM_PARALLEL` is set. With 2 at once a whole run took 13 minutes instead of 16, and the model was as good (92.8% against 93.3% on people's labels).

## 2026-12-25

- **Practice texts that look like the real ones matter most.** On question types ([details](experiments/rules/README.md)), one run each:

  | Practice examples | Trained model right |
  |---|---|
  | 300 written by Gemma | 81.2% |
  | 300 written by Opus 5.6 | 82.6% |
  | 1,200, most found online, labelled by Gemma | 82.3% |
  | 293 real ones, labelled by people | 89.8% |
  | 1,043 real ones, labelled by people | **95.9%** |

  - The last two come from the same collection as the exam, so they are the best case. They show that the small model can learn this, so a bigger one isn't what is missing.
  - Opus labels much better than Gemma (93.2% against 87.0%), but little of that reached the trained model.
- **Fixed: with a Claude account as the teacher, the app couldn't write any examples.** Claude refuses field names with spaces, and the stand-in used in the tests didn't. Found with the first real run, and checked with a real request.
- **Clearer rules make Gemma a better teacher.** More than half of the model's mistakes on complaints and question types are ones Gemma makes too, often because the plan's definitions are vague. With clearer ones Gemma agrees with people on 81.5% of complaints instead of 75.6%, and on 91.3% of questions instead of 86.3% ([details](experiments/rules/README.md)). The app doesn't do this by itself yet, and no model has been trained with it.
  - **Gemma can't find out by itself what is unclear.** Questions made from real texts didn't help: it makes the same mistakes every time and doesn't know it.
  - **Correcting a few real texts does help.** With 24 texts looked over, Gemma agreed with people 3 points more on complaints and 7 on questions, in a simulation. The app doesn't have this step.
  - Fixed on the way: the plan could widen what the inputs are, which spoiled the search, and could add an answer "other" that nobody asked for.
- **The app opens in the browser.** `local-decider` shows one step per page: the computer, the teacher, the sentence, the questions, the training and the result. A complete run with Gemma through these pages took 23 minutes.
  - **The first complete run found a bad fault: Gemma's check of its own plan dropped an answer that the sentence asked for** ("a number"), so the model could never have given it. The app now puts such answers back; 15 more plans for 5 sentences kept them all.
  - Checked on 586 questions labelled by people, that model gets **78.5%** right. Untrained it was 50.2%, and Gemma itself gets 83.3%. Its own score was 87%.
  - Training carries on when the page or the app is closed, and continues after a restart. It can be paused.
  - The person can limit how much graphics memory, memory and processor it may use.
  - It can train on another computer over SSH, with a password or a key. Checked from Mac to Mac and against containers on our server, one of them with graphics cards and its own Ollama, where a complete run took 18 minutes. Not yet checked with a real second machine.
- **It runs on macOS and Windows too.** Checked on GitHub's machines: every ordinary test, a complete run with a small real training that is paused, continued and survives the app being killed (only the teacher is a stand-in), and the pages in Safari's, Firefox's and Chrome's engines.
  - **A Mac trains on its processor.** Its own graphics gave wrong scores with this model and then hung, so they aren't used.
  - Macs with an Intel chip can't train at all, because PyTorch dropped them. They can use another computer.
  - Not tested: an NVIDIA card on Windows, and any of this on a real laptop.
  - These checks found real faults. The worst: training from the browser failed whenever the app's Python was another version than the engine's.
- **Claude, ChatGPT and Google accounts can be the teacher,** through each provider's own program. The app never sees a password or login. A strong model can lead while a cheaper one writes. The programs install and reach their sign-in pages on all three systems. **Nobody has signed in with a real account yet.**
  - Tried with two local models on spam comments: the strong one (`qwen3.8:27b`) got 42 requests and the cheaper one (Gemma) 274. The result was 94.5% on 560 comments labelled by people, level with Gemma alone (93.3%).
- **The app looks for real examples in public datasets by itself.** It keeps only open licences, lists its sources, removes personal details, and lets the teacher label what it finds. Checked on people's labels, one run each:

  | | Everything written by Gemma | With real examples found online |
  |---|---|---|
  | Complaints, 9 topics | 64.8% | **68.9%** |
  | YouTube comments: spam or not | 93.3% | 94.3% |
  | What a question asks for, 6 answers | 77.5% | 78.5% |
  | Questions about stories, options change | 42.8% | **60.5%** |

  - **They help most when the options change.** Gemma's own questions taught the model nothing there. It still isn't good enough to rely on, and the app says so.
  - In all but the third, the examples found include other parts of the collection that the exam comes from, never the exam's own texts. That is as good as a search can get.
  - **Without that collection, real examples made the spam model worse: 87.5%.** There were many real comments that weren't spam and few that were, so the model partly learned that real-looking means not spam. Politeness lost a little in the same way (0.28 to 0.25).
  - **So the app now uses real examples only if nearly every answer has enough of them.** Otherwise Gemma writes everything. We chose that rule after seeing these results. On the first new task, the questions in the table, it let the real examples in and they made no real difference.
  - **The app's own score is still too high on complaints:** 91%. It measures agreement with Gemma, and Gemma itself is right on only 76% of them.

- **DeBERTa replaced Kev as the engine.** Checked on four new sets labelled by people ([details](experiments/deberta/README.md)):

  | | Kev | DeBERTa |
  |---|---|---|
  | Questions about stories, options change | 56.5% | **63.7%** |
  | Spam in YouTube comments | 91.2% | **93.0%** |
  | Complaints, 9 topics | **68.0%** | 65.9% |
  | How polite (agreement with people, 1 is perfect) | 0.27 | 0.28 |

  - **It is about 2 points worse on complaints.** We switched because it is better or level everywhere else.
  - **The app's own score can be far too high.** It said 83% on complaints and people's labels say 65%, with either engine. Gemma's exam is easier than real life.
  - It trains with 6 GB of graphics memory. Without a graphics card a smaller version trains in about 17 minutes for a yes/no question on 8 server cores.
  - **Fixed: `local-decider decide` crashed on every call** in the version from 2026-12-24. No test covered it; one does now.
  - Texts over about 750 words get an error. Projects made before today have to be made again.
- **The app now asks a few important questions before it starts.** For example: "If I say 'Play some jazz', is that music or smart home?" Each has suggested answers, all come at the start, and working them out takes about 6 seconds. After that the run needs nobody.
  - **The answers change what is learned.** Gemma called an advert and a bare link spam. Told that they weren't, it changed all its votes on both.
  - Not measured yet: how much this improves a finished model.
- **Decision: users never have to supply examples.** That idea is dropped from the plan. The app will look for real examples itself.

## 2026-12-24

- **What holds results back? Mostly the examples, partly the engine.** Tried real messages and five other small models ([details](experiments/engines/README.md)):

  | 300 practice examples, checked on people's answers | Voice commands | Bank | Spam |
  |---|---|---|---|
  | Today: Kev, messages written by Gemma | 90.7% | 91.3% | 91.5% |
  | DeBERTa, real messages labelled by Gemma | **93.6%** | **96.0%** | **96.2%** |

  - **Gemma labels well but writes less well.** On real messages it agreed with people 93 to 98% of the time.
  - **DeBERTa, checking one option at a time, beat Kev in 11 of 14 comparisons.** Training takes about as long. It is English only, and slower without a GPU when there are many options.
  - **Real questions also help when the options change:** 58% to 64% with Kev and 61% to 66% with DeBERTa, against 44.5% with Gemma's own. Questions Gemma wrote about real stories made models worse.
  - Next: switch to DeBERTa, then look up real examples online.
- **Options that change with each input work, but the models aren't good enough yet.** Checked on 600 story questions written and answered by people ([details](experiments/m2/README.md)):

  | The same small model | Right |
  |---|---|
  | Untrained | 45.3% |
  | Trained on 300 examples from Gemma | 44.5% |
  | Trained on 300 examples from people | **64.3%** |
  | Trained on 1,200 examples from people | **71.0%** |
  | Gemma itself | 78.2% |

  - **The small model can do it; the teacher's examples are the weak part.** They are too easy and unlike real questions.
  - **The app's own score was badly wrong here:** 83%. The scorecard now warns about this and never says "ready" for these tasks.
  - On 12 Minecraft situations the trained model got 23 of 36 right, up from 16. Gemma gets 32.
- **Small base model only.** Larger ones would take too long to train.
- **M1 works: one sentence in, trained model and scorecard out, with no input.** `local-decider make "..."` plans the task, writes and labels its own examples, trains, calibrates and takes an exam in about 20 to 30 minutes. [Full results](experiments/m1/README.md).

  | Checked on examples labelled by people | Before training | After | The app's own score |
  |---|---|---|---|
  | Voice commands, 10 areas (two runs) | 86.1%, 78.4% | **90.7%, 91.3%** | 93.0%, 91.3% |
  | Spam or not (two runs) | 60.3%, 57.5% | **91.5%, 87.3%** | 83.7%, 86.0% |
  | Bank messages, 30 topics (M0's exam) | 84.1% | **91.3%** | 89.0% |
  | How formal (agreement with people's ranking, 1 is perfect) | 0.53 | **0.61** | none |

  - **When the model decides alone, it is right 96 to 99% of the time** on real examples. The aim was 95%.
  - **Quick mode is enough.** 300 examples gave about the same results as 1,200.
  - **Stopping is safe.** Killed with `kill -9` during training, it carried on from the same step.
  - **Without a GPU it is 3.7 times faster than before,** at about 1 second per decision with 30 options. The model now practises with option names only.
  - **Weakest part: the plan.** Results depend most on how the teacher reads the sentence. Several of the fixes were for its mistakes.
- **Decisions made without asking** (nobody was available): Ollama is the only teacher for now; skip real-example import, retraining on mistakes and the local API until later; 200 tuning examples in both modes; the confidence cutoff keeps a safety margin.
- **A stronger teacher makes a better small model.** With Opus 5.6 as teacher the 0.8B model averaged 94.2% over two runs, against 91.1% with Gemma. Just 300 Opus examples reached 92.3%. The model's score on its own tuning examples was too optimistic, though: 99–100%. [Details](experiments/m0/README.md#does-a-stronger-teacher-help-opus-56-against-gemma).
- **The trained model runs without a GPU.** On 4 older CPU cores it used 5.6 GB of memory and took about 3 seconds per decision, or about 1 second with option names only. [Details](experiments/m0/README.md#running-it-without-a-gpu).
- **Licence added:** Apache-2.0.
- **M0 passed: the idea works.** A 0.8B model trained only on teacher-written examples went from 83.3% to **91.4%** on 900 human-labelled messages. It now handles far more messages with confidence. [Full results](experiments/m0/README.md).
  - Training used about 4 GB of GPU memory and took 41 minutes on one V100.
  - `flash-linear-attention` works on V100s and cuts training time per example by about a third.
- **M0 started.** Testing the full loop on 30 bank-message categories, scored on 900 human-labelled messages.
  - Untrained 0.8B model: 78.2%. With the teacher's option descriptions: 83.3%.
  - Confirmed the model has no text output layer.
  - The teacher wrote 1,360 practice messages in about 7 minutes and labelled each one three times in about 10 minutes, on two V100s.
  - The teacher itself scores 94.2% on the human exam, so its labels are good enough to learn from.
  - Blind relabelling corrected 353 of the 1,327 messages that were left after near-copies were removed. In about a third of the 20-message batches the teacher lost its place and wrote messages for the wrong category. **Relabelling is essential, not optional.**
  - The first training attempt ran out of memory on a 16 GB GPU. Batch size 2 with checkpointing uses about 4 GB.
- **Teacher chosen.** Compared five local models. `gemma4:26b-a4b` tied on labelling and was about five times faster than `gpt-oss:120b` on our hardware.
- **Design settled.** Fully local, hands-off, account sign-in, and a decision layer instead of a text layer.
- **First spec written.**

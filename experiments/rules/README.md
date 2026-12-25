# Do clearer rules make the teacher better?

**Status: tested 2026-12-25. Yes, on both tasks tried. Nothing was trained, and the app doesn't do this by itself yet.**

On the two weakest sorting tasks, more than half of the trained model's mistakes (64% and 56%) were ones Gemma makes too. Many came from vague rules in the plan: it called a "thing" a physical object, so a question about a colour didn't count as one.

We wrote clearer rules while looking at half of each set labelled by people, and scored Gemma on the other half (average of 2 runs, 95% interval of the change).

| Gemma agrees with people | The app's plan | With 3 or 4 answers about close calls | With the definitions rewritten too |
|---|---|---|---|
| Complaints, 9 topics (281) | 75.6% | 80.2% (+1.6 to +7.7) | **81.5%** (+2.8 to +8.9) |
| What a question asks for, 6 answers (293) | 86.3% | 90.4% (+1.2 to +7.0) | **91.3%** (+1.7 to +8.2) |

- **A few answers give most of the gain.** They are of the kind a person could give before a run, such as "a locked Cash App account is a money transfer".
- **Clearer rules can cost something.** Bank account fell from 88% to 80%, while money transfer rose from 48% to 81%.

## How sure is this?

- The rules were written by somebody who had seen where Gemma and people disagree. The app would have to find those close calls by itself, so expect less.
- We had seen how often answers were mixed up in the whole sets, but not the texts of the scored half.
- Texts that had already been read went into the first half, and most were Gemma's mistakes. So the scored half is a little easier, and its numbers can't be compared with those in other write-ups.
- The plan of the second task wasn't kept. Its question and definitions were, and its rules were replaced by a neutral one.
- Whether the trained model gains as much hasn't been tested.

## Files

`split.py` splits the sets and shows the mistakes in the first half, `rules.py` has the rules and scores Gemma, and `show.py` shows the results. They need the data of [`../deberta`](../deberta/README.md).

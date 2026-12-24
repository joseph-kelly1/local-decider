# Progress log

Newest first.

## 2026-12-24

- **M0 started.** Testing the full loop on 30 bank-message categories, scored on 900 human-labelled messages.
  - Untrained 0.8B model: 78.2%. With the teacher's option descriptions: 83.3%.
  - Confirmed the model has no text output layer.
  - The teacher wrote 1,360 practice messages in about 8 minutes on two V100s. Labelling each one three times is under way.
- **Teacher chosen.** Compared five local models. `gemma4:26b-a4b` tied on labelling and was about five times faster than `gpt-oss:120b` on our hardware.
- **Design settled.** Fully local, hands-off, account sign-in, and a decision layer instead of a text layer.
- **First spec written.**

# Lab log

**Next session** — Start with the [scalar exercise](README.md#the-first-20-minutes), then implement `examples` in [workbook.py](workbook.py). No learner progress has been marked.

## Checkpoints

- [ ] Explain why the tied scalar receives two gradient contributions.
- [ ] Derive the bigram limit without running code. Pass Lab 1.
- [ ] Draw the mask and predict the output before calling PyTorch. Pass Lab 2.
- [ ] Reconstruct the decoder without the reference and test its gradients. Pass Lab 3.
- [ ] Compare held-out bits per byte with the baseline. Pass Lab 4.
- [ ] Choose one follow-up experiment from the [roadmap](ROADMAP.md).

## Copy this entry for each experiment

**Date and question**

**Prediction with a number or inequality**

**Derivation, shape trace or pseudocode**

**Exact command, seed and change from baseline**

**Observed result and units**

**Best competing explanation and a test that separates it**

**One thing to reconstruct from memory tomorrow**

**Next smallest step**

## First comparison

Use identical initial seeds for each pair. Record held-out bits per digit and exact match. Include how much compute each run used. A blank cell means unmeasured.

| Seed | Steps | Single | Shared | Untied | What changed? |
|---|---:|---|---|---|---|
| 7 | 0 | | | | |
| 7 | 12 | | | | |
| 7 | 120 | | | | |
| 11 | 12 | | | | |
| 19 | 12 | | | | |

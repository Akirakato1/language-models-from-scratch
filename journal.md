# Lab log

**Next question** — At a step with a closed output gate, can loss from a later step still change the current write? Trace one route by hand in the [LSTM derivation](labs/lstm-derivation.md) before checking the answer. The first open workbook exercise remains `examples` in [workbook.py](workbook.py).

## 29 December 2026

[Dialogue](conversations/2026-12-29.md) · [Manual backward pass](labs/lstm_gradients.py) · [Experiment](research/README.md#lstm-check)

- **Learner reasoning.** Found the 812 input features and 813 parameters of one affine row. The tutor corrected the initial single-output interpretation to 512 rows per projection. The learner subsequently explained why a longer sequence reuses the same weights and identified the forget gate as the direct cell derivative with the gates fixed.
- **Tutor demonstration.** Compared manual backpropagation with autograd and finite differences. A separate two-step example showed how the hidden-state feedback path changes the full derivative even with identical forget gates.
- **Still open.** Reconstruct the parameter count independently, derive the gradient of the forget score and explain the difference between retaining a signal and learning to adjust retention. The GRU review can wait until those ideas are clear.

## 28 December 2026

[Discussion](conversations/2026-12-28.md) · [Research questions](research/README.md) · [Baseline runs](reference-runs.md)

| Topic | Evidence of progress | Still to test |
|---|---|---|
| Shared weights | Computed the two forward activations, then corrected the two gradient contributions to 4 and 6. Their sum is the shared gradient. [Work](conversations/2026-12-28.md#turn-03) | Compare the two optimizers after matching the step size in parameter space. |
| Inductive bias | Identified that a fixed permutation preserves the input information and predicted equal dense-network performance. [Argument](conversations/2026-12-28.md#turn-11) | Verify the equivariance of a gradient step with a paired initialization. The proposed MNIST comparison is open. |
| Language modeling | Used bigrams to distinguish two sentences with the same unigram counts. [Discussion](conversations/2026-12-28.md#turn-13) | Construct two different sentences with identical bigram counts. |
| Recurrent models | Chose LSTM, GRU, encoder–decoder models and Bahdanau attention for review. [Lesson](conversations/2026-12-28.md#turn-14) | Rebuild both gated cells and check their outputs independently. |

The notebook and numerical baselines are tutor-provided demonstrations. The workbook checkpoints track independent work.

## Checkpoints

- [x] Calculate the two independent gradient contributions, 4 and 6.
- [x] Identify the direct LSTM cell derivative when gate values are fixed.
- [ ] Trace both recurrent gradient paths independently across two steps.
- [ ] Explain why the tied scalar receives their sum without looking at the notes.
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

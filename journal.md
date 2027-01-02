# Lab log

**Next exercise** — [The role of tanh in additive attention](conversations/2027-01-02.md#turn-12). Remove tanh from the score and test algebraically whether the decoder state can still change the attention weights. The separate language-model workbook still starts with `examples` in [workbook.py](workbook.py).

## 2 January 2027

- **[Attention on two histories](conversations/2027-01-02.md#turn-12).** The learner computed the first contribution in each sum, correctly predicted that equal weights could give different contexts, estimated the gap and recognized the restriction of always selecting the last state. The tutor added the omitted terms and distinguished repeated access to the final hidden state from decoder initialization. The reference checks passed for the existing code, including causal dot-product attention. This exercise used hand calculations with supplied weights.
- **[Encoder–decoder reasoning](conversations/2027-01-02.md#turn-10).** The learner initially expected the source tokens to reach the decoder directly. After tracing its inputs, they explained the role of stored memory and [proposed learned projections and difference-based weights](conversations/2027-01-02.md#turn-11). The tutor distinguished reconstruction, comparisons between examples and selection within one source.
- **[Continuing an LSTM](conversations/2027-01-02.md#turn-09).** The learner identified both required states and explained why the previous cell enters the next update. The tutor's [split-run experiment](research/README.md#lstm-resume) matched all outputs when both states were passed. Resetting the cell produced an immediate error that nearly disappeared by the end of this example.
- **[Encoder outputs](conversations/2027-01-02.md#turn-08).** The learner correctly predicted both final shapes and explained the parallel batch rows. They proposed stacking states and removing the initial zeros. The tutor supplied the empty list, the placement of `append` and the time axis. The [guided encoder](research/README.md#lstm-encoder) matched PyTorch on every output, both final states and input gradients in the short tests.
- **[Encoder input](conversations/2027-01-02.md#turn-07).** The learner correctly selected `X[:, t, :]` and asked about spending the same token budget on longer sequences. The tutor supplied the resulting shape, verified that the first sequence's states agreed across batch sizes and [measured CPU inference times](research/README.md#lstm-batching). The synthetic timing run did not measure prediction quality.

- **[Guided GRU implementation](conversations/2027-01-02.md).** The learner correctly used the three-way split, applied reset to the recurrent candidate projection and mixed the candidate with the old hidden state. The tutor supplied the input projection and corrected the use of `x` in the recurrent projection and concatenation in the gates.
- **[Workbook verification](research/README.md#gru-workbook).** The assembled learner function passed all five GRU checks against the stated expectations and PyTorch. A separate negative test caught the swapped projection even at equal widths.
- **[Guided LSTM implementation](conversations/2027-01-02.md#turn-06).** The learner explained why the GRU keeps candidate projections separate, wrote the four gate activations and cell update correctly, and spotted the missing transposes. The tutor corrected the hidden readout to use the updated cell. The assembled step passed the [first-write test and four PyTorch comparisons](research/README.md#lstm-workbook).

## 31 December 2026

- **[Learner derivation](conversations/2026-12-31.md#turn-04).** Correctly found the original and modified direct derivatives, $0.9$ and $0$, and both sigmoid gate derivatives. The learner initially extended the zero direct derivative to all memory. Two product-rule factors were missing in the full derivative.
- **[Tutor verification](research/README.md#gru-gradients).** Separated the four paths and checked their sum against autograd and a finite difference in one scalar cell. The learner's independent implementation and multi-step gradient trace remain open.
- **[Gate intuition](conversations/2026-12-31.md#turn-05).** The learner explained why mixing two identical values cannot change the result. The tutor clarified the symbols for the gate and candidate, then turned the observation into a [workbook check](research/README.md#recurrent-workbook). Both learner implementations remain open.

## 30 December 2026

- **[Research question](conversations/2026-12-30.md#turn-07).** The learner proposed that losing the direct memory path could lead to similar predictive performance at a fixed parameter budget and clarified that the intended comparison was task performance. The tutor derived an exact state encoding and [tested it](research/zero-reset.md#results). The modified cell learned the short recall and copying tasks about as well as a vanilla RNN with that initialization, but fell far behind with ordinary random initialization. This pattern repeated on a second split. The derivation and training runs are tutor demonstrations.

- **[Q5 follow-up](conversations/2026-12-30.md#turn-01).** The learner predicted a zero difference. The tutor showed how subtracting identical writes leaves a gap of $0.99$ from the different initial states.
- **[Section 6.3 practice](conversations/2026-12-30.md#turn-03).** The learner calculated the direct gradient $1.98$ and preactivation gradient $0.0099$ correctly. They recognized stronger retention and associated it with retaining weights and competition for new writes. The tutor distinguished sequence state from shared parameters and showed that an independent input gate can still reverse the cell's sign.
- **[Tutor verification](labs/lstm-derivation.md#forget-practice).** With a fixed upstream gradient of $2$, PyTorch reproduced both numbers. The example isolates one step and says nothing about accuracy on unseen data.
- **[Coupled gate exercise](conversations/2026-12-30.md#turn-04).** The learner used the minimum candidate to conclude that the cell stays positive at $f_t=0.99$. The tutor computed the lower bound of $0.485$. The learner then correctly gave the [strict threshold](conversations/2026-12-30.md#turn-05) of $f_t<2/3$ for the limiting candidate.
- **[GRU introduction](conversations/2026-12-30.md#turn-05).** The tutor reran the [notebook](labs/recurrent-memory.ipynb) setup and one-step cell checks with seed 17 on CPU. Both reference updates matched PyTorch on those inputs. Independent implementation of both cells and the two-step gradient trace remain open.
- **[GRU exercise 1](conversations/2026-12-30.md#turn-06).** The learner identified the two terms that a zero reset removes in the modified code, then predicted permanent loss of recurrence. The tutor supplied the numerical outputs and [verified over three steps](research/README.md#gru-reset) that the modified state can accept and carry new information. The learner has yet to trace the gradients independently.

## 29 December 2026

[Dialogue](conversations/2026-12-29.md) · [Manual backward pass](labs/lstm_gradients.py) · [Experiment](research/README.md#lstm-check)

**Reading position** — [Gate exercises Q1–Q5](conversations/2026-12-29.md#turn-08) discussed. In [Appendix 1](conversations/2026-12-29.md#turn-07), the learner explained why contributions from both paths add. The tutor clarified which two time indices go together. [Resume the derivation at section 6.3](labs/lstm-derivation.md#split-memory).

- **[Q5](conversations/2026-12-29.md#turn-13).** The learner correctly predicted that preserving the direct gradient cannot guarantee recall, but suggested that forget factors could compensate for each other. The tutor showed why each factor bounds the product from above. In a [10,000-step PyTorch example](labs/lstm-derivation.md#recall), different signed writes produced the same final memory with direct derivatives of $0.99$. Explaining what changes when the writes match remains open.

- **[Q4](conversations/2026-12-29.md#turn-11).** The learner correctly predicted that the cell could still receive a gradient, then questioned whether a gate could actually reach zero. The tutor traced the cell-to-cell path and used a [two-input example](conversations/2026-12-29.md#turn-12) to distinguish a nearly closed gate from a zero hidden state. Independent tracing remains open.

- **Learner reasoning on gates.** Distinguished a zero readout from unchanged memory after clarification, computed $c_{100}=50$ under fixed gates and recognized that $h_t$ approaches one. Explained that coupling saves the separate input-gate parameters and removes independent control of retention and writing.
- **Tutor follow-up.** Showed why a zero hidden vector can still allow changing gates, and why the coupled version of Q2 stays at or below $0.5$. The [vocabulary appendix](vocabulary/README.md) includes [activation saturation](vocabulary/README.md#activation-saturation) and [coupled gates](vocabulary/README.md#cifg).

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
- [x] Explain the trade-off between retaining and writing with coupled LSTM gates.
- [x] Compute the direct cell and forget preactivation gradients for one timestep.
- [x] Explain when changing the GRU update gate leaves the output unchanged.
- [x] Implement a GRU step with guidance and check its states and gradients against PyTorch.
- [x] Implement an LSTM step with guidance and check both states and gradients against PyTorch.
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

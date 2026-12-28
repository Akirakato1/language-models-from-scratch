# Research notes

[Progress](../journal.md) · [Discussion](../conversations/README.md) · [Reference experiments](../reference-runs.md)

## 2026-12-28 · When does weight sharing help?

**Question.** Did the shared scalar make faster progress because sharing improves optimization, or because the step was larger?

**Derivation.** At a point $(w,w)$ where the untied partials are $(4,6)$, the tied gradient is $4+6=10$. SGD at learning rate $0.01$ therefore moves the tied point by $(-0.10,-0.10)$ in the two-coordinate representation. Independent SGD moves it by $(-0.04,-0.06)$. The orthogonal projection of that independent update onto the diagonal is $(-0.05,-0.05)$. A tied learning rate of $0.005$ reproduces this projected update.

**Implication.** The [original one-step loss comparison](../conversations/2026-12-28.md#turn-06) mixed the effect of sharing with a step-size difference. The projected step illustrates the difference for SGD. Adaptive optimizers require their own analysis.

**Next experiment.** Compare the [three decoders](../labs/03-decoder.md) on one-hop and two-hop retrieval with identical splits and paired seeds. Record stored parameters, model calls, tokens, time and exact match. Compare matched token budgets with matched compute budgets. Six-digit copying and the four-digit decoder task have different training protocols. Keep their results separate.

## 2026-12-28 · What does a permutation change?

A fixed permutation preserves information. It changes which coordinates a small convolutional filter can access together. In the [dense-network derivation](../conversations/2026-12-28.md#turn-12), matched initialization requires permuting the first layer's columns too. A dense layer can **compensate** for that permutation. A trained dense network with unchanged weights need not be invariant to permuting its inputs.

**Open test.** Use one minibatch, a fixed permutation and plain SGD. Compare logits before and after one update using matched parameters, then repeat with an unpermuted initialization as a negative control. Record the maximum absolute difference.

## Paper trail

| Primary source | Relevance | Test or limitation |
|---|---|---|
| [Bahdanau et al.](https://arxiv.org/abs/1409.0473) | Retrieve a source-dependent context at each decoding step. | [Notebook](../labs/recurrent-memory.ipynb) uses a one-directional encoder and a toy copying task. |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Scaled dot products and head factorization. | [Lab 2](../labs/02-attention.md) checks causality and gradients. |
| [Universal Transformers](https://arxiv.org/abs/1807.03819) | Recurrence over depth. | Compare fixed passes and shared weights before adaptive mechanisms. |
| [GLM-5.4 configuration](https://huggingface.co/zai-org/GLM-5.4/raw/main/config.json) and [design](https://docs.z.ai/guides/llm/glm-5.4) | Compare the published schedule and the small model's repeated middle block. | [Architecture notes](../architecture.md) separate disclosed dimensions from local approximations. |

## For each new study

Record the date, question, prediction, original source and version, implementation or commit, data split, command, seed, compute budget, metric with units, measured result, competing explanation and next test. Distinguish a paper's claim, a derivation and a local observation. Link the code and preserve failures that change the interpretation.

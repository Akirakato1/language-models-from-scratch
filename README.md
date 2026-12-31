# Language models from scratch

A research notebook for revisiting graduate AI, implementing language models and testing design decisions found in frontier systems. The central question is **when does reusing computation improve a model under a fixed resource budget?** GLM-5.4 provides the motivating case. The experiments use small models trained from scratch.

[Current progress](journal.md) · [Study dialogue](conversations/README.md) · [Vocabulary](vocabulary/README.md) · [Research notes](research/README.md) · [28-week roadmap](ROADMAP.md)

## Start with a result

A GRU decoder copied six-digit sequences using either a fixed encoder summary or a new weighted combination of encoder states at each step. On 256 held-out sequences after 250 updates, the first model copied **52.7%** exactly. The model with additive attention copied **100%**. Replacing its learned attention distribution with uniform weights at evaluation reduced exact match to **2.7%**.

[![Measured exact-match curves and a heatmap of attention on a six-digit input](labs/recurrent-copy.png)](labs/recurrent-memory.ipynb)

This is a single-seed teaching run. Attention adds parameters, and changing weights at inference also changes the input distribution seen by the decoder. [Open the executed notebook](labs/recurrent-memory.ipynb) to inspect the controls, reproduce the run or change the task.

## Study and build

| Question | Material | Implementation |
|---|---|---|
| Why do gradients add when weights are shared? | [First 20 minutes](START.md#the-first-20-minutes) | [Gradient discussion](conversations/2026-12-28.md#turn-03) |
| Why can a cell retain a gradient while its forget gate learns slowly? | [LSTM derivation and inductive biases](labs/lstm-derivation.md) | [Manual backpropagation through time](labs/lstm_gradients.py) |
| Can I rebuild a GRU and an LSTM from their equations? | [Recurrent workbook](labs/recurrent_workbook.py) | [Compare states and gradients with PyTorch](labs/check_recurrent.py) |
| How much can one previous token predict? | [Cross-entropy and bigrams](labs/01-loss.md) | NumPy backward pass |
| How can a position retrieve information? | [Causal attention](labs/02-attention.md) | Masked multi-head attention |
| What does repeating a block cost? | [Decoder](labs/03-decoder.md) | RMSNorm, SwiGLU and three weight schedules |
| How do we assess generation? | [Byte language model](labs/04-bytes.md) | Sampling and held-out bits per byte |
| How does this relate to a frontier model? | [GLM-5.4 architecture](architecture.md) | [Proposed studies](ROADMAP.md) |

## Reproduce the baselines

The initial experiments ran on CPU with Python 3.9.13, NumPy 1.26.4 and PyTorch 2.4.1. The standalone notebook also uses Matplotlib. The Python demos train from local material without model downloads.

```sh
python check.py --reference
python experiment.py --steps 120 --seed 7
python text_lab.py --steps 1200 --seed 7
```

[Reference measurements](reference-runs.md) include three paired seeds for the short copy experiment. The text experiment uses [the original introduction](START.md) as part of its fixed reading list so this index and the dialogue can grow independently.

The [workbook](workbook.py) starts with incomplete functions. Run `python check.py 1` while implementing the first lab, then `python experiment.py bigram --mine`. The [worked solutions](reference.py) and baseline experiments were prepared with AI assistance. [The journal](journal.md) records the learner's own attempts and unresolved questions separately.

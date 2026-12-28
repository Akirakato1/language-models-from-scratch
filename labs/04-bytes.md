# 04 · The same decoder learns text

[Previous](03-decoder.md) · [Workbook](../workbook.py) · [Roadmap](../ROADMAP.md)

**Aim** — Turn conditional copying into a next-byte language model. Allow two sessions. Run `python text_lab.py` to see the reference experiment or build your version first.

## What changes?

The copy task predicts one of four answer digits at selected positions. This lab trains the same decoder on every transition in a window. A byte is a member of a 256-symbol vocabulary. UTF-8 uses one byte for ASCII and sometimes several bytes for one Unicode character. A sampled byte string can be invalid UTF-8. Decoding for display and measuring the probability of raw bytes are separate operations.

[The trainer](../text_lab.py) joins the introduction, roadmap, architecture guide and first two labs with blank lines. It reserves Lab 3 as a validation document. All files are read locally with normalized newlines. Edits change the experiment. Keep a fixed version of the notes while comparing runs. The documents share vocabulary and formatting, so the score measures a narrow form of generalization.

## A · Construct batches

Implement `windows(stream, starts, length)`. The first two arguments are one-dimensional integer tensors. Return $X$ and $Y$ with shape $[B,T]$ where $X_{b,t}=s_{i_b+t}$ and $Y_{b,t}=s_{i_b+t+1}$. Do it with a vector of offsets and broadcasting.

- For the bytes of `train`, use starts `[0,1]` and length 3. Write down both input and target rows.
- In a stream of $N$ bytes, derive the largest allowed start and the exclusive upper bound for `torch.randint`. How many bytes are needed for a window of length 64?
- Run `python check.py 4`. Read the validation start indices in [text_lab.py](../text_lab.py). Each scored byte should count exactly once. What context does the first prediction of each window lose?

## B · Generate

Implement `generate` in the workbook. The model is already in evaluation mode. Its inputs and outputs use the same vocabulary. Keep the prompt in the returned tensor. At each step,

1. Supply only the last `context` IDs to the model. Explain why absolute position embeddings require a policy for sequences beyond the trained length.
2. Take the logits at the final position. At temperature zero choose an argmax per row. For positive $\tau$, use $\operatorname{softmax}(z/\tau)$ and `torch.multinomial` with one sample and the supplied `generator=rng`. Reject negative temperatures.
3. Append the new column of IDs to the full history. Never append probabilities.

```powershell
python check.py 4
python check.py
python text_lab.py --mine
python text_lab.py --mine --temperature 0
```

The trainer resets the seed and retrains for each run. The temperature acts only on sampling. Predict which reported quantities should be identical under those two commands. The displayed sample escapes control bytes and marks invalid sequences through replacement decoding.

## C · Compare against a serious baseline

The score is mean held-out negative log probability measured in bits per byte (BPB). Uniform predictions cost $\log_2 256=8$ BPB. The second baseline counts adjacent bytes in training with smoothing,

$$
q(j\mid i)=\frac{n_{ij}+0.01}{\sum_k n_{ik}+256(0.01)}.
$$

A smoothed table can beat a small neural model after a short run. Why might it learn common punctuation and letter pairs quickly? Given validation BPB $b$, compute perplexity $2^b$. Why should you avoid comparing perplexity per byte directly to perplexity per subword token?

| Run | Initial BPB | Final BPB | Bigram BPB | Sample failure |
|---|---:|---:|---:|---|
| Shared, 300 updates | | | | |
| Single, 300 updates | | | | |
| Shared, 300 updates, greedy | | | | |

**Further experiment** — Train with `--mode single --steps 400` and compare with `--mode shared --steps 300`. Both use 1,200 block calls per training stream across updates. Quantify the difference in training tokens and explain why this still falls short of an equal-FLOP experiment.

**Exit ticket** — Identify evidence of local spelling, long-range dependence and memorization separately. Can these samples support all three conclusions? Propose a diagnostic that could disprove your preferred interpretation.

After recording your results, compare the [reference runs](../reference-runs.md), including the longer training curve.

**Next** — In [the roadmap](../ROADMAP.md), replace bytes with a reversible subword tokenizer, keeping the underlying documents fixed.

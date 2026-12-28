# Building a language model from scratch

**First question** — If you run the same neural network twice, what changes about its predictions, its cost and its gradient?

That question leads straight into [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4). We'll start with a calculation you can do on paper, build a decoder that learns a measurable rule, then reuse it to generate text. Later you'll compare ways to spend a fixed memory or compute budget. Assume prior exposure to linear algebra, probability and backpropagation. Revisit each idea when an experiment needs it.

[First lab](labs/01-loss.md) · [Architecture notes](architecture.md) · [Long-term plan](ROADMAP.md) · [Your lab log](journal.md)

## The first 20 minutes

**1. Predict.** Suppose the middle of a network is just $f_w(h)=wh+1$. Start with $h_0=1$, use $w=2$ and run it twice. Set the target to 5 and the loss to $L=\tfrac12(h_2-5)^2$.

- Work out $h_1$, $h_2$ and $dL/dw$ by hand.
- Replace the two occurrences of $w$ with independent $u$ and $v$, both initialized to 2. Compute the two partial derivatives.
- What breaks if you stop the gradient at $h_1$? Would the forward prediction give the bug away?

<details>
<summary>Check your reasoning after writing an answer</summary>

The activations are 3 and 7. The untied function is $v(u+1)+1$. At this point, the first weight contributes $(7-5)v=4$ and the second contributes $(7-5)(u+1)=6$. Tying imposes $u=v=w$, so by the chain rule the derivative is **10**. You can also differentiate $w^2+w+1$ directly. Detaching after the first use leaves the forward value at 7 and drops the gradient to 6.

This same identity becomes a test on thousands of parameters in Lab 3. It holds when both copies start equal and the computations agree. An optimizer step can move them apart.

</details>

**2. Run.** From the project folder in PowerShell, use the existing `python` interpreter. First see initialization, then training. Every run starts fresh.

```powershell
python experiment.py --steps 0
python experiment.py
```

The input `0121|` asks for the answer `0121`. The four labels are digits. Only answer positions count toward the loss. A bigram model sees only the most recent symbol. A Transformer can look back at the entire visible prefix. Which model has enough information to choose the first digit after `|`?

| Output | How to read it |
|---|---|
| `params` and `calls` | Count distinct trainable scalars and decoder block applications separately. |
| `bits/digit` | Average surprise on correct answers with the true preceding digits supplied. Lower is better. |
| `conflict` | Same loss after shifting the source digits by one modulo four while leaving the answers unchanged. A large increase shows dependence on the source. |
| `exact` | Fraction of held-out prompts answered perfectly by greedy decoding with no answer supplied. |

The model with one pass through its middle block is `single`. The `shared` model runs that block twice. The `untied` model initializes a separate copy for the second call. Only the latter two should have identical outputs at step zero.

**3. Build.** Open [Lab 1](labs/01-loss.md) and [workbook.py](workbook.py). Implement `examples`, run `python check.py 1` and follow the first failing check. Start [your log](journal.md) with one prediction you made before running the code. It's fine to stop there today.

## The first four labs

| Lab | What you implement | What counts as understanding |
|---|---|---|
| [01 · Loss and the limits of context](labs/01-loss.md) | Label alignment, log-sum-exp, analytic gradients and a bigram | Prove a two-bit lower bound and reproduce it with gradient descent. |
| [02 · Who can read what?](labs/02-attention.md) | Masked attention, head splitting and merging | Predict a three-token forward pass and demonstrate that a suffix cannot alter an earlier output. |
| [03 · Reusing depth](labs/03-decoder.md) | RMSNorm, SwiGLU, a residual block and three decoders | Predict parameter counts, verify gradient sharing and conduct a controlled comparison. |
| [04 · From digits to prose](labs/04-bytes.md) | Byte windows and autoregressive sampling | Score unseen prose, compare baselines and diagnose generated text. |

The [roadmap](ROADMAP.md) gives later projects on tokenization, optimization, inference, experts, sparse retrieval, recurrence, post-training and systems. Only the opening four labs have starter code here. Work at the pace of the checks and explanations.

## How to work

- Use `python check.py 2` for a specific lab and `python check.py` for the full workbook. The starter functions are intentionally unfinished. A pending exercise stops the checker.
- `python experiment.py` and `python text_lab.py` run the worked version. Add `--mine` to use your code end to end. No silent substitution. [reference.py](reference.py) contains spoilers. `python check.py --reference` tests just that version.
- Begin on CPU. The current environment has Python 3.9, NumPy 1.26 and PyTorch 2.4 CPU. These programs use only NumPy, PyTorch and the standard library. They need no model download, account, training service or GPU setup. On another machine use PyTorch 2.4 or later with NumPy.
- The exercises use NumPy for explicit gradients and PyTorch for tensor primitives, linear maps, embeddings, autograd and AdamW. You implement the attention mechanism, residual blocks and sequence model. Fused attention is an independent oracle in the checker.
- For tutoring, bring the last entry in [journal.md](journal.md), your derivation and the first failing check. Try “Ask me one question about the assumption I missed. Give a hint before showing code.” Rebuild one function from memory at the next sitting.

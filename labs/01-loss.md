# 01 · How much does a token tell you?

[Home](../README.md) · [Workbook](../workbook.py) · [Next lab](02-attention.md)

**Aim** — Distinguish an optimization problem from missing information. Budget two sessions of 45–75 minutes. Start with paper and NumPy.

## The experiment

There are $4^4=256$ strings of four digits from `0,1,2,3`. For each string, give a model the string and a separator and ask it to copy the string. [copy_task.py](../copy_task.py) reserves strings whose sum is 0 modulo 4 for evaluation. The other 192 form the training set. The split happens before making examples.

A language model factors a joint probability into conditional probabilities. Here the source $s$ is given and the answer $y$ has four positions,

$$
p_\theta(y\mid s)=\prod_{t=0}^3 p_\theta(y_t\mid s,\text{separator},y_{<t}).
$$

Training supplies the true preceding answer tokens. This is **teacher forcing**. Causality lets us evaluate all four conditionals together. Free generation has to supply its own preceding answers.

### A · Locate the supervision

For `0312`, the sequence is `0312|0312`. The supervised pairs are aligned as follows.

```text
input index       0 1 2 3 4 5 6 7
input ID          0 3 1 2 4 0 3 1
scored target     . . . . 0 3 1 2
```

The separator is an input-only symbol. A dot means there is no loss at this position. We only predict four classes. The last answer digit never appears as its own input at the prediction position.

1. Write `examples(digits)` in [workbook.py](../workbook.py). Input is a NumPy `int64` array of shape `[B,4]`. Return `x` of shape `[B,8]` and `y` of shape `[B,4]`. Preserve batch size one.
2. Run `python check.py 1`. Seeing `PASS check_shift` before the next incomplete function is progress.
3. If you mistakenly put the current target in its input slot, what mapping would a model learn? Sketch a solution that never reads the source.

### B · From a likelihood to a gradient

A logit $z_j$ is an unrestricted real score. Exponentiating makes scores positive. Dividing by the sum makes them a categorical distribution. For a row with gold class $c$,

$$
p_j=\frac{e^{z_j}}{\sum_k e^{z_k}},\qquad
\ell(z,c)=-\log p_c=\log\sum_k e^{z_k}-z_c.
$$

**Work by hand first.** For $z=(\log 2,0,0,0)$ and $c=1$ using zero-based indices, compute the probabilities, loss and four derivatives. If you descend the gradient, which logit goes up? Derive the answer by differentiating the two terms of $\ell$ separately.

Implement `loss_and_grad(logits, targets)` with input shapes `[N,C]` and `[N]`. Return the scalar mean loss in natural log units and the gradient of that mean with shape `[N,C]`. Use NumPy, no autograd. Keep the input unmodified.

- Subtract the per-row maximum before exponentiation. Prove that adding a constant to every entry in a row leaves the loss unchanged.
- Evaluate the log probability directly from the shifted scores. A correct class can have a probability that rounds to zero even after shifting. Test $z=(1000,-1000)$ with target 1.
- Every gradient row must sum to approximately zero. Explain this using the shift invariance you just proved.

<details>
<summary>Hand calculation and a hint about reduction</summary>

The probabilities are $(2,1,1,1)/5$. The loss is $\log 5$. For a single row the gradient is $(0.4,-0.8,0.2,0.2)$. The log-sum-exp term contributes $p_j$ and the target term contributes $-\mathbf 1[j=c]$. For a mean of $N$ rows, divide every row's gradient by $N$ once. The extreme example has loss approximately 2000.

</details>

### C · Train the smallest model

A **bigram** table $W\in\mathbb{R}^{5\times4}$ has one row per previous symbol. To score the next digit, look up $z=W_{i,:}$ and apply softmax. The integer row selection is equivalent to multiplying a one-hot row by $W$. Which method uses less work?

Implement `table_loss(table, previous, targets)`. The two ID vectors each have length $N$. Gather rows, reuse your function from B and return the loss and a gradient shaped like the table. Different examples often use the same row. Derive the backward pass for that case before coding.

<details>
<summary>If the finite-difference test fails on repeated IDs</summary>

For each table element, sum all incoming gradients whose previous ID matched its row. Buffered NumPy advanced indexing with `+=` can lose repeated writes. Try a loop first, then investigate `np.add.at`. Compare with `(L(W+hE)-L(W-hE))/(2h)` where $E$ selects a single parameter and $h=10^{-5}$ in float64.

</details>

```powershell
python check.py 1
python experiment.py bigram --mine --steps 0
python experiment.py bigram --mine
```

## D · Prove the limit

Pick the second and third source digits. In the evaluation split, how many strings contain those two values at those positions? How many in training? Repeat with just the first digit fixed. Use the result to find the best possible next-digit distribution given only the previous symbol, including the separator. Convert your answer to bits by dividing nats by $\ln 2$.

<details>
<summary>Proof and interpretation</summary>

Fix any two digits. Choose a third freely. Exactly one of the four remaining choices meets the sum constraint. That gives 4 strings in evaluation and 12 in training per ordered pair at any two distinct positions. Fix just one digit and the counts are 16 and 48. Thus each previous symbol has a uniform conditional distribution over answers, including the first prediction after the separator.

For the uniform conditional $U$, the expected loss under prediction $q$ in bits is $H_2(U)+D_{\mathrm{KL},2}(U\Vert q)\geq 2$. Every deterministic top-1 guess based only on that symbol is right 25% of the time. Giving the model the entire source makes the ideal conditional entropy zero. The gap is available information, not an assurance that a particular optimizer will recover it.

</details>

**Exit ticket** — Explain why a loss plateau near two bits could be a successful training run. Then change the split on paper. If the first source digit were always 0 in training, which step of your proof would fail?

**Next** — [Make the source accessible through attention](02-attention.md).

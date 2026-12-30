# Can a GRU with an extra reset reproduce a tanh RNN?

[Study question](../conversations/2026-12-30.md#turn-07) · [Original modification](README.md#gru-reset) · [Gradient check](../labs/zero_reset_gradients.py) · [Training comparison](../labs/zero_reset_tasks.py)

The learner proposed that two recurrent architectures with equal trainable budgets should have similar classification, generation and gradient behavior once we remove the explicit memory path. There are three separate questions here. Can the models represent the same predictions? Can they transmit the same signals back through time? Will an optimizer find those solutions?

**Performance on unseen inputs.** The learner's main question concerns the last of these. In a repeat with a new split and five fresh training seeds, the vanilla RNN copied 100% of the five-symbol sequences correctly. The modified cell scored 0% from ordinary random starts and 98.18% when initialized to behave like a smaller random tanh RNN. All models had 941 trainable scalars. The last two had identical architecture. [Jump to the training results](#results).

## 1. An exact construction

We study the [modified cell](../conversations/2026-12-30.md#turn-05) that multiplies the old-state term by the reset gate. Clamp that gate to zero for all steps. The [standard GRU](https://docs.pytorch.org/docs/2.9/generated/torch.nn.GRUCell.html) would still have its direct path. For the modified cell, write

$$
q_t=(1-z_t)\odot n_t,\quad z_t=\sigma(Ax_t+Bq_{t-1}+d),\quad n_t=\tanh(Cx_t+e).
$$

Take any vanilla tanh RNN of the same width,

$$
s_t=Wx_t+Uh_{t-1}+b,\qquad h_t=\tanh(s_t).
$$

Encode the hidden state by $q_t=(h_t+\mathbf 1)/4$, so $h_t=4q_t-\mathbf 1$. For example, $-0.8$ and $0.8$ are represented by $0.05$ and $0.45$. A positive state can carry signed information relative to $0.25$.

Set $q_0=(h_0+\mathbf 1)/4$, fix the candidate at $1/2$ in every coordinate, and make the update gate $z_t=\sigma(-2s_t)$. The identity $2\sigma(2s)-1=\tanh(s)$ gives

$$
q_t=\tfrac12(1-\sigma(-2s_t))=\tfrac12\sigma(2s_t)
=\frac{\mathbf 1+\tanh(s_t)}4.
$$

This recovers the required encoding at every step. All that the gate needs is an affine transformation of the current input and the encoded state. Expanding $-2s_t$ gives

$$
A=-2W,\qquad B=-8U,\qquad d=2U\mathbf 1-2b.
$$

Use $C=0$ and $e=\operatorname{atanh}(1/2)\mathbf 1$ for the fixed candidate. A linear prediction head with bias $Rh_t+a$ becomes $4Rq_t+(a-R\mathbf 1)$. Equal logits for every prefix give equal class probabilities and equal next-token distributions, hence the same distribution over generated sequences with the same decoding policy.

**Scope.** This is a one-way construction. Hard-coding the constant candidate uses no trainable candidate parameters, so the encoded model can use the same number of learned scalars as the tanh model. Allowing the candidate to learn a function of the input changes the budget. The training comparison below includes those extra parameters and adjusts width.

## 2. What happens to the gradients?

At corresponding states in the construction, the scalar changes of coordinates cancel, including across multiple steps,

$$
\frac{\partial q_T}{\partial q_0}
=\tfrac14 I\frac{\partial h_T}{\partial h_0}4I
=\frac{\partial h_T}{\partial h_0}.
$$

The trainable coordinates are different. Holding the other native weights fixed, $A=-2W$ gives $\nabla_A L=-\tfrac12\nabla_W L$ at matched settings for the same output loss. An ordinary SGD step of the same size on just that matrix produces one quarter of the equivalent change in $W$. Differentiating through the mapping with $W$ itself as the learned parameter would recover the original gradient.

For an arbitrary input-dependent candidate in this modified cell, the one-step state derivative is

$$
\frac{\partial q_t}{\partial q_{t-1}}
=-\operatorname{diag}\big(n_t\odot z_t\odot(1-z_t)\big)B.
$$

The candidate can make this small even at the sigmoid's steepest point. A vanilla RNN has $\operatorname{diag}(1-h_t^2)U$ instead. Both accumulate products of matrices through time. Equal parameter counts impose no equality on those products.

**Numerical check.** On the 625 held-out sequences below, seed 17, width 24 and float64, the largest absolute discrepancies were $2.00\times10^{-15}$ for logits and $6.11\times10^{-16}$ for the five-step state Jacobian. Autograd verified the input weight gradient relation for first-symbol cross-entropy. The norm ratio was $0.5$. This check compares equal widths before training.

<a id="results"></a>

## 3. Learning with 941 trainable parameters

Both tasks read all five symbols of a sequence. The classifier predicts the first symbol. A separately trained generator must reproduce all five in order. It predicts the first from the final state, then receives the correct preceding symbol during training and its own highest-scoring prediction during evaluation. The metric is exact match on unseen sequences. These are short memory tasks.

Each symbol is a five-dimensional one-hot vector. A bias can be folded into every input column. The script uses no cell biases, a five-way output with bias, and no unused reset parameters. Counts include the output head.

| Model | Width | Trainable count | Initial state and weights |
|---|---:|---|---|
| Vanilla tanh | 26 | $26^2+10(26)+5=941$ | Zero state, Xavier uniform |
| Modified, random | 24 | $24^2+15(24)+5=941$ | Zero state, Xavier uniform |
| Modified, encoded | 24 | $24^2+15(24)+5=941$ | State $0.25$, mapping from a random width-24 tanh recurrence |

The encoded initialization was tried after seeing the ordinary random runs. It changes several quantities together, including the initial state, the scale and offset of the projections and the readout. Its candidate starts at $0.5$ for each symbol and remains trainable. The encoded and randomly initialized modified models use exactly the same update rule. They are separate training runs.

**Held-out exact match, percent.** Each entry is a mean and sample standard deviation across five seeds, rounded to two decimals.

| Task | Adam learning rate | Vanilla tanh | Modified, random | Modified, encoded |
|---|---:|---:|---:|---:|
| First symbol | 0.003 | 100.00 ± 0.00 | 16.48 ± 0.69 | 100.00 ± 0.00 |
| First symbol | 0.010 | 100.00 ± 0.00 | 17.25 ± 1.06 | 100.00 ± 0.00 |
| Copy all five | 0.003 | 100.00 ± 0.00 | 0.03 ± 0.07 | 84.03 ± 6.90 |
| Copy all five | 0.010 | 100.00 ± 0.00 | 0.03 ± 0.07 | 98.05 ± 1.76 |

**Repeat with a fresh split.** After the exploratory comparison we fixed the rate at 0.01. We reshuffled the same universe of 3,125 sequences using split seed 29 and trained new models from scratch with seeds 6 through 10. This checks sensitivity to the sampled sequences and training seeds within the same problem. The two splits can overlap.

| Task | Vanilla tanh | Modified, random | Modified, encoded |
|---|---:|---:|---:|
| First symbol | 100.00 ± 0.00 | 17.86 ± 0.92 | 100.00 ± 0.00 |
| Copy all five | 100.00 ± 0.00 | 0.00 ± 0.00 | 98.18 ± 1.66 |

**Initial gradient propagation.** For each example take $J=\partial h_5/\partial h_0$ in each model's own state coordinates. Compute $\sqrt{\operatorname{mean}_{\text{examples}}\lVert J\rVert_F^2/H}$, where $H$ is the width. This measures how much a typical small change in the initial state affects the final state, before training. Averaging this statistic over the five seeds gave $0.550$ for tanh, $8.95\times10^{-7}$ for the random modified cell and $0.515$ for the encoded start. It measures state sensitivity, not a particular parameter gradient.

**Reproduce from the project root**

```sh
python labs/zero_reset_gradients.py
python labs/zero_reset_tasks.py
python labs/zero_reset_tasks.py --replicate
```

We used PyTorch 2.4.1 on one CPU thread. The training and initial sensitivity comparisons use float32. Shuffle all $5^5=3125$ sequences with seed 17 for the first split or 29 for the repeat, train on 2,500 and evaluate on 625. Each of the 60 exploratory and 30 repeat runs uses 400 Adam updates with batches of 64 sampled with replacement and cross-entropy averaged over target positions. We pair runs by batch order using the model seed plus 100 for each batch sampler. The scripts print each seed's scores. There is no external data or pretrained model.

**Interpretation.** The exact construction establishes representability. The short training runs show that equal budgets can have very different gradient propagation and learning outcomes. The encoded start shows that the modified cell can learn these tasks. We used one sequence length, two rates, unequal widths and a fixed update budget. Changing one initialization choice at a time would help isolate the cause. These results do not predict performance on natural language or standard GRUs.

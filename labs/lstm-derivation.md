# LSTM, one derivative at a time

[Study log](../journal.md) · [Worked notebook](recurrent-memory.ipynb) · [Manual gradient check](lstm_gradients.py)

Start with the observation from the [study discussion](../conversations/2026-12-29.md#turn-05). When we hold the gates fixed, the derivative with respect to the old memory is the forget gate. This statement is correct. It opens up three separate questions.

1. How much of an old value reaches the next memory?
2. How much of that memory can the rest of the network see?
3. How readily can training change the decision to remember?

Work through **one step** first. Stop at each prediction before opening its answer. Next, unroll the recurrence to see what survives across time. Finally, follow the loss backward and check the gradients numerically. The last section gives a two-step counterexample to a tempting shortcut.

## 1. Choose a state and a rule

We study a single, forward LSTM layer without peephole connections, projection or dropout. This means that its gate computations see the new input $x_t$ and previous hidden state $h_{t-1}$. They have no separate link from the cell state. We use the modern [LSTMCell equations](https://docs.pytorch.org/docs/2.9/generated/torch.nn.LSTMCell.html) and combine the two implementation biases into one for the derivation.

An architecture is a design choice. Here we motivate each choice and then derive its consequences. **Inductive bias** means the structure we favor before fitting data. A unit that *can* retain the subject of a sentence might learn to do so, but nothing reserves one coordinate for grammar.

Suppose the sentence begins “The key to the cabinets …”. The singular subject *key* matters when predicting *is* or *are*. Some information should survive the plural distractor *cabinets*, while other features can update.

A vanilla recurrent cell uses the same transition at every position,

$$
h_t=\tanh(Uh_{t-1}+Vx_t+b).
$$

For a scalar hidden state and recurrent weight $u$, differentiation gives

$$
\frac{\partial h_t}{\partial h_{t-1}}=u(1-h_t^2),\qquad
\frac{\partial h_T}{\partial h_0}=\prod_{t=1}^T u(1-h_t^2).
$$

Repeated transformations create a problem. A local factor of $0.9$ repeated 100 times leaves about $0.0000266$ of the incoming derivative. A factor of $1.1$ repeated 100 times multiplies it by about 13,781. These are illustrative local factors. A vector RNN uses products of Jacobian matrices.

**Design choice.** Keep the shared transition, but give it two state variables. A cell $c_t$ holds information. A visible state $h_t$ feeds the next gate calculations and any output head.

**Inductive bias.** Earlier observations can be summarized in a fixed-width, causal state. The same rule is useful at different positions. This is efficient for streams, but the model has to carry relevant information forward. The basic cell cannot directly revisit arbitrary earlier inputs.

<a id="memory-gates"></a>

## 2. Build one coordinate of memory

[Vocabulary for this section](../vocabulary/README.md#lstm-gates) · [Gate exercises](../conversations/2026-12-29.md#turn-08)

Begin with a scalar register. The most conservative update is $c_t=c_{t-1}$. We will add three decisions to this identity. For a single coordinate, ordinary multiplication suffices.

### 2.1 Retain a fraction

$$
c_t^{\rm retained}=f_t c_{t-1},\qquad f_t=\sigma(a^f_t).
$$

Let $a^f_t$ be a learned score, or preactivation. The sigmoid $\sigma(a)=1/(1+e^{-a})$ maps it to $(0,1)$. The gate's name can be confusing. A **large forget gate retains more**. Values 0 and 1 below refer to ideal limiting cases.

$$
\frac{\partial c_t^{\rm retained}}{\partial c_{t-1}}=f_t,\qquad
\frac{\partial c_t^{\rm retained}}{\partial f_t}=c_{t-1}.
$$

**Inductive bias.** The direct memory path can preserve or attenuate a coordinate independently. It cannot reverse its sign, amplify it or mix it into a different coordinate on this path. A later writing operation can do all three through feedback. [Gers, Schmidhuber and Cummins](https://pubmed.ncbi.nlm.nih.gov/11032042/) motivate adaptive forgetting in streams without explicit reset points.

### 2.2 Propose signed content

$$
g_t=\tanh(a^g_t).
$$

This is the candidate formerly written as $\tilde c_t$. It ranges between $-1$ and $1$. It can propose adding positive evidence, subtracting evidence or making almost no change.

**Inductive bias.** The model constructs bounded, signed increments from the current observation and previous visible state. This bounds one write. It does not impose a fixed bound on accumulated memory.

### 2.3 Decide whether to write

$$
i_t=\sigma(a^i_t),\qquad u_t=i_t g_t,\qquad c_t=f_t c_{t-1}+u_t.
$$

Here $g_t$ answers “what?” and $i_t$ answers “how much?”. Distributing the differential across the products gives

$$
dc_t=f_t\,dc_{t-1}+c_{t-1}\,df_t+g_t\,di_t+i_t\,dg_t.
$$

The coefficient on each small change becomes a factor in backpropagation.

**Inductive bias.** Retention and writing are independent decisions. If we forced $i_t=1-f_t$, the update would be a convex combination of old and proposed values. With two free gates the model can accumulate a new increment while retaining the old value, or erase the old value without writing anything.

| $f_t$ | $i_t$ | Idealized update | Behavior |
|---:|---:|---|---|
| 1 | 0 | $c_t=c_{t-1}$ | Hold |
| 0 | 0 | $c_t=0$ | Clear |
| 0 | 1 | $c_t=g_t$ | Replace |
| 1 | 1 | $c_t=c_{t-1}+g_t$ | Accumulate |

The [coupled input and forget gate](../vocabulary/README.md#cifg) (CIFG) imposes $i_t+f_t=1$. [Greff et al., “LSTM Variants”](https://arxiv.org/pdf/1503.04069#page=5) compute $f_t$ from $i_t$. Our exercise computes $i_t$ from $f_t$. Both give the same constraint.

For one coordinate the update is a [convex combination](../vocabulary/README.md#convex-combination). With $c_0=0$ and $g_t=0.5$, each update lies between the previous value and $0.5$. Thus even 100 writes cannot take the cell above $0.5$. Compare the [independent gates in Q2](../conversations/2026-12-29.md#turn-09).

**Pause.** Could a cell rise from 0.8 to 1.3 in one step even though the candidate is bounded?

<details>
<summary>Check</summary>

Yes. For example, $f=0.875$, $i=0.75$ and $g=0.8$ give $0.7+0.6=1.3$. The sum has no final tanh on the cell path. Each step increases the absolute value by at most one, so $|c_t|\leq |c_0|+t$.

</details>

### 2.4 Decide what is visible

$$
o_t=\sigma(a^o_t),\qquad h_t=o_t\tanh(c_t).
$$

The output gate modulates the exposed state. Treating the two inputs of the readout as independent gives

$$
\frac{\partial h_t}{\partial o_t}=\tanh(c_t),\qquad
\frac{\partial h_t}{\partial c_t}=o_t(1-\tanh^2(c_t)).
$$

**Inductive bias.** Stored information and communication can be controlled separately. The visible state stays bounded. Hiding a coordinate also reduces its immediate effect on the following gates because those gates read $h_t$. Even with an open output gate, a large $|c_t|$ can cause [activation saturation](../vocabulary/README.md#activation-saturation) in the readout.

### 2.5 Run the same example forward

Take $c_{t-1}=0.8$, $g_t=-0.5$, $f_t=0.75$, $i_t=0.20$ and $o_t=0.60$. These are values after activation. We will construct their preactivations below.

$$
\begin{aligned}
\text{retained} &= 0.75(0.8)=0.60,\\
\text{written} &= 0.20(-0.5)=-0.10,\\
c_t &= 0.60-0.10=0.50,\\
h_t &= 0.60\tanh(0.50)\approx 0.277270.
\end{aligned}
$$

**Pause.** Set only $o_t$ to 0. Which state changes? To restore the original 0.8 exactly under the earlier “hold and hide” instructions, what should all three gates do?

<details>
<summary>Check</summary>

Closing the output makes $h_t=0$ while $c_t=0.50$ remains. Holding and hiding the original value uses $f_t=1$, $i_t=0$, $o_t=0$, giving $c_t=0.8$ and $h_t=0$. The next visible state can still change when the next output gate opens.

</details>

<a id="gate-values"></a>

## 3. Where the gate values come from

Return to column vectors. At position $t$, concatenate the previous visible state and the new token embedding,

$$
z_t=\begin{bmatrix}h_{t-1}\\x_t\end{bmatrix}\in\mathbb R^{H+D}.
$$

For $k\in\{i,f,g,o\}$ define

$$
W_k=[U_k\;\;V_k],\quad
a_t^k=W_k z_t+b_k=U_k h_{t-1}+V_k x_t+b_k.
$$

Each row computes one scalar [preactivation](../vocabulary/README.md#preactivation). $U_k$ is $H\times H$, $V_k$ is $H\times D$, and $b_k$ has $H$ entries. The four projections can be packed into one matrix multiplication. We use the order input, forget, candidate, output throughout the code.

The [logistic sigmoid](../vocabulary/README.md#sigmoid) gives $\sigma(0)=0.5$. We use $o_t=0$ in Q4 as an idealized limit. [Appendix 2](../conversations/2026-12-29.md#turn-12) shows how a new observation can nearly close a gate even when the previous hidden value is nonzero.

$$
\begin{aligned}
i_t&=\sigma(a_t^i),& f_t&=\sigma(a_t^f),\\
g_t&=\tanh(a_t^g),& o_t&=\sigma(a_t^o),\\
c_t&=f_t\odot c_{t-1}+i_t\odot g_t,&
h_t&=o_t\odot\tanh(c_t).
\end{aligned}
$$

The symbol $\odot$ means elementwise multiplication. **Dense projections mix information across coordinates. Elementwise gates decide what happens at each destination coordinate.** That separation lets a whole context make a local retention decision.

To reproduce the example with a scalar and zero input weights, choose biases using $\operatorname{logit}(p)=\ln(p/(1-p))$ and $\operatorname{arctanh}(g)=\tfrac12\ln((1+g)/(1-g))$.

$$
a^f=\ln 3,\quad a^i=-\ln 4,\quad a^g=-\tfrac12\ln 3,\quad a^o=\ln(3/2).
$$

Zero weights give the same decisions every step. Learned nonzero weights let a different token or previous state change the gate values. The parameter $b_f$ can favor a longer or shorter default timescale without imposing a particular behavior on every sequence.

<a id="parameter-count"></a>

### Revisit the parameter count

At $D=300$ and $H=512$, your earlier 813 counts **one row plus its bias**. There are $512$ rows in each of four projections.

$$
P=4H(H+D+1)=4\cdot512\cdot813=1{,}665{,}024.
$$

In [Q3](../conversations/2026-12-29.md#turn-10) we compute $i_t=1-f_t$ and remove the separate input-gate projection. That saves $512\cdot813=416{,}256$ parameters and leaves $1{,}248{,}768$ in the one-bias cell. The input still reaches the forget gate, the candidate and the output gate.

PyTorch stores separate input and recurrent biases. Their sum enters the affine map, so the equivalent two-bias count is $4H(H+D+2)=1{,}667{,}072$. The two parameterizations can match at a given step. An optimizer updating both biases at the same learning rate can change their sum by a different amount.

For batch size $B$ and length $T$, dense forward work scales as $O(BTH(D+H))$. With conventional full backpropagation the saved recurrent activations take $O(BTH)$ space, in addition to inputs and parameter-related storage. Streaming inference retains $2BH$ state scalars, excluding model weights, temporary buffers and any stored outputs. Increasing $T$ does not add parameters.


## 4. Unroll the memory path

For one coordinate, let $u_t=i_tg_t$. Substitute the previous update into the next one,

$$
\begin{aligned}
c_1&=f_1c_0+u_1,\\
c_2&=f_2f_1c_0+f_2u_1+u_2,\\
c_3&=f_3f_2f_1c_0+f_3f_2u_1+f_3u_2+u_3.
\end{aligned}
$$

Each write is retained by every **later** forget gate. The current forget gate acts on the older memory before this write.

$$
c_T=\left(\prod_{k=1}^T f_k\right)c_0
+\sum_{s=1}^T\left(\prod_{k=s+1}^T f_k\right)i_sg_s.
$$

An empty product is 1. This expansion is exact for the gates realized on a particular sequence. Perturbing $c_0$ can also change those gates through $h$, which matters when differentiating.

For constant $f$ and constant write $u$, the geometric sum gives

$$
c_T=f^T c_0+u\frac{1-f^T}{1-f}\quad (0\leq f<1).
$$

- With $u=0$ the initial memory decays.
- With constant $u$ and $0\leq f<1$, the state approaches $u/(1-f)$.
- In the ideal limit $f=1$, the cell accumulates as $c_0+Tu$.

**Inductive bias.** A coordinate can act like a leaky accumulator with an input-dependent rate. Different coordinates can operate on different timescales. There is no guarantee the optimizer discovers the right duration.

For constant $0<f<1$, solve $f^n=1/2$ to get the half-life $n=\ln(1/2)/\ln f$. Keeping half a direct signal for 1,000 steps requires $f=2^{-1/1000}\approx0.999307$. Retaining a useful fact also depends on later writes, exposure and feedback.

<a id="recall"></a>

### 4.1 Can two different memories give the same final state?

In [Q5](../conversations/2026-12-29.md#turn-13) the direct derivative is close to one. For any step $j$,

$$
P=\prod_{k=1}^T f_k=f_j\prod_{k\ne j}f_k\le f_j.
$$

Every factor is at most one, so a later forget gate cannot compensate for a small earlier factor. The signed writes in the sum above can still cancel the retained contribution. This is one example of [memory interference](../vocabulary/README.md#memory-interference).

**Try it.** Start with two different cell values. Keep the forget gates constant with $f=0.99^{1/10000}$ and write nothing until the final step. Two different final inputs produce opposite candidates. Predict the two final values and their derivatives before running the block in a Python session with PyTorch.

```python
import torch

steps = 10_000
f = 0.99 ** (1 / steps)
c0 = torch.tensor([0.5, -0.5], dtype=torch.float64, requires_grad=True)
c = c0
for _ in range(steps - 1):
    c = f * c
g = torch.tensor([-0.55, 0.55], dtype=torch.float64)
c = f * c + 0.9 * g
(dc,) = torch.autograd.grad(c.sum(), c0)
print(c.detach().tolist(), dc.tolist())
torch.testing.assert_close(c, torch.zeros_like(c), atol=1e-10, rtol=0)
torch.testing.assert_close(dc, torch.full_like(dc, 0.99), atol=1e-10, rtol=0)
```

The two batch elements are independent, so differentiating their sum gives each element's derivative with respect to its own initial value. The final cell values agree to within floating-point precision and both derivatives are $0.99$ to the displayed tolerance. In exact arithmetic both final cells are zero, hence so are both hidden states. A decoder given only that final state cannot infer the original sign.

This deterministic calculation uses the [cell update](#memory-gates) on CPU with fixed gates and candidates independent of $c_0$. It requires no training or random seed. A learned LSTM may use feedback or other coordinates to retain the sign. The example isolates what the direct derivative alone guarantees.

## 5. Learn the difference between two gradients

For one coordinate, hold the other inputs of this update fixed. Write $a=a_t^f$ and $f=\sigma(a)$. Then

$$
\begin{aligned}
\frac{\partial c_t}{\partial c_{t-1}}\bigg|_{h_{t-1},x_t}&= f,\\
\frac{\partial c_t}{\partial f}&=c_{t-1},\\
\frac{df}{da}&=\frac{e^{-a}}{(1+e^{-a})^2}=f(1-f),\\
\frac{\partial c_t}{\partial a}&=c_{t-1} f(1-f).
\end{aligned}
$$

The first derivative answers “can an old signal pass through?”. The last answers “how sensitive is this update to changing the controller?”. If $a=wz+b$ for a scalar feature $z$ and the arriving cell gradient is $\bar c_t$, then the contribution from this use is

$$
\left.\frac{\partial L}{\partial w}\right|_t
=\bar c_t\,c_{t-1}f(1-f)z.
$$

| $f$ | Direct retention | Sigmoid slope | Cell sensitivity to the forget score, $c_{t-1}=0.8$ |
|---:|---:|---:|---:|
| 0.5 | 0.5 | 0.25 | 0.2 |
| 0.9999 | 0.9999 | 0.00009999 | 0.000079992 |

Since $f(1-f)=1/4-(f-1/2)^2$, the slope peaks at $1/2$. Near 1 the controller receives a much smaller local gradient, all else equal. The shared weight may still get strong gradients from other positions. This saturation is an optimization consequence of the gate choice.

**Pause.** Suppose $c_{t-1}=0$ and $f_t=0.5$. Can this step alone tell the forget gate how much to retain?

<details>
<summary>Check</summary>

No. Even at the largest sigmoid slope, $c_{t-1}f_t(1-f_t)=0$. There was no old value on which this decision could act. The local derivative of the new cell with respect to a perturbation of the old cell is still 0.5.

</details>

## 6. Backpropagation through time, step by step

Use column gradients, with $\bar v=\nabla_v L$. We train on $L=\sum_{t=1}^T\ell_t(h_t)$. For a final-only loss, set all earlier $\ell_t$ to zero. A mean loss divides each local seed by the number of scored items. Assume inputs are supplied externally and there is no direct loss on $c_t$.

### 6.1 Start at the objective

Let $d_t=\nabla_{h_t}\ell_t$. For the check script we choose

$$
\ell_t=\frac12\Vert h_t-y_t\Vert^2,\quad d_t=h_t-y_t.
$$

For a language model with logits $l_t=Rh_t+b_y$, probabilities $p_t=\operatorname{softmax}(l_t)$ and correct index $j$,

$$
\begin{aligned}
\ell_t&=\log\sum_k e^{l_{t,k}}-l_{t,j},\\
\bar l_t&=p_t-e_j,\\
d_t&=R^\top(p_t-e_j).
\end{aligned}
$$

Here $e_j$ is the one-hot target. The output head receives contributions $\bar l_t h_t^\top$ for $R$ and $\bar l_t$ for $b_y$. This is the same logit derivative as [Lab 1](01-loss.md).

<a id="cell-gradient"></a>

### 6.2 Add both routes from the future

Process $t=T,T-1,\ldots,1$. Let $r_t$ be the gradient that arrives at $h_t$ from the next step's four projections. Let $q_t$ be the gradient arriving at $c_t$ from the next step's direct memory path. Initialize $r_T=q_T=0$.

First combine the gradients reaching the visible state,

$$
\bar h_t=d_t+r_t.
$$

For $h_t=o_t\odot\tanh(c_t)$, the ordinary product rule gives

$$
dh_t=\tanh(c_t)\odot do_t+o_t\odot(1-\tanh^2(c_t))\odot dc_t.
$$

Multiply by the incoming gradient, collect the coefficients of each differential and add the cell gradient from the next step,

$$
\begin{aligned}
\bar o_t &= \bar h_t\odot\tanh(c_t),\\
\bar c_t &= q_t+\bar h_t\odot o_t\odot(1-\tanh^2(c_t)).
\end{aligned}
$$

The addition in the second line is essential. Closing the output gate suppresses the current readout route, while $q_t$ can still carry a future learning signal.

[Appendix 1 · Why does the cell gradient have two terms?](../conversations/2026-12-29.md#turn-07)

<a id="split-memory"></a>

### 6.3 Split the memory update

Reuse the differential from section 2.3. Each incoming edge of the addition receives the same $\bar c_t$. Each factor of a product receives that gradient times the other factor.

$$
\begin{aligned}
q_{t-1}&=\bar c_t\odot f_t,\\
\bar f_t&=\bar c_t\odot c_{t-1},\\
\bar i_t&=\bar c_t\odot g_t,\\
\bar g_t&=\bar c_t\odot i_t.
\end{aligned}
$$

$q_{t-1}$ is the direct contribution only. At the next backward iteration we add the contribution through $h_{t-1}$.

<a id="forget-practice"></a>

**Practice · One step through the forget gate.** Take $c_{t-1}=0.5$, a fixed write of $0.1$ and an [upstream gradient](../vocabulary/README.md#upstream-gradient) of $\bar c_t=2$. At $f_t=0.5$ the direct path sends $2(0.5)=1$ to the previous cell. The gradient reaching $f_t$ is also $2(0.5)=1$, this time because the old cell is $0.5$. The [local derivative](../vocabulary/README.md#local-derivative) of the sigmoid is $0.5(1-0.5)$, giving a forget preactivation gradient of $0.25$.

Predict both the direct cell gradient and the forget preactivation gradient when $f_t=0.99$. Change only the gate. [Study question](../conversations/2026-12-30.md#turn-02)

<details>
<summary>Check your prediction with PyTorch</summary>

Run this in a Python session with PyTorch. The scalar loss $L=2c_t$ supplies the same incoming gradient in both trials. The old cell and the forget score are independent inputs here, isolating these two paths from hidden-state feedback. The example uses CPU tensors and no randomness.

```python
import math
import torch

for f in (0.5, 0.99):
    old = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    score = torch.tensor(math.log(f / (1 - f)), dtype=torch.float64, requires_grad=True)
    gate = score.sigmoid()
    cell = gate * old + 0.1
    d_old, d_gate, d_score = torch.autograd.grad(2 * cell, (old, gate, score))
    print(f"f={f:.2f}  direct={d_old.item():.4f}  gate={d_gate.item():.4f}  score={d_score.item():.4f}")
```

| Forget value | Direct gradient to the old cell | Gradient to the gate output | Gradient to the preactivation |
|---:|---:|---:|---:|
| 0.5 | 1 | 1 | 0.25 |
| 0.99 | 1.98 | 1 | 0.0099 |

The middle gradient is $\bar c_t c_{t-1}$ in both trials. Only the sigmoid slope changes between that gradient and the preactivation gradient. This isolates how [activation saturation](../vocabulary/README.md#activation-saturation) affects the signal for learning at this step. The [recurrent state](../vocabulary/README.md#recurrent-state) can still change substantially through a new write, as in the [follow-up example](../conversations/2026-12-30.md#turn-03).

</details>

### 6.4 Differentiate the nonlinearities

Let $\delta_t^k=\nabla_{a_t^k}L$. A sigmoid contributes $s(1-s)$ and a tanh contributes $1-\tanh^2(a)$. Substituting the upstream terms gives

$$
\begin{aligned}
\delta_t^i &= \bar c_t\odot g_t\odot i_t\odot(1-i_t),\\
\delta_t^f &= \bar c_t\odot c_{t-1}\odot f_t\odot(1-f_t),\\
\delta_t^g &= \bar c_t\odot i_t\odot(1-g_t^2),\\
\delta_t^o &= \bar h_t\odot\tanh(c_t)\odot o_t\odot(1-o_t).
\end{aligned}
$$

For a sanity check, if $i_t$ is tiny, the candidate has little influence on memory and receives a small gradient from that step.

### 6.5 Differentiate each affine map

For one row $j$ of $a=Wz+b$, $a_j=\sum_m W_{jm}z_m+b_j$. Thus

$$
\frac{\partial L}{\partial W_{jm}}=\delta_j z_m,\quad
\frac{\partial L}{\partial b_j}=\delta_j,\quad
\frac{\partial L}{\partial z_m}=\sum_j W_{jm}\delta_j.
$$

Collecting entries produces an outer product for the weights and a transpose multiplication for the inputs. At step $t$, for each projection $k$,

$$
\Delta W_{k,t}=\delta_t^k z_t^\top,\qquad
\Delta b_{k,t}=\delta_t^k.
$$

Here $\Delta$ denotes a **gradient contribution**, before the optimizer acts. All four maps used the same $z_t$, so their contributions add. Split at the same index used for concatenation,

$$
\begin{bmatrix}r_{t-1}\\\bar x_t\end{bmatrix}
=\sum_{k\in\{i,f,g,o\}} W_k^\top\delta_t^k .
$$

Now repeat section 6.2 one step earlier using $r_{t-1}$ and $q_{t-1}$. The last pair $r_0,q_0$ gives the derivatives with respect to independent initial states. Fixed zero initial states need no optimizer updates.

### 6.6 Accumulate the shared gradients

There is a single $W_k$ and $b_k$ for all sequence positions. The chain rule at a shared parameter gives

$$
\nabla_{W_k}L=\sum_{t=1}^T\delta_t^k z_t^\top,\qquad
\nabla_{b_k}L=\sum_{t=1}^T\delta_t^k.
$$

This is the same identity as the [two uses of a scalar weight](../START.md#the-first-20-minutes). Gradients add across **uses** of a parameter, and derivatives multiply along **paths** in the computation. Cancellation, amplification and loss normalization all influence magnitude. Backpropagation differentiates the architecture. It introduces no new architectural assumption here.

### 6.7 Trace the numerical example backward

Use the forward values from section 2.5. For a local sensitivity calculation choose $L=h_t$ so that $\bar h_t=1$ and set $q_t=0$. A real training objective supplies its own incoming gradient.

| Quantity | Calculation | Approximate value |
|---|---|---:|
| Cell gradient | $0.6(1-\tanh^2(0.5))$ | 0.471869 |
| Direct old-cell gradient | $0.471869(0.75)$ | 0.353901 |
| Forget score gradient | $0.471869(0.8)(0.75)(0.25)$ | 0.070780 |
| Input score gradient | $0.471869(-0.5)(0.2)(0.8)$ | −0.037749 |
| Candidate score gradient | $0.471869(0.2)(1-0.5^2)$ | 0.070780 |
| Output score gradient | $\tanh(0.5)(0.6)(0.4)$ | 0.110908 |

The input gradient has a negative sign because writing more of a negative candidate lowers the visible output. This sign check is often more revealing than a close numerical match.

## 7. Why the full derivative can differ from the forget-gate product

The direct product $\prod f_t$ is one path through the network. A change in memory can also affect the next gate calculations through the visible state.

```text
c0 ─────► c1 ──────────────────────► c2
           │                          ▲
           └──► h1 ──► candidate g2 ──┘
```

### 7.1 Two steps you can compute by hand

Take a scalar cell. All three gates are fixed at $1/2$ and only the candidate uses feedback, with strength $r$.

$$
g_t=\tanh(r h_{t-1}),\qquad
c_t=\tfrac12 c_{t-1}+\tfrac12 g_t,\qquad
h_t=\tfrac12\tanh(c_t).
$$

Evaluate at $c_0=h_0=0$ while varying $c_0$ independently of $h_0$. All states equal zero at the evaluation point, so every tanh derivative is 1. The first step gives

$$
\frac{dc_1}{dc_0}=\frac12,\qquad
\frac{dh_1}{dc_0}=\frac12\frac{dc_1}{dc_0}=\frac14.
$$

Differentiate the next update,

$$
\frac{dc_2}{dc_0}
=\underbrace{\frac12\frac{dc_1}{dc_0}}_{\text{direct}}
+\underbrace{\frac12 r\frac{dh_1}{dc_0}}_{\text{feedback}}
=\frac14+\frac{r}{8}.
$$

For $r=-2,0,2$ the total derivative is $0,0.25,0.50$ respectively. The direct path is 0.25 every time. For $r>6$ the total exceeds 1 at this evaluation point, even though both forget gates are 0.5.

### 7.2 Optional matrix form

For a general LSTM, treat $c_{t-1}$ and $h_{t-1}$ as the independent inputs of one state transition. Suppress the time index on current activations and write $D(v)=\operatorname{diag}(v)$. Define

$$
\begin{aligned}
F &= D(f),\\
A &= D(c_{t-1}\odot f\odot(1-f))U_f\\
&\quad+D(g\odot i\odot(1-i))U_i\\
&\quad+D(i\odot(1-g^2))U_g,\\
B &= D(o\odot(1-\tanh^2(c_t))),\\
C &= D(\tanh(c_t)\odot o\odot(1-o))U_o.
\end{aligned}
$$

The cell differential is $dc_t=F\,dc_{t-1}+A\,dh_{t-1}$, with input and parameters held fixed. The hidden differential is $dh_t=B\,dc_t+C\,dh_{t-1}$. Substitute the first into the second to get

$$
J_t=\frac{\partial(c_t,h_t)}{\partial(c_{t-1},h_{t-1})}
=\begin{bmatrix} F&A\\BF&BA+C\end{bmatrix}.
$$

The full state derivative is $J_T J_{T-1}\cdots J_1$. In two steps its upper-left block is $F_2F_1+A_2B_1F_1$. The second term is exactly the route through $h_1$ above. BPTT applies transposed Jacobians to incoming gradients and adds local losses. The implementation avoids building these large matrices explicitly.

## 8. What to verify yourself

Run this from the repository root,

```sh
python labs/lstm_gradients.py
```

The [verification code](lstm_gradients.py) uses seed 23, a four-step sequence, two input dimensions, three hidden dimensions and float64 CPU tensors. It checks both forward states and the hand-derived backward pass against `torch.nn.LSTMCell`, checks one forget weight by central differences, then tests the feedback example. See the [measured results and limits](../research/README.md#lstm-check).

Try these in order before you move on.

1. Close the output gate at step 2 and reopen it at step 3. Give an example where loss at step 3 supplies a gradient to $c_2$ despite $h_2$ being zero.
2. Derive the contribution to $W_f$ from memory. Explain the roles of $c_{t-1}$, the sigmoid slope and $z_t^\top$.
3. If $f=0.9999$ but subsequent candidates keep writing, does a strong direct gradient guarantee accurate recall? Give a counterexample.
4. In a scratch copy of the check, omit the incoming cell gradient from the future. Predict whether a one-step test could detect that bug. Then run the four-step comparison.

<details>
<summary>Reasoning checks</summary>

1. For ideal gates, $f_3=o_3=1$, $i_3=0$ and $L=h_3$ give $\partial L/\partial c_2=1-\tanh^2(c_2)$ along the cell path. This can be nonzero when $o_2=0$.
2. The contribution is $(\bar c_t\odot c_{t-1}\odot f_t\odot(1-f_t))z_t^\top$. The previous content determines what retention affects, the sigmoid slope measures local controllability, and the row of features distributes credit to each incoming weight.
3. A write equal to $-f c_{t-1}$ cancels the retained value at that input. For $c_{t-1}=0.4$, $i_t=0.5$ and $g_t=-0.79992$ achieve this. The partial derivative with the gates and candidate fixed is still 0.9999.
4. A terminal-only one-step calculation starts with zero incoming gradient from future cells, so dropping it goes undetected. Multiple steps test this dependency.

</details>

**Reading.** The [PyTorch cell reference](https://docs.pytorch.org/docs/2.9/generated/torch.nn.LSTMCell.html) specifies the implementation convention. [Learning to Forget](https://pubmed.ncbi.nlm.nih.gov/11032042/) explains the motivation for selective resets. [LSTM: A Search Space Odyssey](https://arxiv.org/abs/1503.04069) examines which components matter empirically. Its ablations address a different question from the local derivatives derived here.

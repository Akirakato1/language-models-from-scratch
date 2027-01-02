# Research notes

[Progress](../journal.md) · [Discussion](../conversations/README.md) · [Reference experiments](../reference-runs.md)

<a id="lstm-resume"></a>

## 2027-01-02 · Can we resume after token 60?

Run `python labs/lstm_resume.py` from the project root. The [experiment](../labs/lstm_resume.py) uses the [workbook encoder](../labs/recurrent_workbook.py) with fixed random weights and inputs, zero initial states and the same 32 sequences in the same order throughout. Each sequence has 100 steps of width 300 and the hidden width is 512. Seed 31, PyTorch 2.4.1, CPU float32, one thread, inference mode.

Passing $(h_{60}, c_{60})$ to the second call reproduced the entire uninterrupted hidden sequence and both final states exactly. In the [comparison](../conversations/2027-01-02.md#turn-09), replacing only $c_{60}$ with zeros gave a maximum absolute hidden-state error across batch rows and coordinates of $0.290685$ at token 61 and $5.96\times10^{-8}$ at token 100. The small final error is specific to this untrained example. The test covers forward values only.

<a id="lstm-encoder"></a>

## 2027-01-02 · Which state belongs at position zero?

Run `python labs/check_recurrent.py lstm` from the project root. The [encoder checks](../labs/check_recurrent.py) compare the [workbook loop](../labs/recurrent_workbook.py) with a single forward layer of [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html) using identical parameters and random initial states. Seed 31 at the start of the suite, PyTorch 2.4.1, CPU float64. With batch size 2, input width 3, hidden width 4 and lengths 1 and 5, all outputs, both final states and input gradients under the same random output gradient matched. Length 1 isolates the [initial-state question](../conversations/2027-01-02.md#turn-08).

For the class example, repeat the [batching setup](../labs/lstm_batching.py) through input creation with seed 31, CPU float32, one thread and inference mode. Use `lstm_encode` with zero initial states and the same cell parameters. The output was `[32, 100, 512]` and each final state was `[32, 512]`. The first position matched a single `LSTMCell` call on `x[:, 0, :]`. The last matched the returned hidden state exactly. These checks assume nonempty sequences of equal length without padding and do not measure model quality.

<a id="lstm-batching"></a>

## 2027-01-02 · What changes when we trade batch size for sequence length?

Run `python labs/lstm_batching.py` from the project root. The [timing script](../labs/lstm_batching.py) uses the [workbook LSTM](../labs/recurrent_workbook.py) in inference mode, synthetic embeddings of width 300 and a randomly initialized hidden width of 512. Seed 31, PyTorch 2.4.1, CPU float32, one thread. After one warm-up per shape, each shape ran eight times in rotating order. The measured interval includes zero-state initialization and the Python loop. It excludes input creation, model loading and any queueing.

| Independent rows | Steps per row | Total positions | Median batch time | Positions per second |
|---:|---:|---:|---:|---:|
| 1 | 100 | 100 | 24.90 ms | 4,016 |
| 8 | 100 | 800 | 112.46 ms | 7,114 |
| 32 | 100 | 3,200 | 278.64 ms | 11,484 |
| 8 | 400 | 3,200 | 434.42 ms | 7,366 |

The two 3,200-position runs reuse the same synthetic values. Regrouping them changes where memory resets. This compares execution time for different workloads. To test output consistency, we separately encoded the same 100-position sequence alone and as row zero of the 32-row batch. The maximum absolute differences were $1.73\times10^{-7}$ for the final hidden state and $2.68\times10^{-7}$ for the final cell. Both passed the numerical comparison.

The [study question](../conversations/2027-01-02.md#turn-07) also concerns quality. This untrained model has no prediction target. Testing accuracy would require a trained model and a task where additional context might matter. These times depend on the hardware and implementation and cannot establish an optimal batch size.

<a id="lstm-workbook"></a>

## 2027-01-02 · Does the hidden state expose the current write?

Run `python labs/check_recurrent.py lstm` from the project root. The [checker](../labs/check_recurrent.py) starts with $c_{t-1}=0$, zero weights, $i=f=o=0.5$ and $g=0.8$. The candidate bias is $\operatorname{atanh}(0.8)$. The [workbook implementation](../labs/recurrent_workbook.py) returned $c_t=0.4$ and $h_t=0.5\tanh(0.4)\approx0.189974$. It also passed the check for the derivative of the hidden state with respect to that bias.

Two separate checks reproduced the [initial mistakes](../conversations/2027-01-02.md#turn-06). Without transposition, the first multiplication attempted $[2,3]$ times $[16,3]$. With both transposes fixed, reading the previous cell still produced a hidden value of zero in the first-write case.

The corrected implementation matched [PyTorch LSTMCell](https://docs.pytorch.org/docs/2.9/generated/torch.nn.LSTMCell.html) for both states at every step and for gradients with respect to inputs, both initial states, weights and biases. The four $(B,D,H,T)$ cases were $(2,3,4,1)$, $(1,4,2,3)$, $(3,2,5,4)$ and $(2,4,4,2)$. Seed 31, PyTorch 2.4.1, CPU float64. These short tests check numerical agreement. They do not evaluate training or long-range recall.

<a id="gru-workbook"></a>

## 2027-01-02 · Checking the assembled GRU

Run `python labs/check_recurrent.py gru` from the project root. The [guided implementation](../labs/recurrent_workbook.py) passed the [equal-choice test](#recurrent-workbook) and all four [state and gradient comparisons](../labs/check_recurrent.py) with [PyTorch GRUCell](https://docs.pytorch.org/docs/2.9/generated/torch.nn.GRUCell.html). The inputs, initial hidden state, weights and biases all participated in the gradient checks. Seed 31, PyTorch 2.4.1 on CPU, float64. The $(B,D,H,T)$ cases were $(2,3,4,1)$, $(1,4,2,3)$, $(3,2,5,4)$ and $(2,4,4,2)$.

The last case targets the [earlier projection error](../conversations/2027-01-02.md#turn-02). With $D=H=4$, both `x` and `h` fit the recurrent weight matrix. In a separate negative test with seed 31, using `x` instead of `h` in that projection caused a mismatch at step one. These checks cover short sequences and local gradients. They do not measure training quality or long-term recall.

<a id="recurrent-workbook"></a>

## 2026-12-31 · Recurrent workbook checks

Start with [the learner functions](../labs/recurrent_workbook.py). Use the commands from the repository root after filling in the respective function.

```sh
python labs/check_recurrent.py gru
python labs/check_recurrent.py lstm
```

The [first check](../labs/check_recurrent.py) uses a hidden state and candidate of $0.5$ and update gates of $0.1$, $0.5$ and $0.9$ in three coordinates. With zero recurrent weights, the gate and candidate do not depend on the old state. The output stays at $0.5$ and the update bias gradient is zero. The gradient of the summed output with respect to the old state still equals the three update gate values.

The remaining tests use seed 31, CPU float64 and one, three and four timesteps. They compare every state and the gradients of a randomly weighted sum of the last states with respect to inputs, starting states, weights and biases. Gate order follows [GRUCell](https://docs.pytorch.org/docs/2.9/generated/torch.nn.GRUCell.html) and [LSTMCell](https://docs.pytorch.org/docs/2.9/generated/torch.nn.LSTMCell.html). The matching [notebook functions](../labs/recurrent-memory.ipynb) passed in PyTorch 2.4.1 when adapted to return just the new states. The first check detected the [extra reset](../conversations/2026-12-30.md#turn-06). These are tutor checks on short examples. Independent learner work and long-sequence testing remain open.

<a id="gru-gradients"></a>

## 2026-12-31 · Four paths through a GRU

Run `python labs/gru_gradients.py` from the project root. The [check](../labs/gru_gradients.py) uses the [PyTorch GRUCell convention](https://docs.pytorch.org/docs/2.9/generated/torch.nn.GRUCell.html) in our [notebook](../labs/recurrent-memory.ipynb). It tests the [corrected scalar derivative](../conversations/2026-12-31.md#turn-04) on a separate example in which all paths are active.

Take $h=0.8$, $W_{hr}=2$, $W_{hz}=1$, $W_{hn}=0.5$ and $b_{hn}=0.2$. The input is zero. Biases set $r=z=n=0.5$, so $u=W_{hn}h+b_{hn}=0.6$, $r'=0.5$ and $z'=0.25$. PyTorch 2.4.1, float64 on CPU. All weights and biases are explicitly assigned, so no random seed, data or training is needed.

| Path | Contribution | Value |
|---|---|---:|
| Direct carry | $z$ | 0.50000 |
| Through the update gate | $(h-n)z'$ | 0.07500 |
| Through the candidate's recurrent projection | $(1-z)(1-n^2)rW_{hn}$ | 0.09375 |
| Through the reset gate | $(1-z)(1-n^2)u r'$ | 0.11250 |

The sum, PyTorch autograd and a central finite difference with step $10^{-6}$ gave **0.78125000** to eight decimal places. This checks one scalar transition. It leaves long-sequence behavior and matrix ordering in vector cells untested.

## 2026-12-30 · What can the modified GRU learn at the same parameter budget?

The [derivation and experiment](zero-reset.md) show how to encode a tanh RNN exactly, compare the state and weight gradients, and test first-symbol recall and sequence copying with 941 trainable parameters per model.

<a id="gru-reset"></a>

## 2026-12-30 · Does a zero reset keep a GRU at zero?

**Question.** The [modified update](../conversations/2026-12-30.md#turn-06) uses $r_t$ in the final sum as well as inside the candidate, replacing the standard $z_t h_{t-1}$ with $z_t r_t h_{t-1}$. Can the state become nonzero again after the extra reset erases it?

**Method.** From the project root run `python labs/gru_reset.py`. The [scalar trace](../labs/gru_reset.py) follows the [notebook](../labs/recurrent-memory.ipynb) and [GRUCell equations](https://docs.pytorch.org/docs/2.9/generated/torch.nn.GRUCell.html). Both versions start at $0.8$ and use $n_t=\tanh(x_n+r_t h_{t-1})$ with the identity recurrent projection. They receive the same gate values and projected inputs, then each uses its own previous state. This deterministic CPU test uses Python's math library. There is no training, dataset or random seed.

| Step | Projected input | Reset | Update | Standard state | Modified state |
|---|---:|---:|---:|---:|---:|
| $t$ | $0$ | 0 | 0.9 | 0.720000 | 0.000000 |
| $t+1$ | $\tanh^{-1}(0.6)$ | 0 | 0.5 | 0.660000 | 0.300000 |
| $t+2$ | $0$ | 0.5 | 0.5 | 0.489260 | 0.149443 |

**Interpretation.** At $t+1$ the new input supplies a candidate of $0.6$. At $t+2$ the modified version retains $0.5(0.5)(0.3)=0.075$ directly and adds $0.5\tanh(0.15)$ through the candidate. The original information lost at $t$ stays lost. We supply gates by hand, using zero as an idealized limit. This isolates the two update rules and makes no prediction about the gates a trained model would learn.

<a id="lstm-check"></a>

## 2026-12-29 · Is the full LSTM derivative the forget-gate product?

**Prediction.** In the [two-step derivation](../labs/lstm-derivation.md), fixed gates of 0.5 give a direct memory derivative of 0.25. The total derivative at zero is $0.25+r/8$ when the candidate reads the previous hidden state with weight $r$. The initial hidden state is held fixed.

**Method.** Run `python labs/lstm_gradients.py`. The [reference implementation](../labs/lstm_gradients.py) evaluates an analytic scalar example and a seeded, four-step vector sequence with input width 2, hidden width 3 and summed half-squared error at every step. Seed 23, PyTorch 2.4.1+cpu and float64. No training or data split is involved. The [LSTMCell equations](https://docs.pytorch.org/docs/2.9/generated/torch.nn.LSTMCell.html) define the gate convention.

**Measured.** At $r=-2,0,2$ autograd returned $0,0.25,0.50$ respectively. For the vector case the maximum absolute deviation between manual and autograd gradients across inputs, initial states, weights and combined bias was $5.55\times10^{-17}$. The first input weight of the first forget row had derivative 0.05382883 with both the manual method and a central difference of step $10^{-5}$, rounded to eight decimals.

**Scope.** This checks local sensitivity on small examples. It does not measure long-context recall. A useful follow-up is to vary the feedback weight and initial state independently and inspect when the two routes cancel.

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

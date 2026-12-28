# 03 · Can a network reuse its own weights?

[Previous](02-attention.md) · [Workbook](../workbook.py) · [Next](04-bytes.md)

**Aim** — Build three trainable decoders from the same pieces. Budget two to three sessions. Predict the parameter counts and the initial outputs before running them.

## A · Keep the scale under control

Write `rms_norm(x, scale, eps)`. With a learned vector $g\in\mathbb{R}^d$,

$$
R(x;g)=g\odot x\left(\frac1d\sum_{j=1}^{d} x_j^2+\epsilon\right)^{-1/2}.
$$

Operate over the last dimension independently for every token. Put epsilon inside the square root. Try $x=(3,4)$ and $x=(5,5)$ with unit scale. What would subtracting the mean do to the second vector? For which scalings $a$ is $R(ax)$ approximately $R(x)$? Read the motivation in [RMSNorm](https://arxiv.org/abs/1910.07467).

## B · A decoder block

Each residual branch adds a correction. When its output is small the incoming signal can still pass directly through the addition. The attention branch mixes positions. The second branch transforms each resulting token independently. Pre-normalize each branch's **input**, keeping an unnormalized residual path.

$$
u=x+\operatorname{MultiHead}(R_1(x)),\qquad
b=R_2(u),\qquad
y=u+W_{\rm down}\big[\operatorname{SiLU}(W_{\rm gate}b)\odot W_{\rm up}b\big].
$$

Here $\operatorname{SiLU}(z)=z\sigma(z)$. The multiplicative gate acts on features within a token. Later you'll encounter separate mechanisms for expert choice and loop updates. Consult [GLU Variants](https://arxiv.org/abs/2002.05202) after tracing both paths.

Implement `Block(width, heads, hidden)`. Let $d$ be `width` and $f$ be `hidden`. Use these attribute names so the checker can inspect each operation.

| Attribute | Type and dimensions |
|---|---|
| `heads` | Integer. Require $d$ divisible by the head count. |
| `norm1` and `norm2` | Independent `nn.Parameter` vectors of $d$ ones. |
| `qkv` and `out` | Bias-free `nn.Linear` layers $d\to3d$ and $d\to d$. |
| `gate` and `up` | Two distinct bias-free linear maps $d\to f$. |
| `down` | Bias-free linear map $f\to d$. |

Use `multi_head` from Lab 2 and `F.silu`. Don't add dropout in this experiment. How many parameters belong to the attention projections, the two scales and the feed-forward sublayer? Run `python check.py 3`.

## C · From blocks to a model

Implement `Decoder`. In this order create `token` and `position` as learned `nn.Embedding` tables of shapes `[inputs,d]` and `[context,d]`, a final `norm` vector of $d$ ones, a bias-free `readout` mapping $d\to\text{outputs}$ and `blocks` as an `nn.ModuleList` of distinct `Block` objects. Preserve this initialization order across modes so equal seeds produce identical common parameters.

| Mode | Stored blocks | `self.order`, applied left to right |
|---|---:|---|
| `single` | 3 | `(0,1,2)` |
| `shared` | 3 | `(0,1,1,2)` |
| `untied` | 4 | `(0,1,2,3)` |

For `untied`, after creating all blocks, copy block 2's initial state into 3 and then 1's into 2 using `load_state_dict`. This preserves the same final block as the other modes while giving the two middle copies equal values and independent storage. For `shared`, call the same object twice on successive states.

Add token and absolute position embeddings. Pass the sum through the schedule. Apply final RMSNorm and the readout at each position. Return unnormalized scores of shape `[B,T,outputs]` for any $1\le T\le\text{context}$. The trainer handles loss alignment. Match the device of `ids` when constructing positions.

**Before running**, derive parameter counts for $d=32,f=64$, five input symbols, eight positions and four output classes. Distinguish parameters from activation storage during training.

<details>
<summary>Parameter audit</summary>

There are $4d^2+3df+2d=10{,}304$ parameters per block. Outside those blocks there are $(5+8+1+4)d=576$. A three-block model has 31,488 parameters. Four independent blocks have 41,792. Autograd needs information about both uses of a shared block to differentiate the loss.

</details>

## D · A controlled experiment

```powershell
python check.py 3
python experiment.py --mine --steps 0
python experiment.py --mine --steps 12
python experiment.py --mine
```

Record the results in [your log](../journal.md). Repeat 12 updates with `--seed 11` and `--seed 19`. The trainer uses a separate random stream for minibatches so changing model construction cannot silently change the training examples.

1. **Gradient identity.** Let $F(a,b)$ be the loss of the untied model. Derive $\nabla_w F(w,w)$ and connect it to the scalar exercise in the [introduction](../README.md). Read `check_tying` in [check.py](../check.py). Why is comparing gradients before an optimizer step more informative than comparing weights after AdamW?
2. **Two controls.** Compare single with shared at equal parameter count. Then compare shared with untied at equal block calls. Which costs change? How would you approximately match the number of block applications by changing the number of training steps? What happens to tokens seen?
3. **Causality.** In evaluation mode, logits for a prefix should agree with the corresponding rows computed with a longer suffix. Explain why this check catches errors that a high exact-match score can miss.
4. **Intervention.** The conflict score changes the source but keeps the old labels. A high loss here shows sensitivity to the source. It does not identify the learned algorithm. What other intervention could distinguish position-by-position copying from a shortcut?

**Exit ticket** — If all models reach 100%, what can you still infer? Propose a harder task before interpreting the tiny loss differences. For example, give a list of key-value pairs followed by a key, make the first retrieved value another key, and score the value reached after two lookups. Split by unseen mappings. Keep one-hop and two-hop scores separate.

Our loop isolates weight sharing. GLM-5.4 adds gates, sparse attention and cross-pass memory. Compare the [architecture notes](../architecture.md) before [training on real text](04-bytes.md).

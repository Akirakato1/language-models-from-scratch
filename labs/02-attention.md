# 02 · How does a position read earlier tokens?

[Previous](01-loss.md) · [Workbook](../workbook.py) · [Next](03-decoder.md)

**Aim** — Replace one-symbol lookup with differentiable retrieval. Allow two sessions of about an hour. A useful companion is section 3.2 of [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

## One query, three records

Suppose a sequence contains facts you can retrieve by a key. A **query** describes what a position needs. A **key** describes how to find a position. A **value** carries what that position can supply. In self-attention all three come from learned transformations of the same hidden sequence. The highest scoring key influences the output most. A weighted average allows a gradient to change how strongly the model selects each record.

For a single head let $Q,K,V\in\mathbb{R}^{T\times D}$. Row $i$ asks a question and column $j$ identifies a possible source. The proposed operation is

$$
S_{ij}=\frac{q_i^\top k_j}{\sqrt D}+M_{ij},\qquad
A=\operatorname{softmax}_{\mathrm{row}}(S),\qquad O=AV.
$$

Use $M_{ij}=0$ for $j\le i$ and $-\infty$ otherwise. A position may read itself because the target lives one step ahead.

**Paper problem.** Let $T=3,D=1$, all queries equal 1, keys $(0,\ln 2,\ln 4)$ and values $(2,8,5)$. Write the three rows of $A$ and $O$. Now replace the last value by 500. Which outputs can change? What if you zero future scores instead of setting them to negative infinity?

<details>
<summary>Check the three rows</summary>

Weights are $(1,0,0)$, $(1,2,0)/3$ and $(1,2,4)/7$. The outputs are $2,6,38/7$. Only the last output can change. A zero score still has exponential weight 1. Masking probabilities after softmax without renormalizing also leaves a dependence on the future through the denominator.

</details>

## A · Implement a causal head

Implement `attention(q, k, v)` using PyTorch operations for matrix multiplication, masking and softmax. Save the fused implementation for verification. The leading dimensions are batch $B$ and independent heads $H$.

| Tensor | Shape | Check |
|---|---|---|
| `q, k, v` | `[B,H,T,D]` | Keep batch and heads independent. |
| Scores | `[B,H,T,T]` | Transpose only the last two axes of keys. |
| Future mask | `[T,T]` | Broadcast over $B,H$. Use the input device. |
| Weights | `[B,H,T,T]` | Every row sums to one. All entries above the diagonal are zero. |
| Context | `[B,H,T,D]` | Row zero equals the first value. |

Return `(context, weights)` and keep both differentiable. Run `python check.py 2`. The checker compares both outputs and gradients with a PyTorch primitive. If a test fails, try replacing queries with zeros. Every valid row should become a uniform prefix average.

**Why divide by a square root?** Suppose all coordinates of $q$ and $k$ are mutually independent, centered and have unit variance. Find the variance of each product and of the dot product. Compare the scaled variance with division by $D$. Which scaling makes the softmax inputs insensitive to head width under these assumptions? Inspect the softmax derivative when one probability is almost one.

## B · Split a representation into heads

Implement `multi_head(x, heads, qkv, out)`. The supplied `qkv` maps $d\to3d$ in the order all queries, all keys, all values. The supplied output map takes $d\to d$. Each head has width $D=d/H$.

1. Project $X$ of shape `[B,T,d]` once and split the last axis into three equal parts.
2. Factor each $d$ into $(H,D)$ and exchange time and head axes to obtain `[B,H,T,D]`.
3. Apply your function from A. Reverse the axis exchange, collapse the head dimensions and apply the output projection.
4. Verify with `python check.py 2`. Try $B=2,T=7,H=3,d=12$. Distinct axis lengths make certain ordering errors conspicuous.

**Debugging challenge.** Replace the axis exchange in step 2 with a reshape directly to `[B,H,T,D]`. The size is legal. Track the location of `x[0,1,0]` after an identity projection. Explain the error before restoring your implementation.

## C · Backward pass and memory

Use the upstream gradient $G=\partial L/\partial O$. Derive the vector-Jacobian product for $O=AV$ and then for a row of softmax. Try implementing it in a scratch file in float64 and checking against `torch.autograd.grad`. Avoid materializing the $T\times T$ Jacobian of every row.

<details>
<summary>Backward identities</summary>

$dV=A^\top G$ and $dA=GV^\top$. For a row, $dS_i=A_i\odot(dA_i-\langle A_i,dA_i\rangle)$. Consequently masked entries have zero gradient. The remaining products are $dQ=dS\,K/\sqrt D$ and $dK=dS^\top Q/\sqrt D$.

</details>

Count the scalars needed to store just one dense attention matrix at $B=2,H=8,T=4096$ in 16-bit precision. What happens at twice the length? Contrast the $O(BHT^2D)$ arithmetic for the two score/value products with $O(BTd^2)$ for dense projections. The triangular mask alone does not shrink an allocated square tensor.

**Exit ticket** — If we permute the source digits and give a single head at the separator no positional information, can that head distinguish the two orders? Assume its input vectors contain only token identity. Use the effect of a common permutation of the keys and values to justify your answer. This is why [Lab 3](03-decoder.md) includes position embeddings.

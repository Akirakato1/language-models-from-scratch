# Reading GLM-5.4 as an engineer

[Home](README.md) · [Roadmap](ROADMAP.md) · [Decoder lab](labs/03-decoder.md)

The [release card](https://huggingface.co/zai-org/GLM-5.4) identifies a Loop Transformer and reports approximately 754 billion parameters. The [machine-readable configuration](https://huggingface.co/zai-org/GLM-5.4/raw/main/config.json) gives the dimensions. [Z.ai's model description](https://docs.z.ai/guides/llm/glm-5.4) explains design choices. The [vLLM implementation notes](https://vllm.ai/blog/2026-12-23-glm54-day0) explain the execution schedule and cache. Use the [GLM-5 paper](https://arxiv.org/abs/2602.15763) for the predecessor's context. The paper concerns GLM-5 and cannot establish every detail of 5.4's training.

## Follow one prediction

Take a prompt ending in “The capital of Japan is”. A tokenizer converts the string to IDs. Each position gets a vector, and the model repeatedly updates a sequence of those vectors. At the last position a projection produces one score per vocabulary entry. A sampling rule chooses the continuation, which may take multiple tokens to spell. The example makes no assumption about how this tokenizer segments “Tokyo”.

```text
IDs → embeddings → 26 initial layers → 28 middle layers, pass 1
                                                 ↓
                                     same 28 layers, pass 2
                                                 ↓
next ID ← sampling ← vocabulary scores ← 24 final layers
```

During **prefill**, a causal forward pass processes all prompt positions in parallel within each layer. During **decoding**, the model can reuse stored keys and values from earlier positions while processing the next position. During **training**, many next-token labels are already known and provide losses in parallel. These are three uses of related computations.

There are two distinct repetitions here. The model runs the middle block twice **within** a prediction. Then autoregressive generation appends a token and starts the next prediction. Repeating a block produces a new hidden state, without inserting an extra token in the prompt.

## What the released dimensions imply

The following values come from [text_config and vision_config](https://huggingface.co/zai-org/GLM-5.4/blob/main/config.json). The right column gives exercises at laptop scale.

| Mechanism | GLM-5.4 | Small experiment |
|---|---|---|
| Representation | Hidden width 6,144 and 154,880 vocabulary entries | Trace a 32-wide sequence with four answer classes. Later use 256 bytes. |
| Depth | 26 initial, 28 repeated twice, 24 final | Trace `0,1,1,2` and compare with independent blocks. |
| Token mixing | 64 attention heads. Query/key width per head 256, with 192 non-rotary and 64 rotary coordinates. KV latent rank 512. | Start with four heads of width eight. Add low-rank KV compression later. |
| Position | Partial rotary dimensions in attention and multimodal position settings | Start with learned absolute embeddings. Check the relative-position identity for rotations later. |
| Token-wise computation | 3 dense blocks then 75 mixture-of-experts blocks. Each sparse block has 256 routed experts, top 8 per token plus one shared expert. | Implement four routed experts, choose two and add a shared path. |
| Context | Configured position limit 1,048,576. Sparse index budget 2,048. Second-pass local window 128. | Use length 64, select 8 positions and keep a 4-token window. |
| Other components | 24-layer vision encoder and one additional next-token prediction layer | First understand text generation. Treat vision and speculative decoding as separate extensions. |

### 1. How can the model go deeper without copying a block?

The stored decoder depth is $26+28+24=78$. The executed depth is $26+2(28)+24=106$. The 28 extra calls take arithmetic and create new activations. A count of calls alone cannot tell you latency or FLOPs. Experts and different attention patterns have different costs.

If you apply a learned update twice, a downstream layer may receive a state at a different scale. Z.ai describes separate token-dependent gates for the iterations. For an experiment, take a candidate $z=F_\theta(h)$ and implement

$$
h'=h+g_k(h)\odot(z-h),\qquad g_k(h)=\sigma(W_k R(h)).
$$

This is a simplified interpolation exercise. If $g_k$ is scalar per position it broadcasts across hidden channels. Set it to 0 and 1 as boundary tests. Compare activation norms and gradient norms across passes. Keeping a fixed number of passes with adaptive update sizes is different from learning when to stop. [Z.ai discusses this distinction](https://docs.z.ai/guides/llm/glm-5.4).

### 2. Which computation runs on a token?

A router assigns scores to expert networks. A token uses a small subset of routed experts plus the shared expert. The router selects **functions**, whereas sparse attention selects **positions**. Both may use top-k selection but they solve different problems.

Estimate just the routed feed-forward weight count in one block. With three bias-free SwiGLU projections per expert, width 6,144 and expert width 2,048, each expert has $3(6144)(2048)$ scalars. Multiplying by 256 gives about 9.66 billion stored scalars. Multiplying by eight gives about 302 million routed scalars selected per token for that block. Both figures exclude the shared path, router and attention. A batch can collectively touch many more experts. [Implementation details](https://vllm.ai/blog/2026-12-23-glm54-day0)

### 3. Which past states can a token read?

**Multi-head latent attention (MLA)** compresses information for keys and values into a lower-dimensional representation. This targets the bytes stored per position. **DeepSeek Sparse Attention (DSA)** uses a cheaper indexer to select positions for the more expensive attention computation. This targets how many positions the expensive operation visits. Study [DeepSeek-V2](https://arxiv.org/abs/2405.04434) for MLA and [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) for DSA.

For the repeated region, the second pass reuses selected positions and KV states from the first pass. It also has its own recent KV window. One position can occur in both sets with two different representations. See [Z.ai's cache explanation](https://docs.z.ai/guides/llm/glm-5.4) and [vLLM's attention implementation](https://vllm.ai/blog/2026-12-23-glm54-day0).

**Algorithm challenge.** Imagine two banks with outputs $o_A,o_B$ separately normalized by softmax and score log-normalizers $a,b$. The result of one softmax over their concatenation is

$$
o=\exp(a-c)o_A+\exp(b-c)o_B,\quad c=\operatorname{logaddexp}(a,b).
$$

Prove the identity by writing each output as a weighted sum. Check it with one bank containing one zero score and the other containing three zero scores. Why would taking a simple mean fail? Build this after Lab 2. The same algebra helps explain tiled attention.

### 4. Where does the memory go?

At two bytes per scalar, 754 billion weights alone would occupy about **1.51 TB** in decimal units. This hypothetical BF16 calculation is not the size of the published mixed-precision files. The [model card](https://huggingface.co/zai-org/GLM-5.4) lists multiple data types. A single 16 GB laptop GPU is suited to testing reduced models. Training also needs gradients, optimizer state, activations and temporary storage.

For a plain decoder with full multi-head KV caching, the approximate byte count is $2BLTH_{\rm kv}D_{\rm head}s$, assuming equal key and value widths and $s$ bytes per element. Substitute $B=1,L=3,T=64,H_{\rm kv}=4,D_{\rm head}=8,s=4$. Now consider four executed blocks with distinct attention states but just three sets of weights. Which $L$ would a naive cache need? Explain why directly using that formula for the released GLM cache would be misleading.

## Scope of the reconstruction

The initial labs implement a dense causal decoder trained from random initialization. They use shared middle weights, full attention, simple positions and no cross-pass cache. The roadmap adds mechanisms one at a time. Our experiments can test the logic and trade-offs. They cannot recover a particular model's data mixture, optimizer trajectory, post-training examples or benchmark capability from its architecture.

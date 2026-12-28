"""Your implementation. Work down the file, running python check.py 1 through 4.

The data, trainer and checks are supplied. Keep these public signatures.
You can add any helpers or scratch experiments you like.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# Lab 1 — NumPy, including the backward pass.
def examples(digits):
    """[B,4] digit rows -> [B,8] input IDs and [B,4] answer IDs. Separator ID 4."""
    raise NotImplementedError("Read labs/01-loss.md, part A")


def loss_and_grad(logits, targets):
    """[N,C] raw scores, [N] IDs -> mean NLL in nats and d(mean NLL)/d(logits)."""
    raise NotImplementedError("Read labs/01-loss.md, part B")


def table_loss(table, previous, targets):
    """[5,4] table, two flat ID arrays -> mean NLL and the table gradient."""
    raise NotImplementedError("Read labs/01-loss.md, part C")


# Lab 2 — PyTorch tensor operations. Preserve the autograd graph.
def attention(q, k, v):
    """[B,H,T,D] inputs -> context [B,H,T,D] and weights [B,H,T,T]."""
    raise NotImplementedError("Read labs/02-attention.md, part A")


def multi_head(x, heads, qkv, out):
    """[B,T,d] -> [B,T,d] using the supplied linear maps and your attention."""
    raise NotImplementedError("Read labs/02-attention.md, part B")


# Lab 3 — Build the complete model. See the parameter list in the lab.
def rms_norm(x, scale, eps=1e-5):
    """Normalize the last dimension and apply learned per-channel scale."""
    raise NotImplementedError("Read labs/03-decoder.md, part A")


class Block(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        raise NotImplementedError("Read labs/03-decoder.md, part B")

    def forward(self, x):
        raise NotImplementedError("Implement the two residual updates")


class Decoder(nn.Module):
    def __init__(self, mode, width=32, heads=4, hidden=64,
                 inputs=5, outputs=4, context=8):
        super().__init__()
        raise NotImplementedError("Read labs/03-decoder.md, part C")

    def forward(self, ids):
        """[B,T] IDs -> [B,T,outputs] logits at every input position."""
        raise NotImplementedError("Use self.order to apply self.blocks")


# Lab 4 — Reuse the decoder with a vocabulary of 256 bytes.
def windows(stream, starts, length):
    """Long tensors [N], [B] -> inputs and next-byte targets, both [B,length]."""
    raise NotImplementedError("Read labs/04-bytes.md, part A")


@torch.no_grad()
def generate(model, prompt, count, context, temperature, rng):
    """Return [B,prompt_length+count] IDs. Use greedy decoding at temperature zero."""
    raise NotImplementedError("Read labs/04-bytes.md, part B")

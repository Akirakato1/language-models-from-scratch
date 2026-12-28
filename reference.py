"""Optional worked solutions. The demo uses this file unless given --mine."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def examples(digits):
    sep = np.full((len(digits), 1), 4, dtype=digits.dtype)
    return np.concatenate((digits, sep, digits[:, :-1]), axis=1), digits.copy()


def loss_and_grad(logits, targets):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    sums = exp_scores.sum(axis=1, keepdims=True)
    rows = np.arange(len(targets))
    loss = (np.log(sums[:, 0]) - shifted[rows, targets]).mean()
    grad = exp_scores / sums
    grad[rows, targets] -= 1
    return loss, grad / len(targets)


def table_loss(table, previous, targets):
    loss, dlogits = loss_and_grad(table[previous], targets)
    grad = np.zeros_like(table)
    np.add.at(grad, previous, dlogits)
    return loss, grad


def attention(q, k, v):
    time, dim = q.shape[-2:]
    scores = (q @ k.transpose(-2, -1)) / dim**0.5
    future = torch.ones(time, time, dtype=torch.bool, device=q.device).triu(1)
    weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
    return weights @ v, weights


def multi_head(x, heads, qkv, out):
    batch, time, width = x.shape

    def split(tensor):
        return tensor.reshape(batch, time, heads, width // heads).transpose(1, 2)

    q, k, v = map(split, qkv(x).chunk(3, dim=-1))
    mixed, _ = attention(q, k, v)
    return out(mixed.transpose(1, 2).reshape(batch, time, width))


def rms_norm(x, scale, eps=1e-5):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * scale


class Block(nn.Module):
    def __init__(self, width, heads, hidden):
        super().__init__()
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.norm1 = nn.Parameter(torch.ones(width))
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.norm2 = nn.Parameter(torch.ones(width))
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        a = rms_norm(x, self.norm1)
        x = x + multi_head(a, self.heads, self.qkv, self.out)
        b = rms_norm(x, self.norm2)
        return x + self.down(F.silu(self.gate(b)) * self.up(b))


class Decoder(nn.Module):
    def __init__(self, mode, width=32, heads=4, hidden=64,
                 inputs=5, outputs=4, context=8):
        super().__init__()
        self.order = {
            "single": (0, 1, 2),
            "shared": (0, 1, 1, 2),
            "untied": (0, 1, 2, 3),
        }[mode]
        self.token = nn.Embedding(inputs, width)
        self.position = nn.Embedding(context, width)
        self.norm = nn.Parameter(torch.ones(width))
        self.readout = nn.Linear(width, outputs, bias=False)
        self.blocks = nn.ModuleList(
            Block(width, heads, hidden) for _ in range(len(set(self.order)))
        )
        if mode == "untied":
            # Same initial function as shared. Copies can diverge after step 1.
            self.blocks[3].load_state_dict(self.blocks[2].state_dict())
            self.blocks[2].load_state_dict(self.blocks[1].state_dict())

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token(ids) + self.position(positions)
        for i in self.order:
            x = self.blocks[i](x)
        return self.readout(rms_norm(x, self.norm))


def windows(stream, starts, length):
    idx = starts[:, None] + torch.arange(length, device=stream.device)
    return stream[idx], stream[idx + 1]


@torch.no_grad()
def generate(model, prompt, count, context, temperature, rng):
    if temperature < 0:
        raise ValueError("temperature must be nonnegative")
    ids = prompt
    for _ in range(count):
        logits = model(ids[:, -context:])[:, -1, :]
        if temperature == 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            probs = (logits / temperature).softmax(-1)
            nxt = torch.multinomial(probs, 1, generator=rng)
        ids = torch.cat((ids, nxt), dim=1)
    return ids

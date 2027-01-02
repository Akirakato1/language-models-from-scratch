"""Rebuild GRU and LSTM steps, then use the LSTM to encode a sequence.

Start with gru_step. Run python labs/check_recurrent.py gru from the project root.
The checker supplies the parameters and compares outputs and gradients with PyTorch.
Use tensor operations such as @, .T, chunk, sigmoid and tanh. Leave the built-in
recurrent cells to the checker. Keep the inputs connected to autograd.

B is batch size, D is input width and H is hidden width.
"""

import torch


def gru_step(x, h, w_ih, w_hh, b_ih, b_hh):
    """Return the next hidden state [B,H].

    x: [B,D]    h: [B,H]
    w_ih: [3H,D]    w_hh: [3H,H]    b_ih, b_hh: [3H] each
    Each block of H rows corresponds to reset, update, then candidate.
    """
    xr, xz, xn = (x @ w_ih.T + b_ih).chunk(3, dim=-1)
    hr, hz, hn = (h @ w_hh.T + b_hh).chunk(3, dim=-1)

    r = torch.sigmoid(xr + hr)
    z = torch.sigmoid(xz + hz)
    n = torch.tanh(xn + r * hn)
    return z * h + (1 - z) * n


def lstm_step(x, h, c, w_ih, w_hh, b_ih, b_hh):
    """Return (next_hidden, next_cell), each [B,H].

    x: [B,D]    h, c: [B,H] each
    w_ih: [4H,D]    w_hh: [4H,H]    b_ih, b_hh: [4H] each
    Gate order is input, forget, candidate, output.
    """
    packed = x @ w_ih.T + b_ih + h @ w_hh.T + b_hh
    i, f, g, o = packed.chunk(4, dim=-1)
    i = torch.sigmoid(i)
    f = torch.sigmoid(f)
    g = torch.tanh(g)
    o = torch.sigmoid(o)

    new_c = f * c + i * g
    new_h = o * torch.tanh(new_c)
    return new_h, new_c


def lstm_encode(x, h, c, w_ih, w_hh, b_ih, b_hh):
    """Encode [B,T,D] with T >= 1. Return [B,T,H] and the final [B,H] pair."""
    outputs = []
    for t in range(x.size(1)):
        x_t = x[:, t, :]
        h, c = lstm_step(x_t, h, c, w_ih, w_hh, b_ih, b_hh)
        outputs.append(h)  # The first output is h_1, after reading x[:, 0, :].
    return torch.stack(outputs, dim=1), (h, c)

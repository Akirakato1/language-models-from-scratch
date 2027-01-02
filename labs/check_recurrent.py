"""Compare the workbook's recurrent cells and LSTM encoder with PyTorch on CPU."""

import argparse
import math

import torch
from torch import nn

import recurrent_workbook as workbook


def check_equal_choices(step):
    """The candidate equals h for every choice of update gate."""
    h = torch.full((1, 3), 0.5, dtype=torch.float64, requires_grad=True)
    b_ih = h.new_zeros(9)
    b_ih[3:6] = h.new_tensor([-math.log(9), 0, math.log(9)])
    b_ih[6:] = math.atanh(0.5)
    b_ih.requires_grad_()
    result = step(h.new_zeros(1, 2), h, h.new_zeros(9, 2), h.new_zeros(9, 3),
                  b_ih, h.new_zeros(9))
    torch.testing.assert_close(result, h)
    dh, db = torch.autograd.grad(result.sum(), (h, b_ih))
    torch.testing.assert_close(db[3:6], h.new_zeros(3))
    torch.testing.assert_close(dh, h.new_tensor([[0.1, 0.5, 0.9]]))


def check_current_write(step):
    """An initially empty cell must expose its first write immediately."""
    x = torch.zeros(1, 2, dtype=torch.float64)
    h = x.new_zeros(1, 1)
    c = x.new_zeros(1, 1)
    # i = f = o = 0.5, g = 0.8, giving new_c = 0.4.
    bias = x.new_tensor([0, 0, math.atanh(0.8), 0], requires_grad=True)
    new_h, new_c = step(x, h, c, x.new_zeros(4, 2), x.new_zeros(4, 1), bias, x.new_zeros(4))
    torch.testing.assert_close(new_c, c.new_full(c.shape, 0.4))
    torch.testing.assert_close(new_h, 0.5 * new_c.tanh(),
                               msg="The hidden state should expose the current write.")
    (db,) = torch.autograd.grad(new_h.sum(), bias)
    expected = 0.5 * (1 - math.tanh(0.4) ** 2) * 0.5 * (1 - 0.8 ** 2)
    torch.testing.assert_close(db[2], db.new_tensor(expected))


def check_rollout(step, kind, batch, width, hidden, length):
    is_gru = kind == "gru"
    cell = (nn.GRUCell if is_gru else nn.LSTMCell)(width, hidden).double()
    inputs = torch.randn(length, batch, width, dtype=torch.float64, requires_grad=True)
    states = tuple(torch.randn(batch, hidden, dtype=torch.float64, requires_grad=True)
                   for _ in range(1 if is_gru else 2))
    params = (cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh)
    actual = expected = states
    for t, x in enumerate(inputs):
        result = step(x, *actual, *params)
        actual = (result,) if is_gru else result
        expected = (cell(x, expected[0]),) if is_gru else cell(x, expected)
        torch.testing.assert_close(actual, expected, msg=lambda msg: f"Step {t+1}: {msg}")

    # Use the same output gradients for the two independently computed graphs.
    probes = tuple(torch.randn_like(y) for y in expected)
    leaves = (inputs, *states, *params)
    got = torch.autograd.grad(actual, leaves, grad_outputs=probes)
    want = torch.autograd.grad(expected, leaves, grad_outputs=probes)
    names = ["inputs", "initial h"] + ([] if is_gru else ["initial c"])
    for name, a, b in zip(names + ["w_ih", "w_hh", "b_ih", "b_hh"], got, want):
        torch.testing.assert_close(a, b, msg=lambda msg: f"Gradient of {name}: {msg}")


def check_encoder(length):
    """Compare every output, both final states and the gradient through the stack."""
    layer = nn.LSTM(3, 4, batch_first=True).double()
    x = torch.randn(2, length, 3, dtype=torch.float64, requires_grad=True)
    h0, c0 = torch.randn(2, 2, 4, dtype=x.dtype)
    params = (layer.weight_ih_l0, layer.weight_hh_l0, layer.bias_ih_l0, layer.bias_hh_l0)
    outputs, (h, c) = workbook.lstm_encode(x, h0, c0, *params)
    expected, (hn, cn) = layer(x, (h0.unsqueeze(0), c0.unsqueeze(0)))
    torch.testing.assert_close(outputs, expected)
    torch.testing.assert_close((h, c), (hn[0], cn[0]))
    torch.testing.assert_close(outputs[:, -1, :], h)
    probe = torch.randn_like(outputs)
    got = torch.autograd.grad(outputs, x, grad_outputs=probe)
    want = torch.autograd.grad(expected, x, grad_outputs=probe)
    torch.testing.assert_close(got, want)


def check(step, kind):
    torch.manual_seed(31)
    if kind == "gru":
        check_equal_choices(step)
        print("PASS  Equal choices: gate contribution and state gradient")
    else:
        check_current_write(step)
        print("PASS  Current write: hidden state and candidate gradient")
    # Equal input and hidden widths let a swapped input pass a shape check.
    for shape in [(2, 3, 4, 1), (1, 4, 2, 3), (3, 2, 5, 4), (2, 4, 4, 2)]:
        check_rollout(step, kind, *shape)
        print(f"PASS  {kind} states and gradients, (B, D, H, T) = {shape}")
    if kind == "lstm":
        for length in (1, 5):
            check_encoder(length)
            print(f"PASS  LSTM output sequence, final states and input gradient, T = {length}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", choices=("gru", "lstm"))
    kind = parser.parse_args().cell
    try:
        check(workbook.gru_step if kind == "gru" else workbook.lstm_step, kind)
    except NotImplementedError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()

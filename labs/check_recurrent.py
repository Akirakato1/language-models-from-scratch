"""Compare one learner-written recurrent cell with PyTorch, on CPU."""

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


def check(step, kind):
    torch.manual_seed(31)
    if kind == "gru":
        check_equal_choices(step)
        print("PASS  Equal choices: gate contribution and state gradient")
    # Equal input and hidden widths let a swapped input pass a shape check.
    for shape in [(2, 3, 4, 1), (1, 4, 2, 3), (3, 2, 5, 4), (2, 4, 4, 2)]:
        check_rollout(step, kind, *shape)
        print(f"PASS  {kind} states and gradients, (B, D, H, T) = {shape}")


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

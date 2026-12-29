"""Run with python labs/lstm_gradients.py. CPU only, no data or training needed."""

import torch
from torch import nn


@torch.no_grad()
def manual(x, h, c, weight, bias, target):
    """One sequence, time first. Loss is half the sum of squared errors on h."""
    history = []
    states = []
    for xt in x:
        z = torch.cat([h, xt])
        ai, af, ag, ao = (weight @ z + bias).chunk(4)
        i, f, g, o = ai.sigmoid(), af.sigmoid(), ag.tanh(), ao.sigmoid()
        history.append((z, c, i, f, g, o))
        c = f * c + i * g
        h = o * c.tanh()
        states.append((h, c))

    # The two incoming gradients from the future start at zero.
    dh = torch.zeros_like(h)
    dc = torch.zeros_like(c)
    dw = torch.zeros_like(weight)
    db = torch.zeros_like(bias)
    dx = torch.zeros_like(x)
    for t in reversed(range(len(x))):
        z, old_c, i, f, g, o = history[t]
        h, c = states[t]
        dh = dh + (h - target[t])  # d(half-squared error) / dh at this time
        dc = dc + dh * o * (1 - c.tanh().square())

        dai = dc * g * i * (1 - i)
        daf = dc * old_c * f * (1 - f)
        dag = dc * i * (1 - g.square())
        dao = dh * c.tanh() * o * (1 - o)
        da = torch.cat([dai, daf, dag, dao])

        dw += torch.outer(da, z)  # one shared matrix across time
        db += da
        dz = weight.T @ da
        dh = dz[:h.numel()]
        dx[t] = dz[h.numel():]
        dc = dc * f
    hs, cs = zip(*states)
    return (torch.stack(hs), torch.stack(cs)), (dx, dh, dc, dw, db)


def check_against_pytorch():
    torch.manual_seed(23)
    T, D, H = 4, 2, 3
    cell = nn.LSTMCell(D, H).double()
    x = torch.randn(T, D, dtype=torch.float64, requires_grad=True)
    h0 = torch.randn(H, dtype=torch.float64, requires_grad=True)
    c0 = torch.randn(H, dtype=torch.float64, requires_grad=True)
    target = torch.randn(T, H, dtype=torch.float64)

    # PyTorch stores two biases. Their sum is the single bias of our model.
    W = torch.cat([cell.weight_hh, cell.weight_ih], dim=1).detach()
    b = (cell.bias_ih + cell.bias_hh).detach()
    states, grads = manual(x, h0, c0, W, b, target)

    h, c = h0, c0
    hs, cs = [], []
    for xt in x:
        h, c = cell(xt, (h, c))
        hs.append(h)
        cs.append(c)
    expected_states = torch.stack(hs), torch.stack(cs)
    loss = 0.5 * (expected_states[0] - target).square().sum()
    loss.backward()
    dW = torch.cat([cell.weight_hh.grad, cell.weight_ih.grad], dim=1)
    expected_grads = x.grad, h0.grad, c0.grad, dW, cell.bias_ih.grad
    # Each bias receives the same gradient. Adding them would double-count.
    for a, b_ref in [(states, expected_states), (grads, expected_grads),
                     (grads[-1], cell.bias_hh.grad)]:
        torch.testing.assert_close(a, b_ref, atol=1e-12, rtol=1e-12)

    differences = [(a - ref).abs().max().item() for a, ref in zip(grads, expected_grads)]
    print("Forward states and manual BPTT agree with torch.nn.LSTMCell.")
    print(f"Max absolute gradient difference: {max(differences):.3g}")

    # A second check uses one weight in the forget gate and two loss evaluations.
    idx = (H, H)  # first forget row, first input column of [h_previous, x]
    step = torch.zeros_like(W)
    step[idx] = 1e-5

    def objective(w):
        (hidden, _), _grads = manual(x, h0, c0, w, b, target)
        return 0.5 * (hidden - target).square().sum()

    numerical = (objective(W + step) - objective(W - step)) / (2 * step[idx])
    torch.testing.assert_close(numerical, grads[3][idx], atol=1e-8, rtol=1e-8)
    print(f"Forget weight: manual {grads[3][idx]:.8f}, finite difference {numerical:.8f}")


def check_feedback():
    # All three sigmoid gates equal 1/2. Only the candidate uses feedback.
    for r in (-2., 0., 2.):
        c0 = torch.tensor(0., dtype=torch.float64, requires_grad=True)
        c, h = c0, torch.zeros_like(c0)
        for _ in range(2):
            c = 0.5 * c + 0.5 * torch.tanh(r * h)
            h = 0.5 * torch.tanh(c)
        total, = torch.autograd.grad(c, c0)
        torch.testing.assert_close(total, c0.new_tensor(0.25 + r / 8))
        print(f"r = {r:+.0f}   direct = 0.25   total = {total.item():.2f}")


if __name__ == "__main__":
    check_against_pytorch()
    check_feedback()

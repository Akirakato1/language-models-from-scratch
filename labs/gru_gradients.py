"""Check the four paths from h_previous to h_next in a scalar PyTorch GRU."""

from math import atanh, isclose

import torch


def main():
    # PyTorch packs reset, update and candidate rows in that order.
    # Override all parameters so there is no dependence on the random start.
    cell = torch.nn.GRUCell(1, 1, dtype=torch.float64)
    wr, wz, wn, bn = 2.0, 1.0, 0.5, 0.2
    with torch.no_grad():
        cell.weight_ih.zero_()
        cell.weight_hh[:, 0] = cell.weight_hh.new_tensor([wr, wz, wn])
        cell.bias_hh[:] = cell.bias_hh.new_tensor([0, 0, bn])
        cell.bias_ih[:] = cell.bias_ih.new_tensor([-1.6, -0.8, atanh(0.5) - 0.3])

    x = torch.zeros(1, 1, dtype=torch.float64)
    h = torch.tensor([[0.8]], dtype=torch.float64, requires_grad=True)
    result = cell(x, h)
    (autograd,) = torch.autograd.grad(result.sum(), h)

    # The chosen biases give r = z = n = 0.5 at h = 0.8.
    old = h.item()
    r = z = n = 0.5
    u = wn * old + bn
    dr = r * (1 - r) * wr
    dz = z * (1 - z) * wz
    paths = {
        "direct": z,
        "through z": (old - n) * dz,
        "through u": (1 - z) * (1 - n**2) * r * wn,
        "through r": (1 - z) * (1 - n**2) * u * dr,
    }
    manual = sum(paths.values())
    with torch.no_grad():
        eps = 1e-6
        numerical = ((cell(x, h + eps) - cell(x, h - eps)) / (2 * eps)).item()
    for name, value in paths.items():
        print(f"{name:12} {value:.8f}")
    print(f"manual {manual:.8f}, autograd {autograd.item():.8f}, finite difference {numerical:.8f}")
    assert isclose(result.item(), z * old + (1 - z) * n, abs_tol=1e-14)
    assert isclose(manual, autograd.item(), rel_tol=1e-12)
    assert isclose(manual, numerical, rel_tol=1e-8)


if __name__ == "__main__":
    main()

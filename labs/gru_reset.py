"""Trace one scalar GRU and a version that also resets the retained state."""

from math import atanh, isclose, tanh


def step(h, xn, r, z, *, extra_reset=False):
    # Choose the identity for the recurrent projection (weight 1, bias 0).
    hn = h
    n = tanh(xn + r * hn)
    retained = z * (r * h if extra_reset else h)
    return retained + (1 - z) * n


def main():
    standard = modified = 0.8
    # Supply gate values directly. Zero is an idealized reset value.
    inputs = [
        # xn, reset, update
        (0.0, 0.0, 0.9),
        (atanh(0.6), 0.0, 0.5),
        (0.0, 0.5, 0.5),
    ]
    print("step  standard  modified")
    for t, (xn, r, z) in enumerate(inputs):
        standard = step(standard, xn, r, z)
        modified = step(modified, xn, r, z, extra_reset=True)
        print(f"{t:4d}  {standard:.6f}  {modified:.6f}")
        if t == 0:
            assert isclose(standard, 0.72) and modified == 0.0
        elif t == 1:
            assert isclose(standard, 0.66) and isclose(modified, 0.30)
        else:
            assert isclose(modified, 0.075 + 0.5 * tanh(0.15))


if __name__ == "__main__":
    main()

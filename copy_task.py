"""All 4**4 strings, partitioned before making any language-model examples."""

from itertools import product

import numpy as np


def split():
    digits = np.array(list(product(range(4), repeat=4)), dtype=np.int64)
    held_out = digits.sum(axis=1) % 4 == 0
    return digits[~held_out], digits[held_out]


def display(row):
    return "".join("|" if d == 4 else str(int(d)) for d in row)

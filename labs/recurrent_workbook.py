"""Rebuild one GRU step, then one LSTM step, using PyTorch tensor operations.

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
    # 1. Compute the input and hidden projections separately, including biases.
    # 2. Split each projection into three blocks along the last dimension.
    # 3. Compute r and z, form the candidate, then mix it with the old state.
    raise NotImplementedError("Implement gru_step in labs/recurrent_workbook.py")


def lstm_step(x, h, c, w_ih, w_hh, b_ih, b_hh):
    """Return (next_hidden, next_cell), each [B,H].

    x: [B,D]    h, c: [B,H] each
    w_ih: [4H,D]    w_hh: [4H,H]    b_ih, b_hh: [4H] each
    Gate order is input, forget, candidate, output.
    """
    # Run python labs/check_recurrent.py lstm once the GRU passes.
    raise NotImplementedError("Implement lstm_step in labs/recurrent_workbook.py")

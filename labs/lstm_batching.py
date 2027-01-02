"""Time a small LSTM encoder and check whether other batch rows change its output."""

from statistics import median
from time import perf_counter

import torch

from recurrent_workbook import lstm_step


def encode(x, cell):
    batch, length, _ = x.shape
    h = x.new_zeros(batch, cell.hidden_size)
    c = torch.zeros_like(h)
    params = cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh
    for t in range(length):
        h, c = lstm_step(x[:, t, :], h, c, *params)
    return h, c


@torch.inference_mode()
def main():
    torch.manual_seed(31)
    torch.set_num_threads(1)
    cell = torch.nn.LSTMCell(300, 512).eval()
    x = torch.randn(32, 100, 300)
    # Regrouping the embeddings changes where sequence boundaries fall.
    # Only compare state values for the same sequence with the same boundaries.
    cases = [x[:1], x[:8], x, x.reshape(8, 400, 300)]
    print(f"PyTorch {torch.__version__}, {x.device}, {x.dtype}, one thread")
    single, _, batch, _ = [encode(data, cell) for data in cases]
    for name, alone, together in zip(("h", "c"), single, batch):
        torch.testing.assert_close(alone, together[:1], rtol=1e-5, atol=1e-6)
        print(f"Maximum {name} difference on sequence 0: {(alone - together[:1]).abs().max():.3g}")

    samples = [[] for _ in cases]
    for trial in range(8):
        for offset in range(len(cases)):
            i = (trial + offset) % len(cases)
            start = perf_counter()
            encode(cases[i], cell)
            samples[i].append(perf_counter() - start)
    print("B   T   positions   median ms   positions/s")
    for data, seconds in zip(cases, samples):
        b, t, _ = data.shape
        elapsed = median(seconds)
        print(f"{b:2} {t:3} {b*t:11} {1000*elapsed:11.2f} {b*t/elapsed:13.0f}")


if __name__ == "__main__":
    main()

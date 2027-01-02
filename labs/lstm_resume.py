"""Check what an LSTM needs to resume after token 60."""

import torch

from recurrent_workbook import lstm_encode


@torch.inference_mode()
def main():
    torch.manual_seed(31)
    torch.set_num_threads(1)
    cell = torch.nn.LSTMCell(300, 512)
    params = cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh
    x = torch.randn(32, 100, 300)
    h0 = x.new_zeros(32, 512)
    c0 = torch.zeros_like(h0)

    full, final = lstm_encode(x, h0, c0, *params)
    first, (h60, c60) = lstm_encode(x[:, :60], h0, c0, *params)
    rest, resumed = lstm_encode(x[:, 60:], h60, c60, *params)
    torch.testing.assert_close(torch.cat([first, rest], dim=1), full, rtol=0, atol=0)
    torch.testing.assert_close(resumed, final, rtol=0, atol=0)

    print("PASS  Both states preserved every output and the final state pair exactly.")

    reset, _ = lstm_encode(x[:, 60:], h60, torch.zeros_like(c60), *params)
    errors = (reset - rest).abs().amax(dim=(0, 2))
    for t in (61, 100):
        print(f"Token {t}, maximum hidden-state error after resetting c: {errors[t - 61].item():.6g}")


if __name__ == "__main__":
    main()

"""Focused feedback for one lab at a time. No pytest or network needed."""

import argparse
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from copy_task import split


def check_shift(m):
    train, held = split()
    assert (len(train), len(held)) == (192, 64)
    for digits in (train, held, held[:1]):
        x, y = m.examples(digits.copy())
        assert x.dtype == y.dtype == np.int64, "Keep the input integer dtype"
        np.testing.assert_array_equal(x[:, :4], digits)
        np.testing.assert_array_equal(x[:, 4], 4)
        np.testing.assert_array_equal(x[:, 5:], digits[:, :-1])
        np.testing.assert_array_equal(y, digits)


def check_nll(m):
    z = np.array([[1000., 999., -2.], [-500., 500., 130.], [3., 1., 0.]])
    target = np.array([1, 0, 2], dtype=np.int64)
    for scores in (z, z + np.array([[27.], [10.], [-1200.]]), np.zeros_like(z)):
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            loss, grad = m.loss_and_grad(scores.copy(), target)
        tensor = torch.tensor(scores, requires_grad=True)
        expected = F.cross_entropy(tensor, torch.tensor(target))
        expected.backward()
        np.testing.assert_allclose(loss, expected.item(), atol=1e-10)
        np.testing.assert_allclose(grad, tensor.grad.numpy(), atol=1e-10)
        np.testing.assert_allclose(grad.sum(axis=-1), 0., atol=1e-12)


def check_table(m):
    prev = np.array([4, 1, 1, 1, 3, 4])
    target = np.array([1, 2, 1, 2, 0, 2], dtype=np.int64)
    table = np.random.default_rng(0).normal(size=(5, 4))
    loss, grad = m.table_loss(table.copy(), prev, target)
    expected = F.cross_entropy(torch.tensor(table[prev]), torch.tensor(target))
    np.testing.assert_allclose(loss, expected.item())
    numeric = np.zeros_like(table)
    for idx in np.ndindex(table.shape):
        delta = np.zeros_like(table)
        delta[idx] = 1e-5
        plus = m.table_loss(table + delta, prev, target)[0]
        minus = m.table_loss(table - delta, prev, target)[0]
        numeric[idx] = (plus - minus) / 2e-5
    np.testing.assert_allclose(grad, numeric, atol=1e-8)
    for digits in split():
        x, y = m.examples(digits)
        loss, grad = m.table_loss(np.zeros((5, 4)), x[:, 4:].ravel(), y.ravel())
        np.testing.assert_allclose([loss, np.abs(grad).max()], [math.log(4), 0.], atol=1e-12)


def check_mask(m):
    for time in (1, 5):
        zeros = torch.zeros(2, 3, time, 4)
        v = torch.arange(time, dtype=torch.float32)[None, None, :, None].expand_as(zeros)
        ctx, weights = m.attention(zeros, zeros, v)
        expected = torch.ones(time, time).tril() / torch.arange(1, time + 1)[:, None]
        torch.testing.assert_close(weights, expected.expand(2, 3, time, time))
        torch.testing.assert_close(ctx, v / 2)


def check_attention(m):
    args = [torch.randn(2, 3, 5, 4, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    ctx, weights = m.attention(*args)
    oracle = F.scaled_dot_product_attention(*args, is_causal=True)
    torch.testing.assert_close(ctx, oracle)
    assert weights.triu(1).count_nonzero() == 0, "Future keys are visible"
    probe = torch.randn_like(ctx)
    got = torch.autograd.grad(ctx, args, probe)
    want = torch.autograd.grad(oracle, args, probe)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b)


def check_heads(m):
    x = torch.randn(2, 7, 12)
    qkv, out = nn.Linear(12, 36, bias=False), nn.Linear(12, 12, bias=False)
    got = m.multi_head(x, 3, qkv, out)
    q, k, v = [z.split(4, dim=-1) for z in qkv(x).chunk(3, dim=-1)]
    pieces = [F.scaled_dot_product_attention(*h, is_causal=True) for h in zip(q, k, v)]
    torch.testing.assert_close(got, out(torch.cat(pieces, dim=-1)))


def check_norm(m):
    x, scale = torch.randn(2, 3, 8), torch.randn(8)
    x[0, 0] = 0
    x[1] += 7
    expected = F.rms_norm(x, (8,), scale, eps=1e-5)
    torch.testing.assert_close(m.rms_norm(x, scale), expected)


def check_block(m):
    block = m.Block(12, 3, 20)
    x = torch.randn(2, 6, 12)
    assert sum(p.numel() for p in block.parameters()) == 4*12**2 + 3*12*20 + 2*12
    a = F.rms_norm(x, (12,), block.norm1, eps=1e-5)
    y = x + m.multi_head(a, 3, block.qkv, block.out)
    b = F.rms_norm(y, (12,), block.norm2, eps=1e-5)
    expected = y + block.down(F.silu(block.gate(b)) * block.up(b))
    torch.testing.assert_close(block(x), expected)


def check_decoder(m):
    for mode, order in (("single", [0, 1, 2]), ("shared", [0, 1, 1, 2]),
                        ("untied", [0, 1, 2, 3])):
        model = m.Decoder(mode)
        params = sum(p.numel() for p in model.parameters())
        assert params == 576 + len(set(order))*10304, f"{mode} has {params} parameters"
        seen = []
        for i, block in enumerate(model.blocks):
            block.register_forward_hook(lambda module, args, output, i=i: seen.append(i))
        ids = torch.randint(0, 5, (3, 8))
        logits = model(ids)
        assert seen == order, f"{mode} ran {seen}, expected {order}"
        assert logits.shape == (3, 8, 4)
        for t in (1, 3, 7):
            torch.testing.assert_close(logits[:, :t], model(ids[:, :t]), atol=2e-6, rtol=1e-5)
    other = m.Decoder("single", width=12, heads=3, hidden=24, inputs=17, outputs=17, context=11)
    assert other(torch.full((1, 11), 16)).shape == (1, 11, 17)


def check_tying(m):
    torch.manual_seed(37)
    tied = m.Decoder("shared").double()
    torch.manual_seed(37)
    free = m.Decoder("untied").double()
    ids = torch.randint(0, 5, (2, 8))
    a, b = tied(ids), free(ids)
    torch.testing.assert_close(a, b)
    probe = torch.randn_like(a)
    a.backward(probe)
    b.backward(probe)
    for p, q, r in zip(tied.blocks[1].parameters(), free.blocks[1].parameters(),
                       free.blocks[2].parameters()):
        assert q.data_ptr() != r.data_ptr(), "Untied weights must have independent storage"
        assert all(t.grad is not None for t in (p, q, r)), "A gradient path was cut"
        torch.testing.assert_close(p.grad, q.grad + r.grad)


def check_windows(m):
    stream = torch.tensor([12, 14, 255, 16, 0, 18, 19])
    x, y = m.windows(stream, torch.tensor([3, 0, 3]), 3)
    torch.testing.assert_close(x, torch.tensor([[16, 0, 18], [12, 14, 255], [16, 0, 18]]))
    torch.testing.assert_close(y, torch.tensor([[0, 18, 19], [14, 255, 16], [0, 18, 19]]))


def check_generation(m):
    def oracle(ids):
        assert ids.size(1) <= 3, "Only pass the most recent context to the model"
        return F.one_hot((ids + 1) % 4, 4).float()

    prompt = torch.tensor([[1, 2], [2, 3]])
    greedy = m.generate(oracle, prompt, 5, 3, 0., torch.Generator())
    torch.testing.assert_close(greedy, torch.tensor([[1, 2, 3, 0, 1, 2, 3], [2, 3, 0, 1, 2, 3, 0]]))
    for temp in (0.4, 2.0):
        rng = torch.Generator().manual_seed(5)
        sampled = m.generate(oracle, prompt, 10, 3, temp, rng)
        rng.manual_seed(5)
        expected = prompt
        for _ in range(10):
            probs = (oracle(expected[:, -1:])[:, -1] / temp).softmax(-1)
            nxt = torch.multinomial(probs, 1, generator=rng)
            expected = torch.cat((expected, nxt), dim=1)
        torch.testing.assert_close(sampled, expected)


LABS = {
    1: (check_shift, check_nll, check_table),
    2: (check_mask, check_attention, check_heads),
    3: (check_norm, check_block, check_decoder, check_tying),
    4: (check_windows, check_generation),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=int, choices=LABS, nargs="?")
    parser.add_argument("--reference", action="store_true", help="check the supplied solutions")
    args = parser.parse_args()
    if args.reference:
        import reference as impl
    else:
        import workbook as impl
    torch.set_num_threads(1)
    print(f"Checking {impl.__name__}.py", flush=True)
    for number, tests in LABS.items():
        if args.lab is not None and number != args.lab:
            continue
        for test in tests:
            torch.manual_seed(123)
            try:
                test(impl)
            except NotImplementedError as err:
                raise SystemExit(f"Next up in lab {number} ({test.__name__}): {err}")
            print(f"  PASS  {test.__name__}")


if __name__ == "__main__":
    main()

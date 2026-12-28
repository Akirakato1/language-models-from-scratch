"""A controlled copy experiment. Run python experiment.py --help for options."""

import argparse
import math

import numpy as np
import torch
from torch.nn import functional as F

from copy_task import display, split


def bigram(impl, train, test, seed, steps):
    """Fit by full-batch gradient descent, starting away from the optimum."""
    table = np.random.default_rng(seed).normal(size=(5, 4))
    x, y = impl.examples(train)
    prev = x[:, 4:].reshape(-1)
    for _ in range(steps):
        loss, grad = impl.table_loss(table, prev, y.reshape(-1))
        table -= 1.5 * grad
    x, y = impl.examples(test)
    prev = x[:, 4:].reshape(-1)
    loss, _ = impl.table_loss(table, prev, y.reshape(-1))
    return loss / math.log(2), (table[prev].argmax(-1) == y.reshape(-1)).mean()


def answer_loss(model, x, y):
    # Input position 4 is the separator. It must predict answer digit zero.
    logits = model(x)[:, 4:, :]
    return F.cross_entropy(logits.reshape(-1, 4), y.reshape(-1))


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    clean = answer_loss(model, x, y).item() / math.log(2)
    # Change the source but retain the original labels and teacher-forced history.
    wrong = x.clone()
    wrong[:, :4] = (wrong[:, :4] + 1) % 4
    conflict = answer_loss(model, wrong, y).item() / math.log(2)
    # Now generate without any forced answer tokens.
    ids = x[:, :5]
    for _ in range(4):
        nxt = model(ids)[:, -1, :].argmax(dim=-1, keepdim=True)
        ids = torch.cat((ids, nxt), dim=1)
    exact = (ids[:, 5:] == y).all(dim=1).float().mean().item()
    return clean, conflict, exact, display(ids[6])


def train_decoder(impl, mode, train, test, seed, steps):
    torch.manual_seed(seed)
    model = impl.Decoder(mode)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    # Extra layers consume initialization randomness. Use a separate data RNG.
    rng = torch.Generator().manual_seed(seed + 1)
    x, y = map(torch.as_tensor, impl.examples(train))
    for _ in range(steps):
        batch = torch.randint(len(x), (32,), generator=rng)
        loss = answer_loss(model, x[batch], y[batch])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    x, y = map(torch.as_tensor, impl.examples(test))
    bits, conflict, exact, sample = evaluate(model, x, y)
    params = sum(p.numel() for p in model.parameters())
    print(f"{mode:<9} {params:>7,} {len(model.order):>6} {bits:>10.4f} "
          f"{conflict:>10.3f} {exact:>9.1%}   {sample}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = ("bigram", "single", "shared", "untied")
    parser.add_argument("mode", nargs="?", default="all", choices=("all", *modes))
    parser.add_argument("--mine", action="store_true", help="use workbook.py")
    parser.add_argument("--steps", type=int, default=120, help="optimizer steps, including 0")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    if args.mine:
        import workbook as impl
    else:
        import reference as impl
    torch.set_num_threads(1)
    train, test = split()
    print(f"{impl.__name__}.py | CPU | seed {args.seed} | {args.steps} updates | "
          f"{len(train)} train, {len(test)} held out")
    if args.mode in ("all", "bigram"):
        bits, acc = bigram(impl, train, test, args.seed, args.steps)
        print(f"Bigram: {bits:.4f} bits/digit, {acc:.1%} teacher-forced accuracy")
    if args.mode != "bigram":
        print("             params  calls  bits/digit   conflict     exact   generated")
        for mode in modes[1:]:
            if args.mode in ("all", mode):
                train_decoder(impl, mode, train, test, args.seed, args.steps)
        print("Conflict uses changed source digits and original targets (bits/digit).")
        print("Exact counts complete greedy answers. Calls count decoder blocks.")


if __name__ == "__main__":
    main()

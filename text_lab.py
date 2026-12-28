"""Train on a fixed list of the course notes. No checkpoint or downloads."""

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F


CONTEXT = 64


def corpus(*names):
    base = Path(__file__).resolve().parent
    docs = [(base / name).read_text(encoding="utf-8") for name in names]
    return torch.tensor(list("\n\n".join(docs).encode("utf-8")), dtype=torch.long)


def bigram_bits(train, x, y):
    pair_ids = 256 * train[:-1] + train[1:]
    counts = torch.bincount(pair_ids, minlength=256**2).reshape(256, 256)
    smoothed = counts.double() + 0.01
    probs = smoothed / smoothed.sum(dim=1, keepdim=True)
    return -probs[x, y].log2().mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mine", action="store_true", help="use workbook.py")
    parser.add_argument("--mode", choices=["single", "shared", "untied"], default="shared")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.steps < 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("use nonnegative steps and a finite, nonnegative temperature")
    if args.mine:
        import workbook as impl
    else:
        import reference as impl
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 1)
    train = corpus("README.md", "ROADMAP.md", "architecture.md",
                   "labs/01-loss.md", "labs/02-attention.md")
    validation = corpus("labs/03-decoder.md")
    # Nonoverlapping target blocks give each scored byte exactly one vote.
    starts = torch.arange(0, len(validation) - CONTEXT, CONTEXT)
    vx, vy = impl.windows(validation, starts, CONTEXT)
    print(f"{impl.__name__}.py | {args.mode} | {len(train)} train bytes | "
          f"{vy.numel()} scored validation bytes | seed {args.seed}")
    print(f"Uniform: 8 bits/byte. Smoothed bigram: {bigram_bits(train, vx, vy):.3f}")
    model = impl.Decoder(args.mode, inputs=256, outputs=256, context=CONTEXT)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(args.steps + 1):
        if step in (0, args.steps) or step % 100 == 0:
            model.eval()
            with torch.no_grad():
                nats = F.cross_entropy(model(vx).flatten(0, 1), vy.flatten())
            print(f"{step:>5} updates | {nats.item() / math.log(2):.3f} validation bits/byte")
        if step == args.steps:
            break
        model.train()
        starts = torch.randint(len(train) - CONTEXT, (8,), generator=rng)
        x, y = impl.windows(train, starts, CONTEXT)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    prompt = torch.tensor([list(b"The model ")])
    sample_rng = torch.Generator().manual_seed(args.seed + 2)
    ids = impl.generate(model, prompt, 144, CONTEXT, args.temperature, sample_rng)
    print("Sample:", ascii(bytes(ids[0].tolist()).decode("utf-8", errors="replace")))


if __name__ == "__main__":
    main()

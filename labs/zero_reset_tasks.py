"""Matched trainable budgets on first-symbol recall and five-symbol copying."""

import argparse
import itertools
import math
import statistics

import torch
from torch import nn
from torch.nn import functional as F

VOCAB, LENGTH = 5, 5
SEEDS = (1, 2, 3, 4, 5)
RATES = (0.003, 0.01)
STEPS, BATCH = 400, 64


class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.width = h = 26 if kind == "tanh" else 24
        self.initial = 0.0
        # For one-hot inputs each column already supplies a token-specific offset.
        self.input = nn.Linear(VOCAB, h, bias=False)
        self.recurrent = nn.Linear(h, h, bias=False)
        self.candidate = nn.Linear(VOCAB, h, bias=False) if kind != "tanh" else None
        self.readout = nn.Linear(h, VOCAB)
        for layer in self.children():
            nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(self.readout.bias)
        if kind == "encoded":
            self.encode_initial_state_space()
        assert sum(p.numel() for p in self.parameters() if p.requires_grad) == 941

    @torch.no_grad()
    def encode_initial_state_space(self):
        """Start as a width-24 tanh recurrence using q = (1 + h) / 4.

        All projections, including the candidate, stay trainable afterwards.
        Each input is one-hot, so we can add an offset to every column.
        """
        self.initial = 0.25
        self.candidate.weight.fill_(math.atanh(0.5))
        self.input.weight.sub_(self.recurrent.weight.sum(1, keepdim=True)).mul_(-2)
        self.recurrent.weight.mul_(-8)
        self.readout.bias.sub_(self.readout.weight.sum(1))
        self.readout.weight.mul_(4)

    def step(self, x, h):
        score = self.input(x) + self.recurrent(h)
        if self.candidate is None:
            return score.tanh()
        # The modified GRU with reset clamped at zero. No dead reset parameters.
        return (-score).sigmoid() * self.candidate(x).tanh()

    def forward(self, words, task, *, greedy):
        x = F.one_hot(words, VOCAB).float().unbind(1)
        h = x[0].new_full((len(words), self.width), self.initial)
        for token in x:
            h = self.step(token, h)
        outputs = [self.readout(h)]
        if task == "copy":
            for target in x[:-1]:
                if greedy:
                    token = F.one_hot(outputs[-1].argmax(-1), VOCAB).float()
                else:
                    token = target
                h = self.step(token, h)
                outputs.append(self.readout(h))
        return torch.stack(outputs, dim=1)


def run(kind, task, lr, seed, train, test):
    torch.manual_seed(seed)
    model = Model(kind)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    # Keep batches identical across architectures, tasks and rates for each seed.
    batches = torch.randint(len(train), (STEPS, BATCH),
                            generator=torch.Generator().manual_seed(100 + seed))
    for idx in batches:
        words = train[idx]
        logits = model(words, task, greedy=False)
        targets = words[:, :logits.size(1)]
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    with torch.no_grad():
        guesses = model(test, task, greedy=True).argmax(-1)
        correct = guesses.eq(test[:, :guesses.size(1)]).all(dim=1)
        return 100 * correct.sum().item() / len(test)


def split_words(split_seed=17):
    words = torch.tensor(list(itertools.product(range(VOCAB), repeat=LENGTH)))
    order = torch.randperm(len(words), generator=torch.Generator().manual_seed(split_seed))
    return words[order[:2500]], words[order[2500:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicate", action="store_true",
                        help="Repeat the 0.01 comparison with a new split and five fresh seeds.")
    replicate = parser.parse_args().replicate
    split_seed, seeds, rates = (29, range(6, 11), (0.01,)) if replicate else (17, SEEDS, RATES)
    torch.set_num_threads(1)
    train, test = split_words(split_seed)
    print(f"PyTorch {torch.__version__} | held-out exact match (%) | split {split_seed} | seeds {tuple(seeds)}")
    for task, lr, kind in itertools.product(("first", "copy"), rates, ("tanh", "modified", "encoded")):
        scores = [run(kind, task, lr, seed, train, test) for seed in seeds]
        print(f"{task} {lr} {kind}: {statistics.mean(scores):.2f} "
              f"+/- {statistics.stdev(scores):.2f}  {scores}", flush=True)


if __name__ == "__main__":
    main()

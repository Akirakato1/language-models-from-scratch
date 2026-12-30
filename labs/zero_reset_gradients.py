"""Compare a change of state coordinates with ordinary random initialization."""

import copy
import statistics

import torch
from torch.nn import functional as F

from zero_reset_tasks import Model, SEEDS, VOCAB, split_words


def jacobian(final, initial):
    """Each example depends only on its own row of initial states."""
    rows = [
        torch.autograd.grad(column.sum(), initial, retain_graph=True)[0]
        for column in final.unbind(1)
    ]
    return torch.stack(rows, dim=1)


def run_path(model, inputs, *, tanh_reference=False):
    start = inputs.new_full((len(inputs), model.width), model.initial, requires_grad=True)
    state = start
    outputs = []
    for x in inputs.unbind(1):
        if tanh_reference:
            state = (model.input(x) + model.recurrent(state)).tanh()
        else:
            state = model.step(x, state)
        outputs.append(model.readout(state))
    return torch.stack(outputs, dim=1), jacobian(state, start)


def check_mapping(inputs, labels):
    # The source uses only the width-24 tanh recurrence and affine readout.
    torch.manual_seed(17)
    source = Model("modified").double()
    encoded = copy.deepcopy(source)
    encoded.encode_initial_state_space()
    inputs = inputs.double()
    scores, j = run_path(source, inputs, tanh_reference=True)
    mapped_scores, mapped_j = run_path(encoded, inputs)
    torch.testing.assert_close(scores, mapped_scores, atol=1e-12, rtol=0)
    torch.testing.assert_close(j, mapped_j, atol=1e-12, rtol=0)

    def input_gradient(outputs, model):
        loss = F.cross_entropy(outputs[:, -1], labels)
        return torch.autograd.grad(loss, model.input.weight)[0]

    grad = input_gradient(scores, source)
    mapped_grad = input_gradient(mapped_scores, encoded)
    assert grad.norm().item() > 0
    torch.testing.assert_close(mapped_grad, -grad / 2, atol=1e-12, rtol=0)
    print(f"Max logit error: {(scores - mapped_scores).abs().max().item():.3g}")
    print(f"Max state Jacobian error: {(j - mapped_j).abs().max().item():.3g}")
    print(f"Native input gradient norm ratio: {(mapped_grad.norm() / grad.norm()).item():.6f}")


def main():
    torch.set_num_threads(1)
    _, test = split_words()
    inputs = F.one_hot(test, VOCAB).float()
    check_mapping(inputs, test[:, 0])
    print("Initial five-step state sensitivity, RMS per input direction")
    for kind in ("tanh", "modified", "encoded"):
        values = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = Model(kind)
            _, j = run_path(model, inputs)
            values.append((j.square().sum(-1).mean().sqrt()).item())
        print(f"{kind}: {statistics.mean(values):.6g} +/- {statistics.stdev(values):.3g}")


if __name__ == "__main__":
    main()

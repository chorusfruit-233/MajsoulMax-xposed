"""Average the learned parameters of two related checkpoints at equal weight."""

import argparse
from pathlib import Path

import torch
from strength import StrengthPolicy, export


def blend(left, right, out):
    policy = StrengthPolicy()
    a, b = (torch.load(path, map_location="cpu", weights_only=True) for path in [left, right])
    for key, expected in policy.named_buffers():
        if not (torch.equal(expected, a[key]) and torch.equal(expected, b[key])):
            raise ValueError(f"Mismatched feature ordering for {key}")
    for key, _ in policy.named_parameters():
        a[key] = (a[key] + b[key]) * 0.5
    policy.load_state_dict(a)
    torch.save(policy.state_dict(), out.with_suffix(".pt"))
    export(policy, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("left", "right", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    blend(args.left, args.right, args.out)

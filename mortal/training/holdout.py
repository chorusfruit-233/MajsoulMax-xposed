"""Compare two exported policies on the first three 50-game validation shards."""

import argparse
import json
from pathlib import Path

import onnx
import torch
from strength import StrengthPolicy
from train import Policy, rows, warm_start


@torch.no_grad()
def main(args):
    torch.set_num_threads(1)
    data = rows(args.data, range(3))
    y, mask = data[:, 0].long(), data[:, 1:45].bool()
    result = {}
    subsets = {
        "overall": y >= 0,
        "discard": y < 37,
        "riichi_offered": mask[:, 37],
        "north_offered": mask[:, 38],
        "pon_offered": mask[:, 39],
        "kan_offered": mask[:, 40],
        "call_or_skip": mask[:, 43],
    }
    choices = {}
    for name, path in [("baseline", args.baseline), ("candidate", args.candidate)]:
        onnx.checker.check_model(path)
        extended = any(v.name == "policy.side" for v in onnx.load(path).graph.initializer)
        policy = StrengthPolicy() if extended else Policy()
        warm_start(policy, path)
        policy.eval()
        pred = torch.cat(
            [
                policy(b[:, 45:].reshape(len(b), -1, 34).float() / 255, b[:, 1:45].bool()).argmax(1)
                for b in data.split(1024)
            ]
        )
        if not mask[torch.arange(len(y)), pred].all():
            raise ValueError("Prediction outside mask")
        choices[name] = pred
        result[name] = {
            key: [int((pred == y)[subset].sum()), int(subset.sum())] for key, subset in subsets.items()
        }
    old, new = choices["baseline"], choices["candidate"]
    result["switched_actions"] = int((new != old).sum())
    result["gained"] = int(((new == y) & (old != y)).sum())
    result["lost"] = int(((new != y) & (old == y)).sum())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    main(parser.parse_args())

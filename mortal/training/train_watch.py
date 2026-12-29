"""Pair each alternative with the frozen discard and predict heavy deal-ins."""

import argparse
from pathlib import Path

import numpy as np
import torch
from train_tempo import run, targets
from watch import select_epoch
from watch_net import init


def labels(rows, results):
    goal, diffs = targets(rows, results)
    seats = np.array([d["seat"] for d in rows])
    open_scores = np.array([d["prefix"][0]["scores"][d["seat"]] for d in rows])
    own = np.take_along_axis(results[..., :3], seats[:, None, None, None], -1)[..., 0]
    heavy = results[..., 5] * (open_scores[:, None, None] - own >= 8000)
    diffs["heavy"] = heavy[:, :, 1] - heavy[:, :, 0]
    tail = torch.tensor(diffs["heavy"].mean(1, keepdims=True), dtype=torch.float32)
    return torch.cat([goal, tail], 1), diffs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(
        p.parse_args().root.resolve(),
        name="watch",
        seed=281227,
        make_net=init,
        labels=labels,
        choose=select_epoch,
        weights=(1.0, 1.0, 0.5, 0.35, 0.7),
    )

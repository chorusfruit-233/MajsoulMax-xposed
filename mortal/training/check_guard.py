"""Test the exact public gate and exported policies on held-out hands."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_dama import verify_exports
from check_pressure import runtime
from dama_rollout import cases
from evaluate_selfplay import digest
from guard import SNAPSHOTS, START, eligible, rank_candidates, selected
from guard_net import GuardNet, init
from train import rows


def sample(items):
    high = [j for j, e in enumerate(items) if e["high"] and e["discard"] == e["after"]]
    groups = [
        (selected(items), 96),
        ([i for i in high if items[i]["copies"] >= 5], 32),
        ([i for i in high if items[i]["copies"] < 5 and not items[i]["exposed"]], 32),
    ]
    data = []
    for group, n in groups:
        assert len(group) >= n
        data.extend(group[i] for i in np.linspace(0, len(group) - 1, n, dtype=int))
    return list(enumerate(data))


@torch.no_grad()
def validate(root, path):
    torch.set_num_threads(1)
    log = json.loads((root / "run/train.json").read_text())
    assert log["selected"] == f"guard{rank_candidates(log['history']):02}"
    start = init(root / "pool")
    parent = runtime(root / "pool" / (START + ".onnx"))
    item = cases(root)
    probes = sample(item)
    data = rows(path, range(3))
    y = data[:, 0].long()
    mask = data[:, 1:45].bool()
    x = data[:, 45:].reshape(len(y), -1, 34)
    assert len(x) == 47128 and mask[:, 41].sum() == 1151
    chunks = torch.arange(len(x)).split(384)
    stored = []
    for ix in chunks:
        obs = x[ix].float() / 255
        out, z, g, p, q, high, f = start.inputs(obs, mask[ix])
        assert torch.equal(start.base(obs, mask[ix]), out)
        assert not ((p != q) & high).any()
        stored.append((out, z, g.flatten(), p.flatten(), high.flatten(), f))
    scores, z, active, discard, high, f = [torch.cat(col) for col in zip(*stored, strict=True)]
    old = scores.argmax(1)

    def stats(pred):
        changes = old != pred
        assert not (changes & ~active).any()
        assert not (changes & ((old != 37) | (discard != pred))).any()
        values = {}
        for key, rows_ix in {
            "all": torch.ones_like(active),
            "high": high,
            "target": active,
            "excluded": ~active,
            "win": mask[:, 41],
            "north": mask[:, 38],
            "wide": high & (f[:, 5] > 0),
            "known": high & (f[:, 5] == 0) & (f[:, 10] > 0),
            "risk": active & (z[:, -1] > 0),
        }.items():
            values[key] = {
                "n": int(rows_ix.sum()),
                "old": int((old[rows_ix] == 37).sum()),
                "new": int((pred[rows_ix] == 37).sum()),
                "changes": int(changes[rows_ix].sum()),
                "matches": int((pred[rows_ix] == y[rows_ix]).sum()),
            }
        return values

    result = {START: stats(old)}
    for i in SNAPSHOTS:
        name = f"guard{i:02}"
        model = GuardNet().eval()
        ondisk = root / "run" / (name + ".onnx")
        assert log["history"][i - 1]["sha256"] == digest(ondisk)
        model.load_state_dict(torch.load(ondisk.with_suffix(".pt"), weights_only=True, map_location="cpu"))
        assert all(torch.equal(v, model.base.state_dict()[k]) for k, v in start.base.state_dict().items())
        assert all(torch.isfinite(t).all() for t in model.state_dict().values())
        check = verify_exports(
            root, item, model, runtime(ondisk), parent, sample=probes, unchanged=lambda d: not eligible(d)
        )
        assert check["ort"] == 480 and check["bypass"] == 384
        expected = scores.clone()
        expected[active, 37] -= model.penalty(z[active]).flatten()
        for ix in chunks:
            actual = model(x[ix].float() / 255, mask[ix])
            torch.testing.assert_close(actual, expected[ix], rtol=1e-5, atol=1e-5)
            assert torch.equal(actual[~active[ix]], scores[ix][~active[ix]])
        result[name] = {**stats(expected.argmax(1)), **check}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("holdout", type=Path)
    args = p.parse_args()
    print(json.dumps(validate(args.root, args.holdout), indent=2))

"""Check the selected policy's response to groups of features on development walls."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dama import DamaNet
from evaluate_dama import policies
from train_dama import inputs, load, utility, weights

# Keep a feature in every group that uses it, including interaction terms.
GROUPS = {
    "risk": list(range(9, 18)) + [19],
    "wait": [2, 4, 5, 6, 7, 8, 16, 17],
    "placement": list(range(20, 29)),
    "value": [0, 1, 3, 14, 18, 28],
}


@torch.no_grad()
def analyze(root):
    torch.set_num_threads(1)
    path = list(policies(root).values())[-1].with_suffix(".pt")
    net = DamaNet().eval()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    items, x, mask, ids, records, outcomes, train = load(root)
    features, gaps = inputs(net, x, mask, items, ids)
    train_features = features[train]
    torch.testing.assert_close(net.mu[0], train_features.mean(0))
    torch.testing.assert_close(net.sd[0], train_features.std(0).clamp_min(0.06))
    features, gaps = features[~train], gaps[~train]
    outcomes = outcomes[~train]
    records = [d for d, flag in zip(records, train, strict=True) if not flag]
    w = weights(records)
    values, points, _, _ = utility(outcomes, records)
    base = gaps.numpy() > 0

    def score(f):
        return (gaps + net.scale * net.estimate(f).flatten().clamp(-1.5, 1.5)).numpy()

    full = score(features)
    new = full > 0
    result = {}
    for group, cols in {"full": [], **GROUPS}.items():
        alt = features.clone()
        alt[:, cols] = net.mu[:, cols]
        s = score(alt)
        action = s > 0
        flip = action != new
        direction = action.astype(int) - base.astype(int)

        def diff(v, direction=direction):
            return float(np.average(direction * (v[:, :, 1] - v[:, :, 0]).mean(1), weights=w))

        result[group] = {
            "n": len(records),
            "columns": cols,
            "flips": int(flip.sum()),
            "became_riichi": int((flip & action).sum()),
            "became_dama": int((flip & ~action).sum()),
            "chases": int(action.sum()),
            "abs_score_change": float(np.abs(full - s).mean()),
            "gain": diff(values),
            "point_delta": diff(points),
            "deal_delta": diff(outcomes[..., 5]),
            "win_delta": diff(outcomes[..., 4]),
        }
    h = json.loads((root / "run/train.json").read_text())
    stat = next(e["dev"] for e in h["history"] if e.get("sha256") and e["step"] == int(h["selected"][-2:]))
    assert result["full"]["chases"] == stat["new_chase"]
    for field in ("gain", "point_delta", "deal_delta", "win_delta"):
        np.testing.assert_allclose(result["full"][field], stat[field], atol=1e-7)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print(json.dumps(analyze(p.parse_args().root.resolve()), indent=2))

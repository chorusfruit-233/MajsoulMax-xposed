"""Fit a small yakuman win-margin correction above the fixed honor16 ONNX model."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from evaluate_selfplay import digest
from rare_hands import FAMILIES
from rare_net import Calibration, export, gap, patterns
from rare_samples import PARENT, check
from torch.nn import functional as F

STEPS = 320
RATE = 0.04
FINAL = "honor16-y"


def features(data):
    def array(field):
        return torch.from_numpy(data[field].copy())

    m = array("mask")
    flags = patterns(array("counts").float(), array("last").float(), m)
    assert flags.gather(1, array("family").long()[:, None]).all() and flags.any(1).all()
    y = array("before")
    return flags, m[:, 43:44], gap(y)


def stats(data, before, after):
    def aggregate(sel):
        first, second = before[sel], after[sel]
        return {
            "n": len(first),
            "declines_before": int((first <= 0).sum()),
            "declines_after": int((second <= 0).sum()),
            "minimum_before": float(first.min()),
            "minimum_after": float(second.min()),
        }

    out = {"all": aggregate(np.ones(len(data), dtype=bool))}
    for flag, label in ((False, "tsumo"), (True, "ron")):
        out[label] = aggregate(data["ron"] == flag)
        for i, family in enumerate(FAMILIES):
            out[family + "_" + label] = aggregate((data["family"] == i) & (data["ron"] == flag))
    return out


def fit(data):
    flags, ron, margin = features(data)
    model = Calibration()
    optim = torch.optim.Adam(model.parameters(), lr=RATE, foreach=False)
    # All examples are complete closed structural yakuman. Rank the legal
    # win above the parent's strongest alternative. Weight rare refusals
    # more heavily, regularizing the size of the change.
    weight = 1 + 80 * (margin <= 0).float()
    history = []
    for epoch in range(1, STEPS + 1):
        delta = model.correction(flags, ron, margin)
        loss = (weight * F.softplus(2 - margin - delta) + 0.035 * delta.square()).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if epoch in (1, 20, 40, 80, 160, STEPS):
            with torch.no_grad():
                updated = margin + model.correction(flags, ron, margin)
                history.append(
                    {
                        "step": epoch,
                        "loss": loss.item(),
                        "slope": model.shortfall.item(),
                        "minimum": updated.min().item(),
                        "declines": int((updated <= 0).sum()),
                    }
                )
    return model.eval(), history


def run(root, verify):
    torch.set_num_threads(1)
    parent = root / "run/honor16.onnx"
    assert digest(parent) == PARENT
    folder = root / "rare"
    train = folder / "train.npz"
    with np.load(train, allow_pickle=False) as f:
        data = f["data"]
    check(data, "train")
    model, history = fit(data)
    dest = root / "run" / (FINAL + ".onnx")
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "candidate.onnx"
        export(parent, model, out)
        if verify:
            assert out.read_bytes() == dest.read_bytes()
        else:
            dest.write_bytes(out.read_bytes())
    result = {
        "name": FINAL,
        "parent": PARENT,
        "sha256": digest(dest),
        "data": digest(train),
        "steps": STEPS,
        "learning_rate": RATE,
        "parameters": sum(p.numel() for p in model.parameters()),
        "order": list(FAMILIES),
        "history": history,
        "weights": {k: v.tolist() for k, v in model.state_dict().items()},
    }
    with torch.no_grad():
        flags, ron, margin = features(data)
        after = margin + model.correction(flags, ron, margin)
        result["train"] = stats(data, margin, after)
        assert (after >= margin).all() and (after > 0).all()
    path = folder / "calibration.json"
    if verify:
        assert result == json.loads(path.read_text())
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def restore(root):
    config = json.loads((root / "rare/calibration.json").read_text())
    assert config["parent"] == PARENT and config["sha256"] == digest(root / "run" / (FINAL + ".onnx"))
    model = Calibration().eval()
    model.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in config["weights"].items()})
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = run(a.root.resolve(), a.verify)
    print(result["history"][-1], result["train"]["all"], result["sha256"])

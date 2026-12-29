"""Validate the open-hand correction on a game-disjoint holdout and on actual pon offers."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_pressure import runtime
from dama_cases import load_state
from dama_rollout import cases
from evaluate_selfplay import digest
from honor_cases import route
from honor_net import HonorNet, init
from honor_rollout import positions
from selfplay import pack
from strike import START
from train import C, rows
from train_honor import SNAPSHOTS, select_epoch


def public_samples(root):
    data = cases(root / "call")
    selected = positions(data)
    ids = [selected[i] for i in np.linspace(0, len(selected) - 1, 512, dtype=int)]
    ids.extend(i for i, d in enumerate(data) if d["old"] == 39 and i % 29 == 0)
    ids = ids[:704]
    assert len(ids) == 704
    original = np.load(root / "call/cases.npy", allow_pickle=False)
    for index in ids:
        d = data[index]
        x, m = load_state(d["prefix"], d["seat"]).encode_obs(5, False)
        assert m[39] and m[43] and m.sum() == 2 and not x[638, 0]
        np.testing.assert_array_equal(pack(x), original[index])
        yield x[None], m[None], d["old"]


def parity(root, name, samples):
    path = root / "run" / (name + ".onnx")
    fast = runtime(path)
    dense = runtime(path.with_suffix(".dense.onnx"))
    old = runtime(root / "run" / (START + ".onnx"))
    errors = []
    changes = 0
    for x, m, choice in samples:
        feeds = {"obs": x, "mask": m}
        a, b, c = (k.run(None, feeds)[0][0] for k in (old, dense, fast))
        assert a.argmax() == choice
        np.testing.assert_allclose(b, c, atol=1e-5, rtol=1e-5)
        assert c.argmax() == b.argmax() and np.isfinite(c[m[0]]).all()
        if a.argmax() != c.argmax():
            assert choice == 43 and c.argmax() == 39
            changes += 1
        if choice == 39:
            assert np.array_equal(a, c)
        errors.append(float(np.max(abs(b - c))))
    return {"positions": len(samples), "different": changes, "onnx_mismatches": 0, "max_error": max(errors)}


@torch.no_grad()
def verify(root, holdout):
    torch.set_num_threads(1)
    log = json.loads((root / "run/honor.json").read_text())
    assert log["selected"] == f"honor{select_epoch(log['history']):02}"
    raw = rows(holdout, range(3))
    m = raw[:, 1:45].bool()
    x = raw[:, 45:].reshape(len(raw), -1, 34)
    assert len(x) == 47128 and int(m[:, 41].sum()) == 1151 and int(m[:, 38].sum()) == 4110
    net = init(root / "pool")
    parts = []
    for ix in torch.arange(len(x)).split(320):
        obs = x[ix].float() / 255
        parts.append(net.inputs(obs, m[ix]))
    y, z, gate, gap = [torch.cat(a) for a in zip(*parts, strict=True)]
    gate = gate[:, 0]
    assert gate.any()
    old = y.argmax(1)
    for k in torch.nonzero(m[:, 39]).flatten().tolist():
        possible = route(x[k].numpy(), m[k].numpy())
        active = bool(possible and -3 <= gap[k].item() < 0)
        assert bool(gate[k]) == active

    def flag(i):
        return x[:, C(i), 0] > 0

    no_change = {
        "outside": ~gate,
        "win": m[:, 41],
        "north": m[:, 38],
        "riichi": m[:, 37],
        "kan": m[:, 40],
        "threat": flag(622) | flag(623) | flag(625) | flag(626),
        "tenpai": flag(630),
        "furiten": flag(629),
        "own_riichi": flag(637),
        "previous_pon": old == 39,
        "southern_lead": flag(13) & (x[:, C(23), 28] > 0),
    }
    for v in no_change.values():
        assert not (gate & v).any()
    groups = {"all": torch.ones_like(gate), "eligible": gate, **no_change}
    samples = list(public_samples(root))
    report = {}
    for step in SNAPSHOTS:
        key = f"honor{step:02}"
        path = root / "run" / (key + ".onnx")
        assert digest(path) == log["history"][step - 1]["sha256"]
        model = HonorNet().eval()
        model.load_state_dict(torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True))
        assert all(torch.equal(v, model.base.state_dict()[k]) for k, v in net.base.state_dict().items())
        expected = y.clone()
        expected[gate, 39] += model.bonus(z[gate])[:, 0]
        for ix in torch.arange(len(x)).split(320):
            actual = model(x[ix].float() / 255, m[ix])
            torch.testing.assert_close(actual, expected[ix], atol=1e-5, rtol=1e-5)
            assert torch.equal(actual[~gate[ix]], y[ix][~gate[ix]])
        new = expected.argmax(1)
        changed = new != old
        assert (~changed | ((old == 43) & (new == 39) & gate)).all()
        hold = {k: {"n": int(t.sum()), "changes": int((changed & t).sum())} for k, t in groups.items()}
        proof = parity(root, key, samples)
        report[key] = {"holdout": hold, "tools": proof}
        print(key, hold["all"], hold["eligible"], proof, flush=True)
    (root / "call/holdout.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("holdout", type=Path)
    args = p.parse_args()
    verify(args.root, args.holdout)

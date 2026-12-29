"""Paired legal actions, export correctness, fixed-state and frozen weight checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from balance import START
from check_pressure import runtime
from dama import DamaNet, init
from dama_cases import load_state
from dama_rollout import cases, selected
from evaluate_selfplay import digest
from train import Export, rows
from train_dama import SNAPSHOTS, rank_candidates


def verify_exports(root, item, net, session, parent, *, sample=None, unchanged=None):
    ids = selected(item)
    wrapper = Export(net)
    checked = bypass = revised = 0
    if sample is None:
        sample = [(j, ids[j]) for j in np.linspace(0, len(ids) - 1, 96, dtype=int)]
    for j, index in sample:
        d = item[index]
        state = load_state(d["prefix"], d["seat"])
        obs, legal = state.encode_obs(5, False)
        for mode in (0, 1, 2):
            a, m = obs.copy(), legal.copy()
            if mode == 1:
                # Additional win, kan, North, double riichi or no riichi.
                k = int(j) % 5
                if k < 3:
                    m[[41, 40, 38][k]] = True
                else:
                    a[[625, 626]] = float(k == 3)
            if mode == 2:
                state.update(json.dumps({"type": "reach", "actor": d["seat"]}))
                a, m = state.encode_obs(5, False)
            feeds = {"obs": a[None], "mask": m[None]}
            actual = session.run(None, feeds)[0]
            base = parent.run(None, feeds)[0]
            ref = wrapper(torch.from_numpy(a[None]), torch.from_numpy(m[None])).numpy()
            np.testing.assert_allclose(actual, ref, atol=1e-4, rtol=1e-4)
            assert m[actual.argmax()] and actual.argmax() == ref.argmax()
            if mode != 1:
                assert actual[:, :37].argmax() == d["discard"]
            if mode or (unchanged is not None and unchanged(d)):
                np.testing.assert_allclose(actual, base, atol=1e-4, rtol=1e-4)
                assert actual.argmax() == base.argmax()
                bypass += 1
            else:
                revised += int(actual.argmax() != base.argmax())
            checked += 1
    return {"ort": checked, "bypass": bypass, "changed": revised}


def counters(y, base, pred, active, features, mask):
    changed = pred != base
    new = pred == 37
    old = base == 37
    assert not (changed & ~active).any() and not (changed & (old == new)).any()
    output = {}
    for key, scope in (
        ("target", active),
        ("excluded", ~active),
        ("win", mask[:, 41]),
        ("wide", active & (features[:, 5] > 0)),
        ("narrow", active & (features[:, 5] == 0)),
        ("leader", active & (features[:, 20] > 0)),
        ("behind", active & (features[:, 20] == 0)),
        ("river", active & (features[:, 9] > 0)),
        ("other", active & (features[:, 9] == 0)),
    ):
        output[key] = {
            "n": int(scope.sum()),
            "old": int((scope & old).sum()),
            "new": int((scope & new).sum()),
            "changes": int((scope & changed).sum()),
            "added": int((scope & new & ~old).sum()),
            "skipped": int((scope & old & ~new).sum()),
            "matches": int((scope & (pred == y)).sum()),
        }
    return output


@torch.no_grad()
def validate(root, path):
    torch.set_num_threads(1)
    torch.manual_seed(62124)
    log = json.loads((root / "run/train.json").read_text())
    assert log["selected"] == f"dama{rank_candidates(log['history']):02}"
    start = init(root / "pool")
    parent = runtime(root / "pool" / (START + ".onnx"))
    item = cases(root)
    data = rows(path, range(3))
    y = data[:, 0].long()
    mask = data[:, 1:45].bool()
    x = data[:, 45:].reshape(len(y), -1, 34)
    assert len(x) == 47128 and mask[:, 41].sum() == 1151
    result = {}
    all_ix = torch.arange(len(x)).split(384)
    stored = []
    for ix in all_ix:
        obs = x[ix].float() / 255
        b = start.base(obs, mask[ix])
        f, g, p, q = start.inputs(obs, mask[ix], b)
        assert not ((p != q) & g).any()
        stored.append((b, f, g.flatten(), p.flatten()))
    scores, feats, active, chosen = [torch.cat(col) for col in zip(*stored, strict=True)]
    previous = scores.argmax(1)
    result[START] = counters(y, previous, previous, active, feats, mask)
    for i in SNAPSHOTS:
        name = f"dama{i:02}"
        model = DamaNet().eval()
        ondisk = root / "run" / (name + ".onnx")
        assert log["history"][i - 1]["sha256"] == digest(ondisk)
        model.load_state_dict(torch.load(ondisk.with_suffix(".pt"), weights_only=True, map_location="cpu"))
        assert all(torch.equal(v, model.base.state_dict()[k]) for k, v in start.base.state_dict().items())
        assert all(torch.isfinite(t).all() for t in model.state_dict().values())
        check = verify_exports(root, item, model, runtime(ondisk), parent)
        expected = scores.clone()
        expected[active, 37] += model.scale * model.estimate(feats[active]).flatten().clamp(-1.5, 1.5)
        for ix in all_ix:
            actual = model(x[ix].float() / 255, mask[ix])
            torch.testing.assert_close(expected[ix], actual, rtol=1e-5, atol=1e-5)
            assert torch.equal(actual[~active[ix]], scores[ix][~active[ix]])
        pred = expected.argmax(1)
        assert not (active & (pred != 37) & (pred != chosen)).any()
        result[name] = {**counters(y, previous, pred, active, feats, mask), **check}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("holdout", type=Path)
    opt = p.parse_args()
    print(json.dumps(validate(opt.root, opt.holdout), indent=2))

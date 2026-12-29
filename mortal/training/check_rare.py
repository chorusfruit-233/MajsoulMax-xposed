"""Recheck the calibrated model on independent synthetic hands and real public states."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from arena import Engine
from dama_cases import load_state
from evaluate_selfplay import digest
from rare_net import lower_bound, patterns, verify_parent
from rare_samples import check, stream
from train import C, rows
from train_rare import FINAL, features, restore, stats


def compact_holdout(path):
    data = rows(path, range(3))
    mask = data[:, 1:45].bool()
    hand = data[:, 45:].reshape(len(data), -1, 34)
    flags = patterns(hand[:, :4].float().sum(1) / 255, hand[:, C(639)].float() / 255, mask)
    assert len(data) == 47128 and mask[:, 41].sum() == 1151
    assert not (flags.any(1) & ~mask[:, 41]).any()
    return {
        "positions": len(mask),
        "offered": int(mask[:, 41].sum()),
        "eligible": int(flags.any(1).sum()),
        "ineligible": int((~flags.any(1)).sum()),
        "eligible_human_declines": int(((data[:, 0] != 41) & flags.any(1)).sum()),
    }


def choices(sessions, x, m):
    inputs = {"obs": x[None], "mask": m[None]}
    old, new = [s.run(None, inputs)[0][0] for s in sessions]
    assert np.isfinite(old[m]).all() and np.isfinite(new[m]).all()
    assert np.array_equal(old[:41], new[:41]) and np.array_equal(old[42:], new[42:])
    assert new[41] >= old[41]
    return old, new


def regression(root, sessions):
    d = json.loads((root / "optional-hand.json").read_text())
    x, m = load_state(d["public"], d["seat"]).encode_obs(5, False)
    assert np.flatnonzero(m).tolist() == d["mask"]
    a, b = choices(sessions, x, m)
    assert a.argmax() == 26 and b.argmax() == 41 and m[41] and not m[43]
    m[41] = False
    y, z = choices(sessions, x, m)
    assert np.array_equal(y, z) and z.argmax() == 26
    return {"seed": d["seed"], "before": int(a.argmax()), "after": int(b.argmax()), "masked": int(z.argmax())}


def fixtures(root, sessions):
    h = root / "host"
    with np.load(root / "sample.npz") as f:
        x, m = f["obs"], f["mask"]
    assert len(x) == 3336
    for obs, mask in zip(x, m, strict=True):
        old, new = choices(sessions, obs, mask)
        np.testing.assert_array_equal(old, new)
    additional = 0
    for line in (h / "honor16.tsv").read_text().splitlines():
        d = json.loads(line.split("\t", 2)[2])
        obs, mask = load_state(d["events"], d["seat"]).encode_obs(5, False)
        old, new = choices(sessions, obs, mask)
        np.testing.assert_array_equal(old, new)
        additional += 1
    assert additional == 61
    return {"positions": len(x), "extra": additional, "disagreements": 0}


def audit_graph(root, data, session, adjusted):
    # Verify the actual end-to-end graph, not just the one-layer calibration.
    count = 0
    for i, (family, ron, declared, key, _, x, m) in enumerate(stream("check")):
        row = data[i]
        assert (family, ron, declared) == (row["family"], row["ron"], row["declared"])
        assert key == row["id"].tobytes().ljust(16, b"\0")
        assert np.array_equal(x[:4].sum(0), row["counts"]) and np.array_equal(x[639], row["last"])
        assert np.array_equal(m, row["mask"])
        q = session.run(None, {"obs": x[None], "mask": m[None]})[0][0]
        assert q.argmax() == 41 and np.isfinite(q[m]).all()
        for sel in (slice(0, 41), slice(42, None)):
            assert np.array_equal(q[sel], row["before"][sel])
        expected = row["before"][41] + adjusted[i]
        assert abs(q[41] - expected) < 0.0002
        count += 1
        if count % 4096 == 0:
            print("checked", count, flush=True)
    assert count == len(data)
    return {"checked": count, "errors": 0}


@torch.no_grad()
def verify(root, holdout=None, full=False):
    torch.set_num_threads(1)
    parent = root / "run/honor16.onnx"
    model = root / "run" / (FINAL + ".onnx")
    verify_parent(parent, model)
    net = restore(root)
    retained = root / "rare/validation.json"
    with np.load(root / "rare/check.npz", allow_pickle=False) as f:
        data = f["data"]
    check(data, "check")
    with np.load(root / "rare/train.npz", allow_pickle=False) as f:
        assert not len(np.intersect1d(f["data"]["id"], data["id"]))
    flags, ron, margin = features(data)
    delta = net.correction(flags, ron, margin)
    assert (margin + delta > 0).all()
    sessions = [Engine(p, "candidate", True).session for p in (parent, model)]
    assert lower_bound(net) > 0.05
    summary = {
        "model": digest(model),
        "dataset": digest(root / "rare/check.npz"),
        "results": stats(data, margin, margin + delta),
        "minimum_offset": float(net.offset.min()),
        "real_decline": regression(root, sessions),
        "frozen": fixtures(root, sessions),
    }
    if holdout is not None:
        summary["held_out"] = compact_holdout(holdout)
    if full:
        summary["onnx"] = audit_graph(root, data, sessions[1], delta[:, 0].numpy())
    if holdout is not None and full:
        retained.write_text(json.dumps(summary, indent=2) + "\n")
    else:
        previous = json.loads(retained.read_text())
        assert all(previous[k] == v for k, v in summary.items())
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--holdout", type=Path)
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    out = verify(a.root.resolve(), a.holdout, a.full)
    print(out["results"]["all"], out["real_decline"], out.get("held_out"), out.get("onnx"))

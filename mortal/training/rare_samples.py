"""Public structural-yakuman examples. Save only policy outputs and the features needed for calibration."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from arena import Engine
from evaluate_selfplay import digest
from rare_hands import FAMILIES, ORPHANS, observation, position, sample

PARENT = "45c1584c7a6adfe374542d5042a6a810450586f8afa1354bf60c8d398e00b408"
PARTS = {"train": (730329, 16, 512), "check": (932731, 32, 1024)}
DTYPE = np.dtype(
    [
        ("id", "S16"),
        ("family", "u1"),
        ("ron", "?"),
        ("declared", "?"),
        ("counts", "u1", (34,)),
        ("last", "u1", (34,)),
        ("mask", "?", (44,)),
        ("before", "<f4", (44,)),
    ]
)


def stream(part):
    seed, repeats, count = PARTS[part]
    for family_id, family in enumerate(FAMILIES):
        for ron in (False, True):
            rng = random.Random(seed + family_id * 10 + int(ron))
            n = 169 * repeats if not family_id else count
            done = 0
            while done < n:
                if family == "kokushi":
                    pair = ORPHANS[(done // 13) % 13]
                    hand = list(ORPHANS) + [pair]
                    draw = ORPHANS[done % 13]
                else:
                    hand, draw = sample(rng, family, ron)
                # Include declared riichi, including all pairs/winning tiles,
                # in the held-out stress set. Training leaves that case out.
                declared = part == "check" and (done // 169 if not family_id else done) % 4 == 3
                data = position(rng, hand, draw, ron, declared=declared)
                if data is None:
                    continue
                x, m = observation(data, ron)
                assert bool(x[637, 0]) == declared and not x[638, 0]
                fingerprint = hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).digest()[:16]
                yield family_id, ron, declared, fingerprint, data, x, m
                done += 1


def check(data, part):
    _, repeats, count = PARTS[part]
    assert data.dtype == DTYPE and len(data) == 2 * (169 * repeats + count * (len(FAMILIES) - 1))
    assert len(np.unique(data["id"])) == len(data)
    assert data["mask"][:, 41].all()
    assert np.array_equal(data["mask"][:, 43], data["ron"])
    assert np.isfinite(data["before"][data["mask"]]).all()
    assert (data["counts"].sum(1) + data["last"].sum(1) == 14).all()
    assert (data["last"].sum(1) == data["ron"]).all()
    assert (data["counts"] + data["last"] <= 4).all()
    for i in range(len(FAMILIES)):
        for ron in (False, True):
            subset = data[(data["family"] == i) & (data["ron"] == ron)]
            assert len(subset) == (count if i else 169 * repeats)
            assert subset["declared"].sum() == (len(subset) // 4 if part == "check" else 0)


def generate(root, part, verify):
    model = root / "run/honor16.onnx"
    assert digest(model) == PARENT
    net = Engine(model, "candidate", True)
    rows = []
    for i, (family, ron, declared, key, _, x, m) in enumerate(stream(part), 1):
        y = net.session.run(None, {"obs": x[None], "mask": m[None]})[0][0]
        rows.append((key, family, ron, declared, x[:4].sum(0), x[639], m, y))
        if i % 2048 == 0:
            print(part, i, flush=True)
    result = np.array(rows, dtype=DTYPE)
    check(result, part)
    folder = root / "rare"
    folder.mkdir(exist_ok=True)
    path = folder / (part + ".npz")
    if verify:
        with np.load(path, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["data"], result)
    else:
        np.savez_compressed(path, data=result)
    print(part, len(result), "old declines", int((result["before"].argmax(1) != 41).sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("part", choices=PARTS)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    generate(a.root.resolve(), a.part, a.verify)

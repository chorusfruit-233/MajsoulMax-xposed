"""Replay public v5 decisions through the dense and the conditional ONNX exports."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from check_pressure import runtime
from dama_cases import load_state
from dama_rollout import cases
from evaluate_selfplay import digest
from honor_cases import route as honor_route
from replay_balance import public_prefix
from selfplay import pack
from shape_cases import SOURCES
from south_cases import histories, read_game
from strike import START, check_pool


def collect(root, records):
    from libriichi.state import PlayerState

    obs, masks = [], []
    first = SOURCES[0]
    for seed in range(first, first + 8):
        for seat in range(3):
            hands, _ = histories(read_game(records, first, seed, seat, START))
            for hand in hands:
                state = PlayerState(seat)
                for event in public_prefix(hand, seat):
                    if event["type"] in ("end_kyoku", "hora", "ryukyoku"):
                        break
                    permissions = state.update(json.dumps(event))
                    if not permissions.can_act:
                        continue
                    x, m = state.encode_obs(5, False)
                    assert m.any()
                    obs.append(x)
                    masks.append(m)
    # Include a range of actual borderline one-shanten decisions as well
    # as the chronological sample so narrow corrections are exercised.
    extra = []
    for d in cases(root):
        if d["seed"] >= SOURCES[-1]:
            extra.append(d)
    for i in np.linspace(0, len(extra) - 1, 512, dtype=int):
        d = extra[i]
        x, m = load_state(d["prefix"], d["seat"]).encode_obs(5, False)
        np.testing.assert_array_equal(np.flatnonzero(m), d["mask"])
        obs.append(x)
        masks.append(m)
    np.savez_compressed(root / "sample.npz", obs=np.stack(obs), mask=np.stack(masks))
    print("samples", len(obs), "including 512 extra paired states", flush=True)


def check(root, name):
    check_pool(root / "pool")
    with np.load(root / "sample.npz", allow_pickle=False) as archive:
        observations = archive["obs"]
        masks = archive["mask"]
    deployed = root / "run" / (name + ".onnx")
    dense = root / "pool" / deployed.name if name == START else deployed.with_suffix(".dense.onnx")
    original, optimized = runtime(dense), runtime(deployed)
    if name != START:
        parent = runtime(root / "run" / (START + ".onnx"))
    largest = 0.0
    stats = Counter()
    for x, m in zip(observations, masks, strict=True):
        feeds = {"obs": x[None], "mask": m[None]}
        y, z = (s.run(None, feeds)[0][0] for s in (original, optimized))
        assert z.shape == (44,) and np.isfinite(z[m]).all()
        assert np.allclose(y, z, rtol=1e-5, atol=1e-5)
        largest = max(largest, float(np.abs(y - z).max()))
        assert m[z.argmax()] and y.argmax() == z.argmax()
        stats["positions"] += 1
        stats["wins"] += int(m[41])
        stats["north"] += int(m[38])
        stats["riichi"] += int(m[37])
        stats["pressure"] += int(x[625, 0] + x[626, 0] > 0)
        if name != START:
            old = parent.run(None, feeds)[0][0]
            if old.argmax() != z.argmax():
                if name.startswith("honor"):
                    assert old.argmax() == 43 and z.argmax() == 39
                    assert honor_route(pack(x), m) and not x[638, 0]
                else:
                    assert x[631, 0] and not m[37:].any() and not x[638, 0] and not x[646, 0]
                stats["changed"] += 1
    for field in ("wins", "north", "riichi", "pressure"):
        assert stats[field] > 0
    proof = {
        "dense": digest(dense),
        "mobile": digest(deployed),
        "inputs": digest(root / "sample.npz"),
        "max_error": largest,
        "action_mismatches": 0,
        "counts": dict(stats),
    }
    print(name, proof, flush=True)
    (root / "run" / (name + ".parity.json")).write_text(json.dumps(proof, indent=2) + "\n")


def bench(root, name):
    with np.load(root / "sample.npz", allow_pickle=False) as archive:
        observations = archive["obs"][:-512]
        masks = archive["mask"][:-512]
    deployed = root / "run" / (name + ".onnx")
    dense = root / "pool" / deployed.name if name == START else deployed.with_suffix(".dense.onnx")
    engines = [runtime(dense), runtime(deployed)]
    pairs = []
    for i, (x, m) in enumerate(zip(observations, masks, strict=True)):
        feeds = {"obs": x[None], "mask": m[None]}
        line = [0, 0]
        for j in (i % 2, 1 - i % 2):
            start = time.thread_time_ns()
            engines[j].run(None, feeds)
            line[j] = (time.thread_time_ns() - start) / 1e6
        if i >= 32:
            pairs.append(line)
    result = {
        "count": len(pairs),
        "device": "Linux CPU, one thread, ONNX only",
        "milliseconds": {
            "mean": np.mean(pairs, 0).tolist(),
            "median": np.median(pairs, 0).tolist(),
            "p95": np.quantile(pairs, 0.95, axis=0).tolist(),
        },
    }
    (root / "run" / (name + ".benchmark.json")).write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--records", type=Path)
    p.add_argument("--bench", action="store_true")
    a = p.parse_args()
    if a.records:
        collect(a.root, a.records)
    check(a.root, a.name)
    if a.bench:
        bench(a.root, a.name)

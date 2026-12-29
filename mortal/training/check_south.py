"""Check frozen scope, rank inputs, ONNX export and held-out action changes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_pressure import runtime
from dama_cases import load_state
from dama_rollout import cases
from evaluate_selfplay import digest
from guard import START
from south_cases import SNAPSHOTS, rank_candidates
from south_net import SouthNet, init
from train import C, Export, rows


def probes(data):
    ids = []
    for name in ("first", "chase", "contest", "tenpai", "one"):
        pool = [i for i, d in enumerate(data) if d["plan"] == name]
        ids.extend(pool[i] for i in np.linspace(0, len(pool) - 1, 32, dtype=int))
    return [data[i] for i in ids]


def check_exports(net, runtime_net, parent, items):
    model = Export(net)
    examples = bypass = changed = 0
    for i, d in enumerate(items):
        state = load_state(d["prefix"], d["seat"])
        obs, legal = state.encode_obs(5, False)
        for mode in range(3):
            a, m = obs.copy(), legal.copy()
            if mode == 1:
                # Additional win, kan, North or double riichi.
                k = i % 4
                if k < 3:
                    m[[41, 40, 38][k]] = True
                else:
                    a[[625, 626]] = 1.0
            if mode == 2:
                if i % 3 == 0:
                    a[23, 28] = 0
                    a[23, 27] = 1
                elif i % 3 == 1:
                    a[638] = 1
                elif legal[37]:
                    state.update(json.dumps({"type": "reach", "actor": d["seat"]}))
                    a, m = state.encode_obs(5, False)
                else:
                    a[637] = 1
            feeds = {"obs": a[None], "mask": m[None]}
            actual = runtime_net.run(None, feeds)[0]
            old = parent.run(None, feeds)[0]
            ref = model(torch.from_numpy(a[None]), torch.from_numpy(m[None])).numpy()
            np.testing.assert_allclose(actual, ref, atol=1e-4, rtol=1e-4)
            assert m[actual.argmax()] and actual.argmax() == ref.argmax()
            if mode:
                np.testing.assert_allclose(actual, old, atol=1e-4, rtol=1e-4)
                assert actual.argmax() == old.argmax()
                bypass += 1
            else:
                assert old.argmax() == d["old"] and actual.argmax() in (d["lo"], d["hi"])
                changed += int(old.argmax() != actual.argmax())
            examples += 1
    return {"ort": examples, "bypass": bypass, "changed": changed}


@torch.no_grad()
def validate(root, path):
    torch.set_num_threads(1)
    log = json.loads((root / "run/train.json").read_text())
    assert log["selected"] == f"south{rank_candidates(log['history']):02}"
    net = init(root / "pool")
    original = runtime(root / "pool" / (START + ".onnx"))
    items = probes(cases(root))
    data = rows(path, range(3))
    mask = data[:, 1:45].bool()
    x = data[:, 45:].reshape(len(data), -1, 34)
    assert len(x) == 47128 and mask[:, 41].sum() == 1151
    chunks = torch.arange(len(x)).split(288)
    stored = []
    for ix in chunks:
        obs = x[ix].float() / 255
        y, z, scope, lo, hi, _after, _gap, frozen = net.inputs(obs, mask[ix])
        assert torch.equal(net.base(obs, mask[ix]), y)
        stored.append((y, z, scope[:, 0], lo[:, 0], hi[:, 0], frozen[:, 0]))
    scores, z, active, lo, hi, frozen = [torch.cat(parts) for parts in zip(*stored, strict=True)]
    old = scores.argmax(1)
    south = x[:, C(23), 28] > 0
    assert not ((~south | mask[:, 38:].any(1)) & active).any()
    assert not (active & (old != lo) & (old != hi)).any()
    wide = active & (z[:, 21] > 0) & (z[:, 22] > 0) & (old == hi)
    risk = active & (z[:, 27] > 0) & (z[:, 20] <= 0.5) & (hi == 37) & (old != 37)
    assert not ((wide | risk) & ~frozen).any()

    def summary(pred):
        diff = old != pred
        assert not (diff & (~active | frozen)).any()
        assert not (diff & (pred != hi) & (pred != lo)).any()
        assert not (diff & ~mask.gather(1, pred[:, None]).flatten()).any()
        groups = {
            "all": torch.ones_like(active),
            "eligible": active,
            "outside": ~active,
            "non_south": ~south,
            "wide_attack": wide,
            "risk_pass": risk,
            "win": mask[:, 41],
            "north": mask[:, 38],
            "other": mask[:, 38:].any(1),
            "leader": active & (z[:, 0] > 0),
            "behind": active & (z[:, 0] == 0),
        }
        return {
            k: {"n": int(g.sum()), "changes": int((diff & g).sum()), "riichi": int(((pred == 37) & g).sum())}
            for k, g in groups.items()
        }

    result = {START: summary(old)}
    for i in SNAPSHOTS:
        name = f"south{i:02}"
        path = root / "run" / (name + ".onnx")
        assert log["history"][i - 1]["sha256"] == digest(path)
        policy = SouthNet().eval()
        policy.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu"))
        assert all(torch.equal(v, policy.base.state_dict()[k]) for k, v in net.base.state_dict().items())
        assert all(torch.isfinite(t).all() for t in policy.state_dict().values())
        checks = check_exports(policy, runtime(path), original, items)
        assert checks["ort"] == 480 and checks["bypass"] == 320
        changes = policy.adjustment(z, frozen[:, None]).flatten()
        chosen = torch.where(changes > 0, hi, lo)
        expected = scores.clone()
        idx = active.nonzero()[:, 0]
        expected[idx, chosen[idx]] += changes[idx].abs()
        for ix in chunks:
            actual = policy(x[ix].float() / 255, mask[ix])
            torch.testing.assert_close(actual, expected[ix], rtol=1e-5, atol=1e-5)
            assert torch.equal(actual[~active[ix]], scores[ix][~active[ix]])
        result[name] = {**summary(expected.argmax(1)), **checks}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("holdout", type=Path)
    args = p.parse_args()
    print(json.dumps(validate(args.root, args.holdout), indent=2))

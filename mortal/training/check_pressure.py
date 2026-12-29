"""Export, unchanged-action and fixed-state checks for the riichi response policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from evaluate_selfplay import digest
from holdout_joint import measures
from pressure import SNAPSHOTS, START
from train import C, Export, rows
from train_pressure import PressureNet, gate, init


def runtime(path):
    onnx.checker.check_model(str(path))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def check_export(net, session, original):
    rng = torch.Generator().manual_seed(61722)
    checked = 0
    bypass = 0
    for i in range(160):
        obs = torch.rand(1, 780, 34, generator=rng)
        mask = torch.rand(1, 44, generator=rng) > 0.55
        mode = i % 8
        obs[:, [625, 626, 637, 638, 646]] = 0
        if mode != 0:
            obs[:, 625] = 1
        if mode == 2:
            obs[:, 626] = 1
        if mode in (3, 4, 5):
            obs[:, {3: 637, 4: 638, 5: 646}[mode]] = 1
        mask[0, 9] = mask[0, 26] = True
        mask[0, 41] = mode == 6
        mask[0, 43] = i % 3 == 0
        if mode == 7:
            mask.zero_()
            mask[0, 9] = True
        inputs = {"obs": obs.numpy(), "mask": mask.numpy()}
        y = session.run(None, inputs)[0]
        ref = Export(net)(obs, mask).numpy()
        np.testing.assert_allclose(y, ref, atol=1e-4, rtol=1e-4)
        assert mask[0, y.argmax()] and y.argmax() == ref.argmax()
        checked += 1
        if mode not in (1, 2):
            start = original.run(None, inputs)[0]
            np.testing.assert_allclose(y, start, atol=1e-4, rtol=1e-4)
            assert y.argmax() == start.argmax()
            bypass += 1
    return {"ort_tests": checked, "bypass_tests": bypass}


def river_switches(x, mask, old, new):
    """Compare the very same discard decisions, away from changing game histories."""
    a = x[:, C(625), :1] > 0
    b = x[:, C(626), :1] > 0
    direct = (~a | (x[:, C(532)] > 0)) & (~b | (x[:, C(539)] > 0))
    progress = (x[:, C(643)] > 0) | (x[:, C(644)] > 0)
    common = (mask[:, :37].sum(1) >= 2) & (old < 37) & (new < 37)
    common &= (direct & (x[:, C(642)] > 0)).any(1)

    def pick(plane, actions):
        expanded = torch.cat((plane, plane[:, [4, 13, 22]]), dim=1)
        return expanded.gather(1, actions.clamp_max(36)[:, None]).flatten() & common

    before, after = pick(direct, old), pick(direct, new)
    gained, lost = after & ~before, before & ~after
    old_keep, new_keep = pick(progress, old), pick(progress, new)
    zero = x[:, C(630), 0] > 0
    one = x[:, C(631), 0] > 0
    result = {}
    for name, sub in (
        ("ready", zero),
        ("one", one),
        ("far", ~zero & ~one),
        ("both", (a & b).flatten()),
        ("all", common),
    ):
        result[name] = {
            "pairs": int((sub & common).sum()),
            "before": int((sub & before).sum()),
            "after": int((sub & after).sum()),
            "gained": int((sub & gained).sum()),
            "lost": int((sub & lost).sum()),
            "gained_at_cost": int((sub & gained & old_keep & ~new_keep).sum()),
        }
    return result


@torch.no_grad()
def validate(root, data):
    torch.manual_seed(61722)
    torch.set_num_threads(1)
    start = init(root / "pool")
    original = runtime(root / "pool" / (START + ".onnx"))
    log = json.loads((root / "run/train.json").read_text())
    hold = rows(data, range(3))
    y = hold[:, 0].long()
    mask = hold[:, 1:45].bool()
    if len(y) != 47128 or int(mask[:, 41].sum()) != 1151:
        raise ValueError("Need the corrected held-out split")
    x = hold[:, 45:].reshape(len(y), -1, 34)
    active = gate(x, mask).flatten()
    near = (x[:, C(630), 0] > 0) | (x[:, C(631), 0] > 0)
    base = torch.cat([start.base(x[ix].float() / 255, mask[ix]) for ix in torch.arange(len(y)).split(768)])
    previous = base.argmax(1)
    result = {}
    for step in (0, *SNAPSHOTS):
        name = START if not step else f"push{step:02}"
        checks = {}
        pred = previous.clone()
        if step:
            path = root / "run" / (name + ".onnx")
            assert digest(path) == log["history"][step - 1]["sha256"]
            model = PressureNet().eval()
            model.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu"))
            assert all(torch.equal(v, model.base.state_dict()[k]) for k, v in start.base.state_dict().items())
            assert all(torch.isfinite(v).all() for v in model.state_dict().values())
            checks = check_export(model, runtime(path), original)
            for ix in torch.arange(len(y)).split(768):
                v = model(x[ix].float() / 255, mask[ix])
                assert torch.equal(v[~active[ix]], base[ix][~active[ix]])
                pred[ix] = v.argmax(1)
        diff = pred != previous
        assert not (diff & ~active).any() and not (diff & mask[:, 41]).any()
        reports = {}
        for label, subset in (
            ("all_pressure", active),
            ("near", active & near),
            ("far", active & ~near),
            ("double", active & (x[:, C(625), 0] > 0) & (x[:, C(626), 0] > 0)),
        ):
            reports[label] = {
                "rows": int(subset.sum()),
                "changed": int((diff & subset).sum()),
                "matches": int((subset & (pred == y)).sum()),
                "chase": int((subset & (pred == 37)).sum()),
                "pon": int((subset & (pred == 39)).sum()),
            }
        result[name] = {
            **checks,
            **measures(y, mask, pred),
            **reports,
            "river_switches": river_switches(x[active], mask[active], previous[active], pred[active]),
            "outside": int((~active).sum()),
            "outside_changed": int((diff & ~active).sum()),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    print(json.dumps(validate(args.root, args.data), indent=2))

"""Compare equal states and check the restricted sanma correction in ONNX."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from balance import SNAPSHOTS, START, eligible
from check_pressure import runtime
from evaluate_selfplay import digest
from holdout_joint import measures
from train import C, Export, rows
from train_balance import BalanceNet, gate, init, quality
from train_pressure import expand
from train_pressure import gate as pressure_gate


@torch.no_grad()
def exports(net, session, original):
    g = torch.Generator().manual_seed(61723)
    checked = bypass = revised = 0
    wrapper = Export(net)
    for i in range(192):
        obs = torch.rand(1, 780, 34, generator=g)
        mask = torch.zeros(1, 44, dtype=torch.bool)
        mode = i % 12
        obs[:, [625, 626, 630, 631, 637, 638, 646]] = 0
        obs[:, 625 + (i // 12) % 2] = 1
        obs[:, 630 + (i // 12) % 2] = 1
        mask[0, [9, 13, 22, 35, 37]] = True
        obs[:, 642:645, [9, 13, 22]] = 1
        if mode == 2:
            obs[:, [625, 626]] = 1
        elif mode == 3:
            obs[:, [630, 631]] = 0
        elif mode in (4, 5, 6):
            obs[:, {4: 637, 5: 638, 6: 646}[mode]] = 1
        elif mode in (7, 8, 9):
            mask[0, {7: 41, 8: 38, 9: 40}[mode]] = True
        elif mode == 10:
            obs[:, [625, 626]] = 0
        elif mode == 11:
            mask.zero_()
            mask[0, 9] = True
        inputs = {"obs": obs.numpy(), "mask": mask.numpy()}
        y = session.run(None, inputs)[0]
        z = wrapper(obs, mask).numpy()
        np.testing.assert_allclose(y, z, rtol=1e-4, atol=1e-4)
        assert mask[0, y.argmax()] and y.argmax() == z.argmax()
        expected = eligible(obs[0].numpy(), mask[0].numpy())
        assert expected == (mode in (0, 1))
        base = original.run(None, inputs)[0]
        if not expected:
            np.testing.assert_allclose(y, base, rtol=1e-4, atol=1e-4)
            assert y.argmax() == base.argmax()
            bypass += 1
        else:
            revised += int(np.max(np.abs(y - base)) > 1e-4)
        checked += 1
    assert revised > 0
    return {"ort_tests": checked, "bypass_tests": bypass, "revised_scores": revised}


def matched(x, mask, old, new, labels):
    focus = gate(x, mask).flatten()
    pressure = pressure_gate(x, mask).flatten()
    double = (x[:, C(625), 0] > 0) & (x[:, C(626), 0] > 0)
    one = x[:, C(631), 0] > 0
    far = ~one & (x[:, C(630), 0] == 0)
    _, ready, wide, high = quality(x)
    strong = torch.maximum(wide, high)
    can = mask[:, 37] & focus
    keep = expand(torch.maximum(x[:, C(643)], x[:, C(644)])) > 0

    def back(action):
        return (action < 37) & ~keep.gather(1, action.clamp_max(36)[:, None]).flatten()

    before, after = back(old), back(new)
    changed = old != new
    assert not (changed & ~focus).any()
    assert not (focus & one & after & ~before).any()
    assert not (changed & (new == 37) & ~strong.any(1)).any()
    reports = {}
    for name, sub in (
        ("focus", focus),
        ("outside", ~focus),
        ("win", mask[:, 41]),
        ("double", double & pressure),
        ("far", far & pressure),
        ("one", one & focus),
        ("one_no_ready", one & focus & ~ready.any(1)),
        ("one_discards", one & focus & (old < 37) & (new < 37)),
        ("one_back", one & focus & before),
        ("high", can & high.any(1)),
        ("wide", can & wide.any(1)),
        ("both_good", can & (high * wide).any(1)),
        ("strong", can & strong.any(1)),
        ("other", can & ~strong.any(1)),
        ("chase", can),
    ):
        reports[name] = {
            "rows": int(sub.sum()),
            "changed": int((sub & changed).sum()),
            "matches": int((sub & (new == labels)).sum()),
            "chase": int((sub & (new == 37)).sum()),
            "added": int((sub & (new == 37) & changed).sum()),
            "lost": int((sub & (old == 37) & changed).sum()),
            "back": int((sub & after).sum()),
            "restored": int((sub & before & ~after & (new < 37)).sum()),
            "new_back": int((sub & ~before & after).sum()),
        }
    return reports


@torch.no_grad()
def validate(root, data):
    torch.set_num_threads(1)
    torch.manual_seed(61723)
    start = init(root / "pool")
    original = runtime(root / "pool" / (START + ".onnx"))
    log = json.loads((root / "run/train.json").read_text())
    hold = rows(data, range(3))
    y = hold[:, 0].long()
    mask = hold[:, 1:45].bool()
    if len(y) != 47128 or int(mask[:, 41].sum()) != 1151:
        raise ValueError("Expected the corrected held-out split")
    x = hold[:, 45:].reshape(len(y), -1, 34)
    active = gate(x, mask).flatten()
    base = torch.cat([start.base(x[ix].float() / 255, mask[ix]) for ix in torch.arange(len(y)).split(512)])
    previous = base.argmax(1)
    result = {}
    for step in (0, *SNAPSHOTS):
        name = START if not step else f"mix{step:02}"
        checks = {}
        pred = previous.clone()
        if step:
            path = root / "run" / (name + ".onnx")
            assert digest(path) == log["history"][step - 1]["sha256"]
            model = BalanceNet().eval()
            model.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu"))
            assert all(torch.equal(v, model.base.state_dict()[k]) for k, v in start.base.state_dict().items())
            assert all(torch.isfinite(v).all() for v in model.state_dict().values())
            checks = exports(model, runtime(path), original)
            for ix in torch.arange(len(y)).split(512):
                v = model(x[ix].float() / 255, mask[ix])
                assert torch.equal(v[~active[ix]], base[ix][~active[ix]])
                pred[ix] = v.argmax(1)
        result[name] = {
            **checks,
            **measures(y, mask, pred),
            "paired": matched(x.float() / 255, mask, previous, pred, y),
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    print(json.dumps(validate(args.root, args.data), indent=2))

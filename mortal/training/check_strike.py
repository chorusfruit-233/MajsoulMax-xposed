"""Check public gate, frozen parent and equivalence of all three ONNX exports."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_pressure import runtime
from dama_cases import load_state
from dama_rollout import cases
from evaluate_selfplay import digest
from strike import SNAPSHOTS, START, select_epoch
from strike_net import StrikeNet, init
from train import C, Export, rows


def probe(data):
    selected = []
    for state, n in ((True, 32), (False, 128)):
        group = [d for d in data if d["threat"] == state]
        assert len(group) >= n
        selected.extend(group[i] for i in np.linspace(0, len(group) - 1, n, dtype=int))
    return selected


def exports(model, onnx, parent, examples):
    checked = bypass = changes = 0
    net = Export(model)
    for i, d in enumerate(examples):
        obs, legal = load_state(d["prefix"], d["seat"]).encode_obs(5, False)
        for mode in range(3):
            a, m = obs.copy(), legal.copy()
            if mode == 1:
                m[[38, 39, 40, 41, 42, 43][i % 6]] = True
            if mode == 2:
                if i % 6 == 0:
                    a[[625, 626]] = 1.0
                elif i % 6 == 1:
                    a[23] = 0
                    a[23, 28] = 1
                    a[13] = 1
                elif i % 6 == 2:
                    a[638] = 1
                elif i % 6 == 3:
                    a[571, 14] = 1
                elif i % 6 == 4:
                    a[629] = 1
                else:
                    a[646] = 1
            feeds = {"obs": a[None], "mask": m[None]}
            y = onnx.run(None, feeds)[0]
            old = parent.run(None, feeds)[0]
            ref = net(torch.from_numpy(a[None]), torch.from_numpy(m[None])).numpy()
            np.testing.assert_allclose(y, ref, atol=1e-4, rtol=1e-4)
            assert m[y.argmax()] and y.argmax() == ref.argmax()
            if mode:
                np.testing.assert_allclose(y, old, atol=1e-4, rtol=1e-4)
                assert old.argmax() == y.argmax()
                bypass += 1
            else:
                assert old.argmax() == d["lo"] and y.argmax() in (d["lo"], d["hi"])
                changes += int(y.argmax() != old.argmax())
            checked += 1
    return {"ort": checked, "bypass": bypass, "changed": changes}


@torch.no_grad()
def validate(
    root,
    path,
    *,
    make_net=init,
    choose=select_epoch,
    cls=StrikeNet,
    prefix="strike",
    supplemental=None,
    only_promote=False,
):
    torch.set_num_threads(1)
    log = json.loads((root / "run/train.json").read_text())
    assert log["selected"] == f"{prefix}{choose(log['history']):02}"
    net = make_net(root / "pool")
    original = runtime(root / "pool" / (START + ".onnx"))
    examples = probe(cases(root))
    data = rows(path, range(3))
    mask = data[:, 1:45].bool()
    x = data[:, 45:].reshape(len(data), -1, 34)
    assert len(x) == 47128 and mask[:, 41].sum() == 1151
    chunks = torch.arange(len(x)).split(320)
    stored = []
    for ix in chunks:
        obs = x[ix].float() / 255
        y, z, scope, _, hi, _ = net.inputs(obs, mask[ix])
        assert torch.equal(net.base(obs, mask[ix]), y)
        stored.append((y, z, scope[:, 0], hi[:, 0]))
    scores, z, active, hi = [torch.cat(parts) for parts in zip(*stored, strict=True)]
    old = scores.argmax(1)

    def plane(i):
        return x[:, C(i), 0] > 0

    leader = (x[:, C(23), 28] > 0) & plane(13)
    threat = plane(625) | plane(626)
    double = plane(625) & plane(626)
    second = (x[:, C(571)].amax(1) > 0) | (x[:, C(591)].amax(1) > 0)
    assert not ((leader | double | second | plane(629) | plane(646) | mask[:, 38:].any(1)) & active).any()
    t = net.base.base.base.mapping[torch.where(hi == 37, scores[:, :37].argmax(1), hi.clamp_max(36))]
    other = (hi != 37) & (old != 37)
    assert not ((z[:, 17] * 12 < 4.99) & active).any()
    assert not ((z[:, 20] * 30000 < 7999.9) & active).any()
    river = ((x[:, C(532)] > 0) & plane(625)[:, None]) | ((x[:, C(539)] > 0) & plane(626)[:, None])
    safe = river.gather(1, t[:, None]).flatten()
    assert not (active & other & threat & ~safe).any()

    def stats(pred):
        diff = old != pred
        assert not (diff & (~active | (pred != hi))).any()
        assert not (diff & ~mask.gather(1, pred[:, None]).flatten()).any()
        if only_promote:
            assert (pred[diff] == 37).all() and (old[diff] < 37).all()
            assert not (diff & threat & (~safe | plane(13))).any()
        groups = {
            "all": torch.ones_like(active),
            "eligible": active,
            "outside": ~active,
            "south_lead": leader,
            "win": mask[:, 41],
            "north": mask[:, 38],
            "riichi": mask[:, 37],
            "other": mask[:, 38:].any(1),
            "double": double,
            "melds": second,
            "quiet": active & ~threat,
            "threat": active & threat,
            "declare": active & (hi == 37),
            "dama": active & (old == 37),
            "ready": active & other,
            "furiten": plane(629),
            "locked": plane(646) | plane(637),
            "unsafe": other & threat & ~safe,
        }
        return {k: {"n": int(g.sum()), "changes": int((g & diff).sum())} for k, g in groups.items()}

    result = {START: stats(old)}
    jobs = [(f"{prefix}{i:02}", cls, f"{prefix}{i:02}", log["history"][i - 1]["sha256"]) for i in SNAPSHOTS]
    if supplemental:
        jobs.append(supplemental)
    for name, model_type, checkpoint, sha in jobs:
        path = root / "run" / (name + ".onnx")
        assert digest(path) == sha
        model = model_type().eval()
        model.load_state_dict(
            torch.load(root / "run" / (checkpoint + ".pt"), map_location="cpu", weights_only=True)
        )
        assert all(torch.equal(v, model.base.state_dict()[k]) for k, v in net.base.state_dict().items())
        assert all(torch.isfinite(v).all() for v in model.state_dict().values())
        checks = exports(model, runtime(path), original, examples)
        assert checks["ort"] == 480 and checks["bypass"] == 320
        expected = scores.clone()
        idx = active.nonzero()[:, 0]
        expected[idx, hi[idx]] += model.bonus(z[idx]).flatten()
        for ix in chunks:
            actual = model(x[ix].float() / 255, mask[ix])
            torch.testing.assert_close(actual, expected[ix], atol=1e-5, rtol=1e-5)
            assert torch.equal(actual[~active[ix]], scores[ix][~active[ix]])
        result[name] = {**stats(expected.argmax(1)), **checks}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("holdout", type=Path)
    a = p.parse_args()
    print(json.dumps(validate(a.root, a.holdout), indent=2))

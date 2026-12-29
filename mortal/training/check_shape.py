"""Check deployment invariants on the game-disjoint supervised holdout."""

import argparse
import json
from pathlib import Path

import torch
from check_pressure import runtime
from check_strike import exports, probe
from dama_rollout import cases
from evaluate_selfplay import digest
from shape_net import ShapeNet, init
from shape_options import route
from strike import START
from train import C, rows
from train_shape import SNAPSHOTS, select_epoch


@torch.no_grad()
def validate(root, holdout):
    torch.set_num_threads(1)
    log = json.loads((root / "run/train.json").read_text())
    assert log["selected"] == f"shape{select_epoch(log['history']):02}"
    raw = rows(holdout, range(3))
    m = raw[:, 1:45].bool()
    x = raw[:, 45:].reshape(len(raw), -1, 34)
    assert len(x) == 47128 and int(m[:, 41].sum()) == 1151 and int(m[:, 38].sum()) == 4110
    net = init(root / "pool")
    reference = runtime(root / "run" / (START + ".onnx"))
    probes = probe(cases(root))
    stored = []
    chunks = torch.arange(len(x)).split(320)
    for ix in chunks:
        obs = x[ix].float() / 255
        y, z, gate, lo, hi, _ = net.inputs(obs, m[ix])
        assert torch.equal(y.argmax(1, True)[gate], lo[gate])
        assert torch.equal(y, net.base(obs, m[ix]))
        stored.append((y, z, gate[:, 0], hi[:, 0]))
    y, z, active, hi = [torch.cat(parts) for parts in zip(*stored, strict=True)]
    old = y.argmax(1)
    for k in range(len(x)):
        plan = route(x[k].numpy(), m[k].numpy(), y[k].numpy())
        assert (plan is not None) == bool(active[k])
        if plan:
            assert (plan["lo"], plan["hi"]) == (old[k].item(), hi[k].item())
            assert not plan["threat"] or plan["river"]

    def plane(i):
        return x[:, C(i), 0] > 0

    lead = (x[:, C(23), 28] > 0) & plane(13)
    double = plane(625) & plane(626)
    riichi = plane(625) | plane(626)
    melds = (x[:, C(571)].amax(1) > 0) | (x[:, C(591)].amax(1) > 0)
    protected = ~plane(631) | plane(629) | lead | double | melds | plane(637) | plane(646) | m[:, 37:].any(1)
    assert not (active & protected).any()
    assert active.any()
    groups = {
        "all": torch.ones_like(active),
        "eligible": active,
        "outside": ~active,
        "win": m[:, 41],
        "north": m[:, 38],
        "riichi": m[:, 37],
        "meld_action": m[:, 39:41].any(1),
        "south_lead": lead,
        "double": double,
        "threat": active & riichi,
        "furiten": plane(629),
        "locked": plane(637) | plane(646),
        "melds": melds,
    }
    out = {}
    for step in SNAPSHOTS:
        name = f"shape{step:02}"
        path = root / "run" / (name + ".onnx")
        assert digest(path) == log["history"][step - 1]["sha256"]
        candidate = ShapeNet().eval()
        candidate.load_state_dict(torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True))
        assert all(torch.equal(v, candidate.base.state_dict()[k]) for k, v in net.base.state_dict().items())
        result = exports(candidate, runtime(path), reference, probes)
        expected = y.clone()
        indices = torch.where(active)[0]
        expected[indices, hi[indices]] += candidate.bonus(z[indices])[:, 0]
        for ix in chunks:
            q = candidate(x[ix].float() / 255, m[ix])
            torch.testing.assert_close(q, expected[ix], rtol=1e-5, atol=1e-5)
            assert torch.equal(q[~active[ix]], y[ix][~active[ix]])
        predicted = expected.argmax(1)
        changed = predicted != old
        assert not (changed & (~active | (predicted != hi))).any()
        assert bool(m.gather(1, predicted[:, None]).all())
        stats = {k: {"n": int(g.sum()), "changes": int((g & changed).sum())} for k, g in groups.items()}
        out[name] = {"tools": result, "holdout": stats}
        print(name, result, stats["all"], "outside", stats["outside"], flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("holdout", type=Path)
    opts = p.parse_args()
    result = validate(opts.root, opts.holdout)
    (opts.root / "holdout.json").write_text(json.dumps(result, indent=2) + "\n")

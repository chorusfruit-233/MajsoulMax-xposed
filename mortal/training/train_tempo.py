"""Train a paired hand-outcome model while keeping every south08 tensor fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_selfplay import ORIGINAL_SHA, digest
from tempo import FIXED, SNAPSHOTS, SOURCE, SPLIT, STOP, select_epoch
from tempo_net import init
from tempo_rollout import SCENARIOS, check
from train import export_onnx

SEED = 271227
BATCH = 96
SCALE = 36.0


@torch.no_grad()
def inputs(net, root, items):
    x = torch.from_numpy(np.load(root / "cases.npy", allow_pickle=False))
    mask = torch.zeros(len(x), 44, dtype=torch.bool)
    for j, d in enumerate(items):
        mask[j, d["mask"]] = True
    parts = []
    for ix in torch.arange(len(x)).split(192):
        y, z, gate, lo, hi, gap = net.inputs(x[ix].float() / 255, mask[ix])
        assert torch.equal(y.argmax(1, True), lo)
        parts.append((z, gate, lo, hi, gap))
    z, gate, lo, hi, gap = [torch.cat(t) for t in zip(*parts, strict=True)]
    assert bool(gate.all())
    np.testing.assert_array_equal(torch.cat([lo, hi], 1).numpy(), [[d["lo"], d["hi"]] for d in items])
    np.testing.assert_array_equal(z[:, :3].numpy(), [[d["threat"], d["south"], d["leader"]] for d in items])
    np.testing.assert_array_equal(
        z[:, 14:17].numpy(), [[d["old_ready"], d["plan"] == "ready", d["recover"]] for d in items]
    )
    np.testing.assert_allclose(gap[:, 0].numpy(), [d["margin"] for d in items], rtol=1e-5, atol=3e-4)
    return z, lo[:, 0], hi[:, 0], gap[:, 0]


def targets(rows, y):
    # Rank is measured at the settlement of this hand, before carrying
    # any uncollected sticks into the next hand. No match outcome is assumed.
    seats = np.array([d["seat"] for d in rows])
    scores = y[..., :3]
    own = np.take_along_axis(scores, seats[:, None, None, None], -1)[..., 0]
    equal = (scores == own[..., None]) & (np.arange(3) < seats[:, None, None, None])
    rank = 1 + (scores > own[..., None]).sum(-1) + equal.sum(-1)
    values = {"wins": y[..., 4], "deal": y[..., 5], "points": own, "rank_gain": -rank}
    diffs = {k: v[:, :, 1] - v[:, :, 0] for k, v in values.items()}
    z = np.stack([diffs["wins"], diffs["deal"], diffs["points"] / 10000, diffs["rank_gain"]], 2)
    return torch.tensor(z.mean(1), dtype=torch.float32), diffs


def stats(part, changed, diffs):
    hits = part & changed
    out = {"n": int(part.sum()), "changed": int(hits.sum()), "pairs": int(hits.sum()) * SCENARIOS}
    out.update({k: int(v[hits].sum()) for k, v in diffs.items()})
    return out


def run(
    root,
    *,
    name="tempo",
    seed=SEED,
    make_net=init,
    labels=targets,
    choose=select_epoch,
    weights=(1.0, 1.0, 0.35, 0.35),
):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = make_net(root / "pool")
    out = root / "run"
    out.mkdir(exist_ok=True, parents=True)
    rows, ids, y = check(root)
    assert all(SOURCE <= d["seed"] < STOP for d in rows)
    z, lo, hi, gap = [v[ids] for v in inputs(net, root, rows)]
    records = [rows[i] for i in ids]
    train = np.array([d["seed"] < SPLIT for d in records])
    goal, diffs = labels(records, y)
    saved = {k: v.clone() for k, v in net.base.state_dict().items()}
    net.mu.copy_(z[train].mean(0))
    net.sd.copy_(z[train].std(0).clamp_min(0.07))
    net.scale.fill_(SCALE)
    optimizer = torch.optim.AdamW(net.head.parameters(), lr=0.007, weight_decay=0.06)
    train_ix = torch.from_numpy(np.flatnonzero(train))
    w = 1 + 1.5 * z[:, 0] + 0.3 * z[:, 15]
    w = w / w[train].mean()
    log = {
        "seed": seed,
        "batch": BATCH,
        "scale": SCALE,
        "split": SPLIT,
        "scenarios": SCENARIOS,
        "public": len(rows),
        "positions": len(ids),
        "threats": int(z[:, 0].sum()),
        "fixed": {**FIXED, "baseline": ORIGINAL_SHA},
        "inputs": {
            k: digest(root / k) for k in ("cases.npy", "cases.json.gz", "historical.npy", "branches.npz")
        },
        "head_parameters": sum(p.numel() for p in net.head.parameters()),
        "mean_targets": goal[train].mean(0).tolist(),
        "history": [],
    }
    for step in range(1, SNAPSHOTS[-1] + 1):
        lr = (0.007, 0.0035, 0.00175)[(step - 1) // 4]
        optimizer.param_groups[0]["lr"] = lr
        for ix in train_ix[torch.randperm(len(train_ix))].split(BATCH):
            pred = net.predict(z[ix])
            loss = (
                ((pred - goal[ix]).square() + 0.30 * pred.square()) * torch.tensor(weights) * w[ix, None]
            ).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.head.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            margin = gap + net.bonus(z)[:, 0]
            changed = ((margin > 0) | ((margin == 0) & (hi < lo))).numpy()
            row = {
                "step": step,
                "lr": lr,
                "loss": float((net.predict(z[train]) - goal[train]).square().mean()),
                "train": stats(train, changed, diffs),
                "dev": stats(~train, changed, diffs),
            }
        if step in SNAPSHOTS:
            path = out / f"{name}{step:02}.onnx"
            with torch.random.fork_rng(devices=[]):
                export_onnx(net, path)
            torch.save(net.state_dict(), path.with_suffix(".pt"))
            row["sha256"] = digest(path)
        log["history"].append(row)
        print("step", step, "dev", row["dev"], flush=True)
    assert all(torch.equal(v, net.base.state_dict()[k]) for k, v in saved.items())
    log["selected"] = f"{name}{choose(log['history']):02}"
    torch.save(
        {"model": net.state_dict(), "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state()},
        out / "current.pt",
    )
    tmp = out / "train.tmp"
    tmp.write_text(json.dumps(log, indent=2) + "\n")
    tmp.replace(out / "train.json")
    print("selected", log["selected"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root.resolve())

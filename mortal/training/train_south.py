"""Fit the marginal placement effect of a single action on a shared wall."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dama_rollout import cases
from evaluate_selfplay import ORIGINAL_SHA, digest
from guard import FIXED
from south_cases import SNAPSHOTS, SOURCE, SPLIT, STOP, rank_candidates
from south_net import init
from south_rollout import check
from train import export_onnx

SEED = 271226
BATCH = 128
SCALE = 15.0


@torch.no_grad()
def public_inputs(net, root, items):
    x = torch.from_numpy(np.load(root / "cases.npy", allow_pickle=False))
    mask = torch.zeros(len(x), 44, dtype=torch.bool)
    for i, d in enumerate(items):
        mask[i, d["mask"]] = True
    parts = []
    for ix in torch.arange(len(x)).split(192):
        y, z, g, lo, hi, after, margin, frozen = net.inputs(x[ix].float() / 255, mask[ix])
        parts.append((z, g, lo, hi, after, margin, frozen, y.argmax(1, True)))
    z, g, lo, hi, after, margin, frozen, old = [torch.cat(t) for t in zip(*parts, strict=True)]
    np.testing.assert_array_equal(g.flatten().numpy(), np.ones(len(items), bool))
    np.testing.assert_array_equal(
        torch.cat((lo, hi, after, old), 1).numpy(),
        [[d[k] for k in ("lo", "hi", "after", "old")] for d in items],
    )
    np.testing.assert_array_equal(z[:, 0].numpy(), [d["leader"] for d in items])
    np.testing.assert_array_equal(z[:, 20].numpy() * 8, [min(12, d["copies"]) for d in items])
    np.testing.assert_allclose(margin[:, 0].numpy(), [d["margin"] for d in items], atol=3e-4, rtol=1e-5)
    return z, margin[:, 0], frozen


def targets(records, results):
    seats = np.array([e["seat"] for e in records])
    scores = results[:, :, :3]
    points = scores[np.arange(len(seats)), :, seats]
    rank = (
        1
        + (scores > points[:, :, None]).sum(2)
        + ((scores == points[:, :, None]) & (np.arange(3)[None, None, :] < seats[:, None, None])).sum(2)
    )
    first = (rank == 1).astype(int)
    last = (rank == 3).astype(int)
    won = results[:, :, 6]
    deal = results[:, :, 7]
    metrics = {
        k: np.diff(v, axis=1)[:, 0]
        for k, v in {"first": first, "last": last, "points": points, "win": won, "deal": deal}.items()
    }
    target = np.stack(
        [
            metrics["first"],
            metrics["last"],
            np.clip(metrics["points"] / 10000, -3, 3),
            metrics["win"] - metrics["deal"],
        ],
        1,
    )
    return torch.tensor(target, dtype=torch.float32), metrics


def stats(part, old, new, metrics, records):
    change = (new.astype(int) - old.astype(int)) * part
    ret = {
        "n": int(part.sum()),
        "changes": int(abs(change).sum()),
        "pushes": int((change > 0).sum()),
        "passes": int((change < 0).sum()),
    }
    for k, v in metrics.items():
        ret[k + "_net"] = int((change * v).sum())
    leader = np.array([d["leader"] for d in records])
    ret["kept_net"] = int((change * metrics["first"] * leader).sum())
    ret["comeback_net"] = ret["first_net"] - ret["kept_net"]
    return ret


def train(root):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = init(root / "pool")
    out = root / "run"
    out.mkdir(parents=True, exist_ok=True)
    items = cases(root)
    historical = np.load(root / "historical.npy", allow_pickle=False)
    with np.load(root / "branches.npz", allow_pickle=False) as f:
        ids, results = f["ids"], f["results"]
    check(items, ids, results, historical)
    assert all(SOURCE <= e["seed"] < STOP for e in items)
    z, margin, frozen = [t[ids] for t in public_inputs(net, root, items)]
    records = [items[j] for j in ids]
    tr = np.array([e["seed"] < SPLIT for e in records])
    old = np.array([e["old"] == e["hi"] for e in records])
    target, metrics = targets(records, results)
    before = {k: v.clone() for k, v in net.base.state_dict().items()}
    net.mu.copy_(z[tr].mean(0))
    net.sd.copy_(z[tr].std(0).clamp_min(0.10))
    net.scale.fill_(SCALE)
    # Score-aware examples near the end of South are especially consequential.
    weight = 1 + 0.45 * z[:, 4] + 0.25 * (z[:, 1].abs() < 0.8).float()
    weight = weight / weight[tr].mean()
    optim = torch.optim.AdamW(net.head.parameters(), lr=0.006, weight_decay=0.08)
    training = torch.from_numpy(np.flatnonzero(tr))
    log = {
        "seed": SEED,
        "split": SPLIT,
        "batch": BATCH,
        "action_scale": SCALE,
        "fixed": {**FIXED, "baseline": ORIGINAL_SHA},
        "history": [],
        "inputs": {
            k: digest(root / k) for k in ("cases.npy", "cases.json.gz", "branches.npz", "historical.npy")
        },
        "public": len(items),
        "positions": len(ids),
        "reproduced": len(ids),
        "frozen": int(frozen.sum()),
        "target_mean": target[tr].mean(0).tolist(),
        "head_parameters": sum(p.numel() for p in net.head.parameters()),
    }
    for step in range(1, SNAPSHOTS[-1] + 1):
        lr = (0.006, 0.003, 0.0015)[(step - 1) // 4]
        optim.param_groups[0]["lr"] = lr
        for ix in training[torch.randperm(len(training))].split(BATCH):
            pred = net.predict(z[ix])
            errors = (pred - target[ix]).square()
            loss = (
                (errors + 0.25 * pred.square()) * torch.tensor([1.0, 0.65, 0.10, 0.16]) * weight[ix, None]
            ).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.head.parameters(), 1, error_if_nonfinite=True)
            optim.step()
        with torch.no_grad():
            gap = (margin + net.adjustment(z, frozen)[:, 0]).numpy()
            new = (gap > 0) | ((gap == 0) & np.array([d["hi"] < d["lo"] for d in records]))
            assert not ((old != new) & frozen[:, 0].numpy()).any()
            row = {"step": step, "lr": lr, "loss": float((net.predict(z[tr]) - target[tr]).square().mean())}
            for part, key in ((tr, "train"), (~tr, "dev")):
                row[key] = stats(part, old, new, metrics, records)
        if step in SNAPSHOTS:
            path = out / f"south{step:02}.onnx"
            with torch.random.fork_rng(devices=[]):
                export_onnx(net, path)
            torch.save(net.state_dict(), path.with_suffix(".pt"))
            row["sha256"] = digest(path)
        log["history"].append(row)
        print("step", step, "dev", row["dev"], flush=True)
    assert all(torch.equal(v, net.base.state_dict()[k]) for k, v in before.items())
    log["selected"] = f"south{rank_candidates(log['history']):02}"
    torch.save(
        {"model": net.state_dict(), "optimizer": optim.state_dict(), "rng": torch.get_rng_state()},
        out / "current.pt",
    )
    tmp = out / "train.tmp"
    tmp.write_text(json.dumps(log, indent=2) + "\n")
    tmp.replace(out / "train.json")
    print("selected", log["selected"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    train(p.parse_args().root.resolve())

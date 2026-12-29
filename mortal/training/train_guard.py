"""Learn paired return, deal-in cost and downside of committing to a narrow wait."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dama_reconcile import check
from dama_rollout import cases
from evaluate_selfplay import ORIGINAL_SHA, digest
from guard import FIXED, SNAPSHOTS, SPLIT, rank_candidates, selected
from guard_net import GuardNet, init
from guard_rollout import SCENARIOS
from train import export_onnx
from train_dama import utility, weights

SEED = 271225
BATCH = 64
SCALE = 9.0


@torch.no_grad()
def public_inputs(net, root, items, ids):
    x = torch.from_numpy(np.load(root / "cases.npy", allow_pickle=False)).float() / 255
    mask = torch.zeros(len(x), 44, dtype=torch.bool)
    for j, d in enumerate(items):
        mask[j, d["mask"]] = True
    batches = []
    for ix in torch.arange(len(x)).split(256):
        y, z, g, q, r, high, _ = net.inputs(x[ix], mask[ix])
        assert torch.equal(y, net.base(x[ix], mask[ix]))
        margin = y[:, 37:38] - y[:, :37].amax(1, True)
        batches.append((z, g, q, r, margin, high))
    z, g, q, r, margin, high = [torch.cat(t) for t in zip(*batches, strict=True)]
    np.testing.assert_array_equal(g.flatten().nonzero().flatten().numpy(), ids)
    np.testing.assert_array_equal(
        high.flatten().numpy(), [d["high"] and d["after"] == d["discard"] and d["copies"] >= 1 for d in items]
    )
    np.testing.assert_array_equal(torch.cat([q, r], 1).numpy(), [[d["discard"], d["after"]] for d in items])
    np.testing.assert_array_equal(z[:, -1].numpy(), [d["risk"] for d in items])
    np.testing.assert_allclose(margin.flatten().numpy(), [d["gap"] for d in items], atol=3e-4, rtol=1e-5)
    return z[ids], margin[ids, 0]


def load(net, root):
    check(root, choose=selected)
    items = cases(root)
    with np.load(root / "branches.npz", allow_pickle=False) as f:
        ids, outcomes = f["ids"], f["results"]
    np.testing.assert_array_equal(ids, selected(items))
    part = [items[j] for j in ids]
    train = np.array([e["seed"] < SPLIT for e in part])
    if train.sum() != 586 or (~train).sum() != 205:
        raise ValueError("Unexpected guard partitions")
    z, gap = public_inputs(net, root, items, ids)
    return z, gap, part, outcomes, train


def supervision(y, records):
    u, pts, first, last = utility(y, records, scenarios=SCENARIOS)
    # More weight for climbing to first. Declaring and passing start with
    # the same tile, so an immediate ron cancels out of the paired target.
    adjusted = u + 1.2 * first
    delta = adjusted[:, :, 1] - adjusted[:, :, 0]
    extra = y[:, :, 1, 5] - y[:, :, 0, 5]
    downside = np.maximum(-delta, 0)
    target = np.stack((delta.mean(1), 3 * extra.mean(1), 2 * downside.mean(1)), axis=1)
    return torch.tensor(target, dtype=torch.float32), [pts, y[..., 4], y[..., 5], first, last, adjusted]


def summary(subset, old, new, z, w, edge, measures):
    a = new.astype(int) - old.astype(int)
    assert not (a > 0).any()
    risky = z[:, -1].numpy() > 0
    result = {
        "n": int(subset.sum()),
        "original_chase": int(old[subset].sum()),
        "new_chase": int(new[subset].sum()),
        "skip": int(-a[subset].sum()),
        "risk": int((risky & subset).sum()),
        "risk_old": int(old[risky & subset].sum()),
        "risk_new": int(new[risky & subset].sum()),
        "gain": float(np.average((edge * a)[subset], weights=w[subset])),
    }
    for k, values in zip(
        ("point_delta", "win_delta", "deal_delta", "first_proxy_delta", "last_proxy_delta", "utility_delta"),
        measures,
        strict=True,
    ):
        relative = (values[:, :, 1] - values[:, :, 0]).mean(1) * a
        result[k] = float(np.average(relative[subset], weights=w[subset]))
    return result


def run(root):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = init(root / "pool")
    out = root / "run"
    out.mkdir(parents=True, exist_ok=True)
    z, gap, records, y, tr = load(net, root)
    target, measures = supervision(y, records)
    original = gap.numpy() > 0
    np.testing.assert_array_equal(original, [d["reach"] for d in records])
    before = {k: v.clone() for k, v in net.base.state_dict().items()}
    w = weights(records)
    # Emphasize actual commitments. Repeated passes share one hand weight.
    weight = w * (1 + 2.0 * original + 0.5 * z[:, -1].numpy())
    weight = torch.tensor(weight / weight[tr].mean(), dtype=torch.float32)
    net.mu.copy_(z[tr].mean(0))
    net.sd.copy_(z[tr].std(0).clamp_min(0.08))
    net.scale.fill_(SCALE)
    optimizer = torch.optim.AdamW(net.head.parameters(), lr=0.009, weight_decay=0.04)
    training = torch.from_numpy(np.flatnonzero(tr))
    truth = GuardNet.advantage(z, target).flatten().numpy()
    log = {
        "seed": SEED,
        "split": SPLIT,
        "batch": BATCH,
        "scenarios": SCENARIOS,
        "action_scale": SCALE,
        "fixed": {**FIXED, "baseline": ORIGINAL_SHA},
        "history": [],
        "inputs": {
            k: digest(root / k) for k in ("cases.npy", "cases.json.gz", "branches.npz", "historical.npy")
        },
        "mean_targets": target[tr].mean(0).tolist(),
    }
    for step in range(1, SNAPSHOTS[-1] + 1):
        lr = (0.009, 0.0045, 0.00225)[(step - 1) // 4]
        optimizer.param_groups[0]["lr"] = lr
        for ix in training[torch.randperm(len(training))].split(BATCH):
            pred = net.predict(z[ix])
            errors = torch.nn.functional.smooth_l1_loss(pred, target[ix], reduction="none", beta=0.45)
            loss = ((errors + 0.04 * pred.square()).mean(1) * weight[ix]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.head.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            new = (gap - net.penalty(z).flatten() > 0).numpy()
            row = {"step": step, "lr": lr, "loss": float((net.predict(z[tr]) - target[tr]).square().mean())}
            for subset, key in ((tr, "train"), (~tr, "dev")):
                row[key] = summary(subset, original, new, z, w, truth, measures)
        if step in SNAPSHOTS:
            path = out / f"guard{step:02}.onnx"
            with torch.random.fork_rng(devices=[]):
                export_onnx(net, path)
            torch.save(net.state_dict(), path.with_suffix(".pt"))
            row["sha256"] = digest(path)
        log["history"].append(row)
        print(
            "epoch",
            step,
            "skips",
            row["train"]["skip"],
            row["dev"]["skip"],
            "dev",
            round(row["dev"]["gain"], 6),
            flush=True,
        )
    assert all(torch.equal(v, net.base.state_dict()[k]) for k, v in before.items())
    log["selected"] = f"guard{rank_candidates(log['history']):02}"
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

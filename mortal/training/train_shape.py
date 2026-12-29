"""Learn a conservative discard correction from matched single-hand and full-game outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from evaluate_selfplay import ORIGINAL_SHA, digest
from shape_equity import estimate
from shape_mobile import export, verify
from shape_net import HIDDEN, MEMBERS, TARGETS, head, init
from shape_options import MAX_GAP, SPLIT
from shape_rollout import SCENARIOS, check
from strike import FIXED
from train import export_onnx
from train_strike import targets

SEED = 311227
BATCH = 96
SCALE = 32.0
SNAPSHOTS = (4, 8, 12, 16)


@torch.no_grad()
def inputs(net, root, rows):
    x = torch.from_numpy(np.load(root / "cases.npy", allow_pickle=False))
    mask = torch.zeros(len(rows), 44, dtype=torch.bool)
    for i, d in enumerate(rows):
        mask[i, d["mask"]] = True
    saved = []
    for ix in torch.arange(len(rows)).split(256):
        y, z, gate, lo, hi, gap = net.inputs(x[ix].float() / 255, mask[ix])
        assert bool(gate.all())
        assert torch.equal(lo, y.argmax(1, True))
        saved.append((z, lo, hi, gap))
    z, lo, hi, gap = [torch.cat(v) for v in zip(*saved, strict=True)]
    np.testing.assert_array_equal(torch.cat([lo, hi], 1).numpy(), [[d["lo"], d["hi"]] for d in rows])
    np.testing.assert_array_equal(z[:, :3].numpy(), [[d["threat"], d["south"], d["leader"]] for d in rows])
    np.testing.assert_array_equal(
        z[:, 12:14].numpy(), [[d["recover"], d["plan"] == "reach_tenpai"] for d in rows]
    )
    np.testing.assert_allclose(gap[:, 0].numpy(), [d["margin"] for d in rows], rtol=1e-5, atol=3e-4)
    assert (gap >= -MAX_GAP).all()
    for i, name in enumerate(("copies", "ten", "prob", "ev")):
        v = z[:, 16 + 2 * i : 18 + 2 * i].cumsum(1)
        np.testing.assert_array_equal((v * (12 if i == 0 else 255)).round().numpy(), [d[name] for d in rows])
    return z, lo[:, 0], hi[:, 0], gap[:, 0]


def labels(root, rows, hands, matches):
    goals, diffs = targets(rows, hands, matches)
    equity = estimate(root, rows, hands, matches)
    effects = equity[:, :, 1] - equity[:, :, 0]
    # One exact match pair is noisy. Pool it with the expected ranks on the
    # alternate walls, retaining exact terminal outcomes in both components.
    goals[:, 5:7] = 0.2 * goals[:, 5:7] + 0.8 * effects.mean(1)
    diffs["expected_first"] = effects[:, :, 0].numpy()
    diffs["expected_last"] = effects[:, :, 1].numpy()
    ready, live, copies = np.moveaxis(hands[..., 10:13], -1, 0)
    extra = {"ready": ready > 0, "live": live > 0, "wide": copies >= 5, "early": (live > 0) & (live <= 4)}
    for key, v in extra.items():
        diffs[key] = v[:, :, 1].astype(np.int32) - v[:, :, 0].astype(np.int32)
    rest = np.stack([diffs[k].mean(1) for k in extra], 1)
    return torch.cat([goals, torch.from_numpy(rest).float()], 1), diffs


def stats(part, changed, diffs):
    hits = part & changed
    n = int(hits.sum())
    row = {"n": int(part.sum()), "changed": n, "pairs": diffs["wins"].shape[1] * n}
    for k, v in diffs.items():
        total = v[hits].sum(dtype=np.float64)
        row[k] = round(float(total), 6) if k.startswith("expected_") else int(total)
    return row


def priority(v):
    # Prefer actual wins with defense intact. Exact match outcomes are on
    # one wall per state, so use a blend with the disjoint placement model.
    first = 0.2 * SCENARIOS * v["first"] + 0.8 * v["expected_first"]
    last = 0.2 * SCENARIOS * v["last"] + 0.8 * v["expected_last"]
    guard = v["deal"] <= 0 and v["heavy"] <= 0
    gain = (
        v["wins"]
        - 1.5 * v["deal"]
        - 0.8 * v["heavy"]
        + 0.45 * v["points"] / 10000
        + 0.22 * v["rank_gain"]
        + 1.2 * first
        - 0.8 * last
        + 0.12 * v["live"]
        + 0.10 * v["wide"]
        + 0.06 * v["early"]
    )
    return guard, v["wins"] > 0 and first > 0, gain


def select_epoch(history):
    rows = [r for r in history if r["step"] in SNAPSHOTS]
    if [r["step"] for r in rows] != list(SNAPSHOTS):
        raise ValueError("Incomplete shape study")
    return max(rows, key=lambda r: (*priority(r["dev"]), -r["step"]))["step"]


@torch.no_grad()
def fuse(dest, heads):
    # Concatenation evaluates the four leave-one-fold-out networks with
    # two matrix multiplies. There is still only one ONNX session.
    dest[0].weight.copy_(torch.cat([v[0].weight for v in heads]))
    dest[0].bias.copy_(torch.cat([v[0].bias for v in heads]))
    dest[2].weight.copy_(torch.cat([v[2].weight for v in heads], 1) / len(heads))
    dest[2].bias.copy_(torch.stack([v[2].bias for v in heads]).mean(0))


def fit(net, z, lo, hi, gap, rows, goal, diffs, save):
    train = np.array([r["seed"] < SPLIT for r in rows])
    fold = np.array([r["seed"] % MEMBERS for r in rows])
    net.mu.copy_(z[train].mean(0))
    net.sd.copy_(z[train].std(0).clamp_min(0.025))
    net.scale.fill_(SCALE)
    x = ((z - net.mu) / net.sd).clamp(-3, 3)
    heads = [head(HIDDEN, z.shape[1]) for _ in range(MEMBERS)]
    opts = [torch.optim.AdamW(h.parameters(), lr=0.006, weight_decay=0.06) for h in heads]
    weights = torch.tensor([1.0, 1.0, 0.50, 0.40, 0.75, 0.65, 0.45, 0.35, 0.50, 0.45, 0.35])
    assert goal.shape == (len(rows), len(TARGETS)) and torch.isfinite(goal).all()
    log = []
    for step in range(1, SNAPSHOTS[-1] + 1):
        lr = (0.006, 0.003, 0.0015, 0.00075)[(step - 1) // 4]
        for i, (h, opt) in enumerate(zip(heads, opts, strict=True)):
            opt.param_groups[0]["lr"] = lr
            ids = torch.from_numpy(np.flatnonzero(train & (fold != i)))
            for ix in ids[torch.randperm(len(ids))].split(BATCH):
                pred = h(x[ix])
                loss = (((pred - goal[ix]).square() + 0.28 * pred.square()) * weights).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(h.parameters(), 1, error_if_nonfinite=True)
                opt.step()
        fuse(net.head, heads)
        with torch.no_grad():
            pred = net.predict(z)
            torch.testing.assert_close(pred, torch.stack([h(x) for h in heads]).mean(0), atol=1e-6, rtol=1e-5)
            margin = gap + net.bonus(z)[:, 0]
            changed = ((margin > 0) | ((margin == 0) & (hi < lo))).numpy()
            row = {
                "step": step,
                "lr": lr,
                "loss": float((pred[train] - goal[train]).square().mean()),
                "dev_loss": float((pred[~train] - goal[~train]).square().mean()),
                "train": stats(train, changed, diffs),
                "dev": stats(~train, changed, diffs),
            }
        if step in SNAPSHOTS:
            row.update(save(step, net, changed))
        log.append(row)
        print("step", step, "dev", row["dev"], flush=True)
    return log


def train(root):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = init(root / "pool")
    out = root / "run"
    out.mkdir(parents=True, exist_ok=True)
    data, ids, hands, matches = check(root)
    rows = [data[i] for i in ids]
    z, lo, hi, gap = [t[ids] for t in inputs(net, root, data)]
    train = np.array([r["seed"] < SPLIT for r in rows])
    goal, diffs = labels(root, rows, hands, matches)
    saved = {k: v.clone() for k, v in net.base.state_dict().items()}

    def save(step, model, changed):
        path = out / f"shape{step:02}.onnx"
        dense = path.with_suffix(".dense.onnx")
        with torch.random.fork_rng(devices=[]):
            export_onnx(model, dense)
            export(model, path)
            verify(dense, path)
        torch.save(model.state_dict(), path.with_suffix(".pt"))
        plans = np.array([d["plan"] for d in rows])
        return {
            "sha256": digest(path),
            "dense": digest(dense),
            "groups": {k: stats(~train & (plans == k), changed, diffs) for k in sorted(set(plans))},
        }

    log = {
        "seed": SEED,
        "batch": BATCH,
        "scale": SCALE,
        "split": SPLIT,
        "scenarios": SCENARIOS,
        "public": len(data),
        "positions": len(rows),
        "train": int(train.sum()),
        "dev": int((~train).sum()),
        "fixed": {**FIXED, "baseline": ORIGINAL_SHA},
        "members": MEMBERS,
        "inputs": {
            k: digest(root / k)
            for k in (
                "cases.npy",
                "cases.json.gz",
                "historical.npy",
                "shape.npz",
                "matches.npz",
                "standings.npz",
            )
        },
        "head_parameters": sum(p.numel() for p in net.head.parameters()),
        "targets": list(TARGETS),
        "mean": goal[train].mean(0).tolist(),
        "dev_always_alternative": stats(~train, ~train, diffs),
    }
    log["history"] = fit(net, z, lo, hi, gap, rows, goal, diffs, save)
    assert all(torch.equal(v, net.base.state_dict()[k]) for k, v in saved.items())
    log["selected"] = f"shape{select_epoch(log['history']):02}"
    temp = out / "train.tmp"
    temp.write_text(json.dumps(log, indent=2) + "\n")
    temp.replace(out / "train.json")
    print("selected", log["selected"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    train(p.parse_args().root.resolve())

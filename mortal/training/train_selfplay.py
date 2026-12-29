"""Fine-tune the corrected joint policy with synchronous on-policy self-play PPO."""

import argparse
import copy
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from selfplay import TRAIN_FIRST, collect
from torch import nn
from train import C, Policy, export_onnx, warm_start

JOINT = "242126858aa83797a8b2aac3800dddd67e2a2ef783df32da6799769f58492661"
UPDATES = 32
WORKERS = 4
SIZE = 16
BATCH = 1024
PASSES = 3
SEED = 261219


class PlayerNet(Policy):
    """Start at exactly the joint logits. Learn linear adjustments alongside the full network."""

    def __init__(self):
        super().__init__()
        self.residual = nn.Parameter(torch.zeros(16))

    def forward(self, x, mask):
        scores = super().forward(x, mask)
        w = self.residual
        a, b = x[:, C(625), :1], x[:, C(626), :1]
        threat = torch.maximum(a, b)
        safe = a * x[:, C(532)] + b * x[:, C(539)]
        far = 1 - x[:, C(630), :1] - x[:, C(631), :1]
        ev = x[:, C(763)]
        win = x[:, C(746)]
        keep = x[:, C(643)]
        # Candidate-specific values from the public v5 encoder.
        d = (
            w[0] * ev
            + w[1] * win
            + w[2] * keep
            + w[3] * safe
            + w[4] * safe * far
            + w[5] * threat * ev
            + w[6] * x[:, C(609)]
            + w[7] * x[:, C(644)]
        )
        # Plain and red versions get the same adjustment.
        tiles = torch.cat([d, d[:, :1], d[:, 13:14], d[:, 22:23]], 1)
        zero = torch.zeros_like(a)
        reach = w[8] + w[9] * threat + w[10] * x[:, C(658), :1]
        pon = 2 * w[11] + w[12] * threat + w[13] * far
        special = torch.cat([reach, zero + w[14], pon, zero + w[15], zero, zero, zero], 1)
        return (scores + torch.cat([tiles, special], 1)).masked_fill(~mask, -1e8)


def init(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != JOINT:
        raise ValueError("Expected the corrected joint checkpoint")
    base = Policy()
    warm_start(base, path)
    net = PlayerNet()
    net.load_state_dict({**base.state_dict(), "residual": torch.zeros(16)})
    return net


def read_batches(files):
    parts = []
    for f in files:
        with np.load(f, allow_pickle=False) as batch:
            parts.append(
                [torch.from_numpy(batch[k]) for k in ("obs", "mask", "action", "logp", "temp", "returns")]
            )
    boundary = sum(len(p[0]) for p in parts[: len(parts) // 2])
    data = [torch.cat(t) for t in zip(*parts, strict=True)]
    x, mask, action, lp, t, r = data
    if (
        not mask.gather(1, action[:, None]).all()
        or not (mask.sum(1) >= 2).all()
        or not torch.isfinite(lp).all()
    ):
        raise ValueError("Invalid rollout")
    return x, mask, action, lp, t.float()[:, None], r.float(), boundary


def advantages(x, mask, returns, boundary):
    # A cross-fitted ridge value baseline. The two halves contain disjoint
    # games, including all seats and dealer repeats for each game.
    columns = [
        7,
        9,
        11,
        13,
        19,
        21,
        22,
        25,
        517,
        518,
        622,
        623,
        628,
        629,
        630,
        631,
        632,
        633,
        634,
        637,
        657,
        658,
        729,
        746,
        763,
    ]
    z = x[:, [C(i) for i in columns]].float().amax(2) / 255
    z = torch.cat([torch.ones(len(z), 1), z, z.square(), mask[:, 37:].float()], 1)
    values = torch.empty_like(returns)
    left, right = slice(None, boundary), slice(boundary, None)
    for train, test in ((left, right), (right, left)):
        a = z[train]
        coef = torch.linalg.solve(a.T @ a + 3 * torch.eye(a.shape[1]), a.T @ returns[train])
        values[test] = z[test] @ coef
    adv = returns - values
    return (adv / adv.std().clamp_min(0.1)).clamp(-4, 4)


def pon_targets(teacher, x, mask, temp, anchor):
    """Only condition on positions with legal pon and no legal win."""
    prior = anchor.clone()
    allowed = mask[:, 39] & ~mask[:, 41]
    if allowed.any():
        score = teacher(x[allowed].float() / 255, mask[allowed])
        prior[allowed] = (score / temp[allowed]).log_softmax(1)
    return prior, allowed


def step(net, reference, opt, files, *, teacher=None, pon_rate=0.0, attack_mode=False):
    x, mask, action, lp, temp, rewards, boundary = read_batches(files)
    adv = advantages(x, mask, rewards, boundary)
    net.train()
    n = len(x)
    old, anchor = [], []
    with torch.no_grad():
        for ix in torch.arange(n).split(BATCH):
            obs = x[ix].float() / 255
            old.append((net(obs, mask[ix]) / temp[ix]).log_softmax(1))
            anchor.append((reference(obs, mask[ix]) / temp[ix]).log_softmax(1))
    old, anchor = torch.cat(old), torch.cat(anchor)
    info = {}
    if attack_mode:
        from train_attack import focus, targets

        with torch.no_grad():
            prior, eligible = targets(teacher, x, mask, temp, anchor)
            adv, weights, info = focus(x, mask, action, old, adv)
    elif teacher is not None:
        with torch.no_grad():
            prior, eligible = pon_targets(teacher, x, mask, temp, anchor)
    err = float((old.gather(1, action[:, None]).flatten() - lp).abs().max())
    if err > 0.001:
        raise ValueError(f"Rollout probability mismatch {err}")
    stats = Counter()
    for _ in range(PASSES):
        for ix in torch.randperm(n).split(BATCH):
            logp = (net(x[ix].float() / 255, mask[ix]) / temp[ix]).log_softmax(1)
            ratio = (logp.gather(1, action[ix, None]).flatten() - lp[ix]).exp()
            gain = torch.minimum(ratio * adv[ix], ratio.clamp(0.82, 1.18) * adv[ix])
            kl = (logp.exp() * (logp - anchor[ix])).sum(1)
            if teacher is None:
                penalty = 0.035 * kl
            else:
                # Forward KL retains a correction when a previously rare alternative
                # has practically zero probability under the learner.
                guide = (prior[ix].exp() * (prior[ix] - logp)).sum(1)
                factor = pon_rate * weights[ix] if attack_mode else pon_rate
                penalty = torch.where(eligible[ix], factor * guide, 0.035 * kl)
                stats["teacher_kl"] += float(guide.detach()[eligible[ix]].sum())
            policy_loss = (-gain + penalty).mean()
            opt.zero_grad(set_to_none=True)
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                stats["update_kl"] += float((old[ix].exp() * (old[ix] - logp)).sum())
                stats["anchor_kl"] += float(kl.sum())
                stats["clipped"] += int(((ratio - 1).abs() > 0.18).sum())
    if attack_mode:
        info["attack"] = net.attack.detach().tolist()
    return {
        **info,
        **{k: v / (n * PASSES) for k, v in stats.items()},
        "max_logp_error": err,
        "residual": net.residual.detach().tolist(),
    }


def run(args):
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    net = init(args.joint)
    origin = copy.deepcopy(net).eval().requires_grad_(False)
    params = [p for k, p in net.named_parameters() if k != "residual"]
    opt = torch.optim.AdamW([{"params": params}, {"params": [net.residual]}], weight_decay=0.0)
    summary = {
        "start_sha256": JOINT,
        "first": TRAIN_FIRST,
        "seed": SEED,
        "passes": PASSES,
        "batch": BATCH,
        "history": [],
    }
    start = 0
    current = out / "current.pt"
    model = args.joint
    if current.exists():
        saved = torch.load(current, weights_only=True, map_location="cpu")
        net.load_state_dict(saved["state"])
        opt.load_state_dict(saved["optimizer"])
        summary = saved["summary"]
        start = len(summary["history"])
        torch.set_rng_state(saved["rng"])
        model = out / f"step{start:02}.onnx"
        if hashlib.sha256(model.read_bytes()).hexdigest() != summary["history"][-1]["sha256"]:
            raise ValueError("Checkpoint mismatch")
    ts = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        for i in range(start, UPDATES):
            rate = 1 if i < 16 else (0.55 if i < 24 else 0.3)
            temp = 0.75 if i < 16 else 0.6
            opt.param_groups[0]["lr"] = 0.00011 * rate
            opt.param_groups[1]["lr"] = 0.017 * rate
            first = TRAIN_FIRST + i * WORKERS * SIZE
            files = [out / f"batch{worker}.npz" for worker in range(WORKERS)]
            jobs = [(model, first + j * SIZE, SIZE, temp, f) for j, f in enumerate(files)]
            data = Counter()
            for result in pool.map(collect, jobs):
                data.update(result)
            sim = time.time() - ts
            metrics = step(net, origin, opt, files)
            model = out / f"step{i + 1:02}.onnx"
            with torch.random.fork_rng(devices=[]):
                export_onnx(net, model)
            metric = dict(
                step=i + 1,
                first=first,
                temperature=temp,
                rate=rate,
                **data,
                **metrics,
                sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
            )
            summary["history"].append(metric)
            summary["weight_changes"] = {
                k: float((v.detach() - origin.state_dict()[k]).norm()) for k, v in net.named_parameters()
            }
            if (i + 1) % 8 == 0:
                torch.save(net.state_dict(), model.with_suffix(".pt"))
            torch.save(
                {
                    "state": net.state_dict(),
                    "optimizer": opt.state_dict(),
                    "summary": summary,
                    "rng": torch.get_rng_state(),
                },
                out / "next.pt",
            )
            (out / "next.pt").replace(current)
            (out / "train.json").write_text(json.dumps(summary, indent=2) + "\n")
            for f in files:
                f.unlink()
            print(
                i + 1,
                "sim",
                round(sim, 1),
                "total",
                round(time.time() - ts, 1),
                "decisions",
                data["actions"],
                "pon/100",
                round(100 * data["pon"] / data["hands"] / 3, 1),
                "riichi/100",
                round(100 * data["riichi"] / data["hands"] / 3, 1),
                "kl",
                round(metrics["update_kl"], 5),
                "anchor",
                round(metrics["anchor_kl"], 5),
                "bias",
                np.round(metrics["residual"], 2).tolist(),
                flush=True,
            )
            ts = time.time()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("joint", type=Path)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())

"""Restore selected attacks over a frozen push/fold policy by constrained PPO."""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from balance import (
    FIXED,
    SNAPSHOTS,
    START,
    TRAIN_FIRST,
    UPDATES,
    VALUE,
    WIDE,
    check_pool,
    collect,
    jobs,
)
from evaluate_selfplay import ORIGINAL_SHA, digest
from torch import nn
from train import C, export_onnx
from train_league import verify_initial
from train_pressure import PressureNet, expand
from train_pressure import gate as pressure_gate
from train_selfplay import advantages, read_batches

SEED = 271223
BATCH = 192
PASSES = 4


def gate(x, mask, kan=None):
    both = (x[:, C(625), :1] > 0) & (x[:, C(626), :1] > 0)
    near = (x[:, C(630), :1] > 0) | (x[:, C(631), :1] > 0)
    return pressure_gate(x, mask, kan) & ~both & near & mask[:, :37].any(1, True) & ~mask[:, 38:].any(1, True)


def quality(x):
    """Approximate points conditional on winning, separately for each discard."""
    one = x[:, C(631), :1]
    keep, advance = x[:, C(643)], x[:, C(644)]
    copies = (x[:, -2] * 85).round()
    ready = ((one * advance + x[:, C(630), :1] * keep) * x[:, C(642)] > 0) & (copies >= 1)
    prob = x[:, C(746)]
    # Use integer bins as in the v5 export to avoid threshold drift at ties.
    ev_num = (x[:, C(658), :1] * 255).round() * (x[:, C(763)] * 255).round()
    p = (prob * 255).round()
    high = ready & (p >= 8) & (ev_num * 30000 >= VALUE * 255 * p)
    wide = ready & (copies >= WIDE)
    return copies, ready.float(), wide.float(), high.float()


class BalanceNet(nn.Module):
    uses_kan_flag = True

    def __init__(self):
        super().__init__()
        self.base = PressureNet().eval().requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(16, 20), nn.Tanh(), nn.Linear(20, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def features(self, x, mask):
        def field(i):
            return x[:, C(i), :1]

        def top(v):
            return v.amax(1, keepdim=True)

        one = field(631)
        copies, ready, wide, high = quality(x)
        strong = torch.maximum(wide, high)
        dama = x[:, C(645)] * strong
        valid = x[:, C(642)]
        progress = torch.maximum(x[:, C(643)], x[:, C(644)]) * valid
        safe = field(625) * x[:, C(532)] + field(626) * x[:, C(539)]
        late = field(520)
        ev = x[:, C(763)]
        value = (field(658) * 5).clamp(0, 1)
        acceptance = (copies / 16).clamp(0, 1)
        furiten = field(629)
        reach = mask[:, 37:38].float()
        context = torch.cat(
            [
                one,
                top(ready),
                top(wide),
                top(high),
                top(wide * high),
                top(dama),
                top(safe * progress),
                top(safe * strong),
                top(acceptance * progress),
                value,
                late,
                furiten,
                reach,
                field(25),
                ((field(7) - field(9)) * 5).clamp(-1, 1),
                ((field(7) - field(11)) * 5).clamp(-1, 1),
            ],
            1,
        )
        # Uniform lift across non-retreating one-shanten choices: preserve
        # the old safety ordering between them. Prefer tempo early in the hand.
        tempo = 0.27 + 0.38 * late + 0.35 * top(acceptance * progress)
        maintain = progress * one * tempo * (1 - 0.55 * top(strong))
        # A legal yaku is needed for dama ron. Avoid paying a large bonus
        # for silent tenpai with no yaku when riichi is available.
        take = strong * (0.40 + 0.26 * wide + 0.19 * high + 0.15 * ev)
        take *= 1 - 0.58 * reach * (1 - dama)
        # Only a single concrete discard with both properties earns both.
        force = top(0.45 * wide + 0.32 * high + 0.23 * wide * high)
        chase = reach * force * (1 - 0.52 * top(dama * high)) * (1 - 0.65 * furiten)
        return context, (maintain, take, chase)

    @staticmethod
    def correction(strengths, features):
        maintain, take, chase = features
        tile = maintain * strengths[:, :1] + take * strengths[:, 1:2]
        reach = chase * strengths[:, 2:3]
        return torch.cat([expand(tile), reach, torch.zeros_like(reach).expand(-1, 6)], 1)

    def offset(self, context, features):
        # Nonnegative bounded adjustments. A discard that breaks the hand
        # cannot newly outrank a progress choice from the frozen policy.
        scale = torch.tanh(self.head(context)).clamp_min(0)
        bounds = torch.cat([scale[:, :1] * 0.94, scale[:, 1:2] * 1.12, scale[:, 2:3] * 2.40], 1)
        return self.correction(bounds, features)

    def forward(self, x, mask, kan=None):
        base = self.base(x, mask, kan)
        delta = self.offset(*self.features(x, mask))
        return torch.where(gate(x, mask, kan) & mask, base + delta, base)


def init(pool):
    check_pool(pool)
    model = BalanceNet().eval()
    model.base.load_state_dict(torch.load(pool / (START + ".pt"), map_location="cpu", weights_only=True))
    verify_initial(model, pool / (START + ".onnx"))
    return model


def step(model, opt, paths, i):
    obs, mask, action, lp, temp, returns, boundary = read_batches(paths)
    x = obs.float() / 255
    if not gate(x, mask).all():
        raise ValueError("Training decision outside target")
    with torch.no_grad():
        adv = advantages(obs, mask, returns, boundary)
        features, tiles = model.features(x, mask)
        base = torch.cat([model.base(x[ix], mask[ix]) for ix in torch.arange(len(mask)).split(384)])
        old = ((base + model.offset(features, tiles)) / temp).log_softmax(1)
        err = float((old.gather(1, action[:, None]).flatten() - lp).abs().max())
        if err > 0.001:
            raise ValueError(f"Rollout probability mismatch {err}")
        # A soft public-information target supplements sparse game outcomes.
        strength = base.new_tensor([[0.66, 0.76, 1.95]])
        bonus = model.correction(strength, tiles)
        target = ((base + bonus) / temp).log_softmax(1)
        anchor = (base / temp).log_softmax(1)
        strong = torch.maximum(features[:, 2], features[:, 3])
        center = (bonus * old.exp()).sum(1)
        adv = adv + 0.15 * (bonus.gather(1, action[:, None]).flatten() - center)
        emphasis = 1 + 0.55 * strong + 0.65 * (tiles[2].flatten() > 0).float()
    weight = (0.68, 0.39, 0.18)[i // 4]
    metrics = Counter()
    n = len(mask)
    for _ in range(PASSES):
        for ix in torch.randperm(n).split(BATCH):
            delta = model.offset(features[ix], tuple(tile[ix] for tile in tiles))
            logp = ((base[ix] + delta) / temp[ix]).log_softmax(1)
            ratio = (logp.gather(1, action[ix, None]).flatten() - lp[ix]).exp()
            gain = torch.minimum(ratio * adv[ix], ratio.clamp(0.82, 1.18) * adv[ix])
            kl = (logp.exp() * (logp - anchor[ix])).sum(1)
            guide = (target[ix].exp() * (target[ix] - logp)).sum(1)
            loss = ((-gain + weight * guide + 0.09 * kl) * emphasis[ix]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            metrics["kl"] += float(kl.detach().sum())
            metrics["clip"] += int(((ratio.detach() - 1).abs() > 0.18).sum())
    with torch.no_grad():
        new = base + model.offset(features, tiles)
        diff = new.argmax(1) != base.argmax(1)
    return {
        **{k: v / (n * PASSES) for k, v in metrics.items()},
        "max_logp_error": err,
        "guide": weight,
        "one": int(features[:, 0].sum()),
        "wide": int(features[:, 2].sum()),
        "high": int(features[:, 3].sum()),
        "both_good": int(features[:, 4].sum()),
        "strong": int(strong.sum()),
        "chase_offers": int((tiles[2] > 0).sum()),
        "changed": int(diff.sum()),
        "chase_before": int((base.argmax(1) == 37).sum()),
        "chase_after": int((new.argmax(1) == 37).sum()),
    }


def run(root):
    out = root / "run"
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    model = init(root / "pool")
    opt = torch.optim.AdamW(model.head.parameters(), weight_decay=0.002)
    start = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
    history = []
    summary = {
        "first": TRAIN_FIRST,
        "seed": SEED,
        "passes": PASSES,
        "batch": BATCH,
        "start_sha256": FIXED[START],
        "fixed": {**FIXED, "baseline": ORIGINAL_SHA},
        "history": history,
    }
    current = out / "current.pt"
    if current.is_file():
        state = torch.load(current, weights_only=True, map_location="cpu")
        if state["summary"]["fixed"] != summary["fixed"] or state["summary"]["seed"] != SEED:
            raise ValueError("Different run")
        history.extend(state["summary"]["history"])
        if digest(out / f"mix{len(history):02}.onnx") != history[-1]["sha256"]:
            raise ValueError("Wrong latest checkpoint")
        model.load_state_dict(state["state"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
    with ProcessPoolExecutor(4) as pool:
        for i in range(len(history), UPDATES):
            ts = time.time()
            tasks = jobs(root, i)
            counters = list(pool.map(collect, tasks))
            total = sum((Counter(x) for x in counters), Counter())
            if total["games"] != 64 or total["learner_seats"] != 96:
                raise ValueError("Incomplete rollout")
            lr = (0.012, 0.006, 0.003)[i // 4]
            opt.param_groups[0]["lr"] = lr
            paths = [j[-1] for j in tasks]
            scores = step(model, opt, paths, i)
            path = out / f"mix{i + 1:02}.onnx"
            with torch.random.fork_rng(devices=[]):
                export_onnx(model, path)
            history.append(
                {
                    "step": i + 1,
                    "first": tasks[0][3],
                    "temperature": tasks[0][4],
                    "lr": lr,
                    "lineups": [t[2] for t in tasks],
                    "batches": counters,
                    **total,
                    **scores,
                    "sha256": digest(path),
                }
            )
            summary["weight_changes"] = {
                k: float((v.detach() - start[k]).norm()) for k, v in model.named_parameters() if k in start
            }
            if i + 1 in SNAPSHOTS:
                torch.save(model.state_dict(), path.with_suffix(".pt"))
            torch.save(
                {
                    "state": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng": torch.get_rng_state(),
                    "summary": summary,
                },
                out / "next.pt",
            )
            (out / "next.pt").replace(current)
            (out / "train.json").write_text(json.dumps(summary, indent=2) + "\n")
            for f in paths:
                f.unlink()
            print(
                "update",
                i + 1,
                "seconds",
                round(time.time() - ts, 1),
                "decisions",
                total["actions"],
                "changed",
                scores["changed"],
                "kl",
                round(scores["kl"], 4),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root.resolve())

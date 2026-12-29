"""Train a small gated push/fold head over the frozen attack checkpoint."""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from evaluate_selfplay import ORIGINAL_SHA, digest
from pressure import (
    FIXED,
    SNAPSHOTS,
    START,
    TRAIN_FIRST,
    UPDATES,
    check_pool,
    collect,
    jobs,
)
from torch import nn
from train import PREV, TILES, C, export_onnx
from train_attack import AttackNet, waits
from train_league import verify_initial
from train_selfplay import advantages, read_batches

SEED = 271222
BATCH = 384
PASSES = 4


def gate(x, mask, kan=None):
    opp = (x[:, C(625), :1] > 0) | (x[:, C(626), :1] > 0)
    own = (x[:, C(637), :1] > 0) | (x[:, C(646), :1] > 0)
    active = opp & ~own & ~mask[:, 41:42] & (mask.float().sum(1, keepdim=True) >= 2)
    return active if kan is None else active & (kan == 0)


def expand(tiles):
    return torch.cat((tiles, tiles[:, [4, 13, 22]]), 1)


def suji_table():
    # Only pinzu and souzu form runs in sanma. Middle ranks need both sides.
    m = torch.zeros(34, 34)
    for i in range(9, 27):
        sides = [j for j in (i - 3, i + 3) if i // 9 == j // 9]
        m[sides, i] = 1 / len(sides)
    return m


class PressureNet(nn.Module):
    uses_kan_flag = True

    def __init__(self):
        super().__init__()
        self.base = AttackNet().eval().requires_grad_(False)
        self.head = nn.Sequential(nn.Linear(16, 24), nn.Tanh(), nn.Linear(24, 14))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("suji", suji_table())
        self.register_buffer("isolated", torch.tensor([[float(i in (0, 8) or i >= 27) for i in range(34)]]))
        dora = torch.zeros(34, 34)
        dora[PREV, TILES] = 1.0
        self.register_buffer("dora", dora)

    def features(self, x):
        def field(i):
            return x[:, C(i), :1]

        a, b = field(625), field(626)
        both = a * b
        p, q = x[:, C(532)], x[:, C(539)]
        direct = (1 - a * (1 - p)) * (1 - b * (1 - q))
        # Recency planes are synchronized by the port's padded rivers.
        # Strictly later public discards are a separate, learned signal.
        self_river = x[:, C(129)]

        def after(other, marker):
            stamp = x[:, C(marker)].amax(1, keepdim=True)
            return ((torch.maximum(self_river, x[:, C(other)]) > stamp) & (stamp > 0)).float()

        late1 = after(517, 324)
        late2 = after(322, 519)
        all_pass = (1 - a * (1 - p) * (1 - late1)) * (1 - b * (1 - q) * (1 - late2))
        partial = (a * p + b * q) * 0.5 * both
        suji = (a * (p @ self.suji) + b * (q @ self.suji)) / (1 + both)
        seen = x[:, C(609)]
        honor = self.isolated * seen
        dora = x[:, C(26) : C(29) + 1].sum(1) @ self.dora
        keep = x[:, C(643)]
        advance = x[:, C(644)]
        ready, live, dama = waits(x)
        win = x[:, C(746)]
        ev = x[:, C(763)]
        zero, one = field(630), field(631)
        far = (1 - zero - one).clamp(0, 1)
        left = field(520)
        cost = (field(658) * 4).clamp(0, 1)
        context = torch.cat(
            [
                both,
                zero,
                one,
                far,
                left,
                cost,
                field(629),
                field(25),
                (field(7) - field(9)).clamp(-0.25, 0.25) * 4,
                (field(7) - field(11)).clamp(-0.25, 0.25) * 4,
                live.amax(1, True),
                dama.amax(1, True),
                win.amax(1, True),
                field(647),
                field(641),
                (direct * x[:, C(642)]).amax(1, True),
            ],
            1,
        )
        tiles = torch.stack(
            (direct, all_pass - direct, partial, suji, honor, seen, dora, keep, advance, ready, live, ev), 1
        )
        return context, tiles

    def offset(self, context, tiles):
        z = 1.7 * torch.tanh(self.head(context))
        tile = (tiles * z[:, :12, None]).sum(1)
        zero = torch.zeros_like(z[:, :1])
        reach = z[:, 12:13]
        pon = z[:, 13:14]
        return torch.cat([expand(tile), reach, zero, pon, zero, zero, zero, zero], 1)

    def forward(self, x, mask, kan=None):
        base = self.base(x, mask)
        delta = self.offset(*self.features(x))
        return torch.where(gate(x, mask, kan) & mask, base + delta, base)


def init(pool):
    check_pool(pool)
    model = PressureNet().eval()
    model.base.load_state_dict(torch.load(pool / (START + ".pt"), map_location="cpu", weights_only=True))
    verify_initial(model, pool / (START + ".onnx"))
    return model


def prior(context, tiles):
    # Training only. Favor a safe route when the hand is slow or cheap.
    # Preserve high-value tenpai. Suji and visible honors are soft evidence.
    both, _, one, far, _, cost = context[:, :6].split(1, dim=1)
    direct, late, _, suji, honor, _, dora, _, _, ready, live, ev = tiles.unbind(1)
    pressure = (0.32 + 0.62 * one + 1.15 * far + 0.40 * both) * (1 - 0.45 * cost)
    protection = direct + 0.88 * late
    value = 0.28 * ready + 0.18 * live + 0.3 * ev
    d = pressure * (protection + (1 - protection) * (0.27 * suji + 0.25 * honor - 0.18 * dora)) + value
    zero = torch.zeros_like(one)
    return torch.cat(
        [expand(d), 0.26 * cost - 0.27 * both, zero, -0.38 * pressure, zero, zero, zero, zero], 1
    )


def step(model, opt, paths, i):
    obs, mask, action, lp, temp, returns, boundary = read_batches(paths)
    x = obs.float() / 255
    if not gate(x, mask).all():
        raise ValueError("Training decision outside riichi gate")
    with torch.no_grad():
        adv = advantages(obs, mask, returns, boundary)
        features, tiles = model.features(x)
        base = torch.cat([model.base(x[ix], mask[ix]) for ix in torch.arange(len(mask)).split(512)])
        old = ((base + model.offset(features, tiles)) / temp).log_softmax(1)
        err = float((old.gather(1, action[:, None]).flatten() - lp).abs().max())
        if err > 0.001:
            raise ValueError(f"Rollout probability mismatch {err}")
        target = ((base + prior(features, tiles)) / temp).log_softmax(1)
        anchor = (base / temp).log_softmax(1)
    weight = (0.44, 0.26, 0.14)[i // 4]
    metrics = Counter()
    n = len(mask)
    for _ in range(PASSES):
        for ix in torch.randperm(n).split(BATCH):
            logp = ((base[ix] + model.offset(features[ix], tiles[ix])) / temp[ix]).log_softmax(1)
            ratio = (logp.gather(1, action[ix, None]).flatten() - lp[ix]).exp()
            gain = torch.minimum(ratio * adv[ix], ratio.clamp(0.82, 1.18) * adv[ix])
            kl = (logp.exp() * (logp - anchor[ix])).sum(1)
            guide = (target[ix].exp() * (target[ix] - logp)).sum(1)
            loss = (-gain + weight * guide + 0.085 * kl).mean()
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
        "double": int(features[:, 0].sum()),
        "far": int(features[:, 3].sum()),
        "changed": int(diff.sum()),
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
        if digest(out / f"push{len(history):02}.onnx") != history[-1]["sha256"]:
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
            lr = (0.009, 0.005, 0.0025)[i // 4]
            opt.param_groups[0]["lr"] = lr
            paths = [j[-1] for j in tasks]
            scores = step(model, opt, paths, i)
            path = out / f"push{i + 1:02}.onnx"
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

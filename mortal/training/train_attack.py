"""Continue the selected mixed policy with targeted attack and defense training."""

import argparse
from pathlib import Path

import torch
from attack import START, UPDATES, check_pool
from torch import nn
from train import C
from train_league import run, verify_initial
from train_selfplay import BATCH, PlayerNet


def waits(x):
    # v5 marks keep/advance relative to the 13-tile hand. In the first
    # acceptance matrix each unseen copy contributes 3/255 after packing.
    ready = x[:, C(630), :1] * x[:, C(643)] + x[:, C(631), :1] * x[:, C(644)]
    ready = ready * x[:, C(642)]
    live = ready * (x[:, -2] * (255 / 24)).clamp(0, 1)
    # After declaring riichi, a base yaku is not required to win by ron.
    dama = x[:, C(645)] * ready * (1 - x[:, C(646), :1])
    return ready, live, dama


class AttackNet(PlayerNet):
    """Zero-initialized interactions. No second policy is needed for inference."""

    def __init__(self):
        super().__init__()
        self.attack = nn.Parameter(torch.zeros(12))

    def forward(self, x, mask):
        scores = super().forward(x, mask)
        w = self.attack
        ready, live, dama = waits(x)
        threat = torch.maximum(x[:, C(625), :1], x[:, C(626), :1])
        ev = x[:, C(658), :1]
        d = w[0] * live + w[1] * dama + w[2] * live * dama + w[3] * ready * x[:, C(763)]
        tiles = torch.cat([d, d[:, :1], d[:, 13:14], d[:, 22:23]], 1)
        can_wait = dama.amax(1, keepdim=True)
        reach = (
            w[4] * can_wait
            + w[5] * can_wait * ev
            + w[6] * (live * dama).amax(1, keepdim=True)
            + w[7] * live.amax(1, keepdim=True)
            + w[8] * can_wait * threat
        )
        near = x[:, C(630), :1] + x[:, C(631), :1]
        pon = w[9] * ev + w[10] * near * threat + w[11] * x[:, C(641), :1]
        zero = torch.zeros_like(reach)
        special = torch.cat([reach, zero, pon, zero, zero, zero, zero], 1)
        return (scores + torch.cat([tiles, special], 1)).masked_fill(~mask, -1e8)


def init(pool):
    check_pool(pool)
    net = AttackNet().eval()
    state = torch.load(pool / (START + ".pt"), map_location="cpu", weights_only=True)
    net.load_state_dict({**state, "attack": torch.zeros_like(net.attack)})
    verify_initial(net, pool / (START + ".onnx"))
    return net


def schedule(i):
    if not 0 <= i < UPDATES:
        raise ValueError("Invalid update")
    return [(1.0, 1.0), (0.70, 0.75), (0.45, 0.55)][i // 4]


def focus(x, mask, action, old, adv):
    """Emphasize the return of pon, ready discards and riichi vs dama.

    Subtract the old-policy expectation of a small local bonus. It only
    distinguishes tenpai discards, without a fixed bias toward riichi or
    against folding. Win prompts always retain their original advantage.
    """
    ready, live, dama = waits(x.float() / 255)
    can_discard = (ready.amax(1) > 0) & ~mask[:, 41]
    reach = mask[:, 37] & ~mask[:, 41]
    pon = mask[:, 39] & ~mask[:, 41]

    # Compare only within the set of legal ready discards, including red fives.
    def expand(v):
        return torch.cat((v, v[:, [4, 13, 22]]), dim=1)

    allowed = expand(ready) * mask[:, :37].float()
    quality = expand(0.18 * live + 0.11 * dama)
    p = old[:, :37].exp() * allowed
    center = (p * quality).sum(1, keepdim=True) / p.sum(1, keepdim=True).clamp_min(1e-8)
    bonus = (quality - center) * allowed
    chosen = bonus.gather(1, action.clamp_max(36)[:, None]).flatten()
    chosen = torch.where(can_discard & (action < 37), chosen, 0.0)
    emphasis = torch.where(reach, 1.8, torch.where(pon, 1.5, torch.where(can_discard, 1.25, 1.0)))
    strength = torch.where(reach, 0.85, torch.where(pon, 0.55, torch.where(can_discard, 0.55, 0.28)))
    stats = {
        "ready_choices": int(can_discard.sum()),
        "dama_options": int(((dama.amax(1) > 0) & reach).sum()),
        "shaped_discards": int((chosen.abs() > 1e-6).sum()),
    }
    return (adv + chosen) * emphasis, strength, stats


def targets(teacher, x, mask, temp, anchor):
    prior = anchor.clone()
    eligible = ~mask[:, 41]
    for ix in torch.where(eligible)[0].split(BATCH):
        if ix.numel():
            score = teacher(x[ix].float() / 255, mask[ix])
            prior[ix] = (score / temp[ix]).log_softmax(1)
    return prior, eligible


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root.resolve(), attack_mode=True)

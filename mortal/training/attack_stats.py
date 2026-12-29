"""Descriptive metrics from public v5 decision planes and settled game events."""

import gzip
import json
from collections import Counter

RED = (4, 13, 22)


def tile_id(a):
    return a if a < 34 else RED[a - 34]


class AttackStats(Counter):
    def choice(self, obs, mask, action):
        if mask[41] or obs[638, 0]:
            return
        if mask[39]:
            self["pon_offers"] += 1
            self["pon_chosen"] += int(action == 39)
        if mask[37]:
            self["reach_offers"] += 1
            self["reach_chosen"] += int(action == 37)
            # Is there a discard with an unexhausted, legal ron wait without riichi?
            if obs[645].any():
                self["dama_options"] += 1
                self["reach_over_dama"] += int(action == 37)
                self["dama_chosen"] += int(action < 37 and obs[645, tile_id(action)] > 0)
        if action >= 37 or obs[637, 0]:
            return
        tile = tile_id(action)
        # 13-tile shanten of 0 -> keep. 1 -> advance. Required tiles for a
        # shanten-down discard reside in a different matrix and do not count.
        if (obs[630, 0] and obs[643, tile]) or (obs[631, 0] and obs[644, tile]):
            self["ready_discards"] += 1
            live = obs[659 + tile] * (1 - obs[609])
            self["unseen_copies"] += round(float(live.sum()) * 4)
            self["has_wait_table"] += int(obs[659 + tile].any())
            self["ready_with_yaku"] += int(obs[645, tile] > 0)

    def game(self, path, seats):
        with gzip.open(path, "rt") as log:
            self.events((json.loads(line) for line in log), seats)

    def events(self, events, seats):
        for event in events:
            kind = event["type"]
            if kind == "start_kyoku":
                called = set()
                reached = set()
                hit = set()
            elif kind == "pon" and event["actor"] in seats:
                who = event["actor"]
                if who not in called:
                    self["pon_hands"] += 1
                    called.add(who)
            elif kind == "reach_accepted":
                reached.add(event["actor"])
            elif kind == "hora":
                who, payer = event["actor"], event["target"]
                if who in called:
                    self["pon_wins"] += 1
                    self["pon_points"] += event["deltas"][who]
                if who != payer:
                    if payer in called and payer not in hit:
                        self["pon_deal_ins"] += 1
                        hit.add(payer)
                    if who in seats:
                        self["ron_after_reach" if who in reached else "ron_no_reach"] += 1

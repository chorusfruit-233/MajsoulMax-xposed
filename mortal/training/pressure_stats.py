"""Observable choices and settled results when a rival has accepted riichi."""

from attack_stats import AttackStats, tile_id
from pressure import eligible


class PressureStats(AttackStats):
    def choice(self, obs, mask, action):
        if not eligible(obs, mask):
            return
        self["decisions"] += 1
        self["double"] += int(obs[625, 0] and obs[626, 0])
        if mask[37]:
            self["chase_options"] += 1
            self["chase"] += int(action == 37)
        if mask[39]:
            self["pon_options"] += 1
            self["pon_choices"] += int(action == 39)
        if action >= 37 or mask[:37].sum() < 2:
            return
        # Only confirmed river tiles of every active riichi player qualify.
        # Other discards may also be safe, so this is a conservative subset.
        safe = ((obs[532] > 0) | (not obs[625, 0])) & ((obs[539] > 0) | (not obs[626, 0]))
        if not (safe & (obs[642] > 0)).any():
            self["no_river_choice"] += 1
            return
        tile = tile_id(action)
        progress = bool(obs[643, tile] or obs[644, tile])
        stage = "near" if obs[630, 0] or obs[631, 0] else "far"
        self["river_options"] += 1
        self[stage + "_options"] += 1
        if safe[tile]:
            self["river_chosen"] += 1
            self[stage + "_river"] += 1
            self["river_keep" if progress else "river_back"] += 1
        else:
            self["other_keep" if progress else "other_back"] += 1

    def events(self, events, seats):
        for ev in events:
            kind = ev["type"]
            if kind == "start_kyoku":
                reach = set()
                exposed = {}
                hit = set()
            elif kind == "reach_accepted":
                actor = ev["actor"]
                for seat in seats:
                    if seat != actor and seat not in exposed:
                        label = "locked" if seat in reach else "free"
                        exposed[seat] = label
                        self[label + "_hands"] += 1
                reach.add(actor)
            elif kind == "hora":
                actor, target = ev["actor"], ev["target"]
                if actor in exposed:
                    key = exposed[actor]
                    self[key + "_wins"] += 1
                    self[key + "_points"] += ev["deltas"][actor]
                if target != actor and target in exposed and actor in reach:
                    key = exposed[target]
                    self[key + "_paid"] -= ev["deltas"][target]
                    if target not in hit:
                        self[key + "_hit"] += 1
                        hit.add(target)

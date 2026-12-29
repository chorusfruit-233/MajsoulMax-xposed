"""Compare serious deal-ins, live tenpai and extension hands for the deployment study."""

from attack_stats import tile_id
from balance_stats import BalanceStats
from south_cases import histories
from watch_risk import losses


class ShapeStats(BalanceStats):
    def choice(self, obs, mask, action):
        super().choice(obs, mask, action)
        if obs[625, 0] and obs[626, 0] and obs[637, 0]:
            self["all_riichi_decisions"] += 1
            self["all_riichi_offers"] += int(mask[41])
        if action >= 37 or obs[638, 0] or obs[637, 0]:
            return
        t = tile_id(action)
        if (obs[631, 0] and obs[644, t]) or (obs[630, 0] and obs[643, t]):
            self["tenpai_discards"] += 1
            n = round(4 * float((obs[659 + t] * (1 - obs[609])).sum()))
            self["wide_discards"] += int(n >= 5)
            self["wide_with_yaku"] += int(n >= 5 and obs[645, t] > 0)
        if obs[631, 0] and not mask[37:].any() and mask[:37].sum() > 1 and not obs[646, 0]:
            self["one"] += 1
            self["breaks"] += int(obs[643, t] == 0 and obs[644, t] == 0)

    def events(self, events, seats):
        data = list(events)
        super().events(data, seats)
        hands, _ = histories(data)
        self["west_games"] += int(any(h[0]["bakaze"] == "W" for h in hands)) * len(seats)
        for seat in seats:
            for _, cost, _, opened, silent in losses(hands, seat):
                self["all_deals"] += 1
                self["heavy"] += int(cost >= 8000)
                self["open_deal"] += int(opened)
                self["silent_deal"] += int(silent)

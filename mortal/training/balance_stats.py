"""Decision counters on the same restricted set used in balance training."""

import numpy as np
from attack_stats import tile_id
from balance import VALUE, WIDE, eligible
from pressure_stats import PressureStats


class BalanceStats(PressureStats):
    def choice(self, obs, mask, action):
        super().choice(obs, mask, action)
        if not eligible(obs, mask):
            return
        self["focus"] += 1
        one = bool(obs[631, 0])
        take = action == 37
        # Match the public v5 8-bit inputs that reach the model.
        packed = np.rint(obs[[658, 746, 763]] * 255)
        copies = np.rint(4 * (obs[659:693] * (1 - obs[609])).sum(1))
        ready = (obs[644 if one else 643] > 0) & (obs[642] > 0) & (copies >= 1)
        wide = ready & (copies >= WIDE)
        high = ready & (packed[1] >= 8) & (packed[0, 0] * packed[2] * 30000 >= VALUE * 255 * packed[1])
        kinds = {"all": ready, "wide": wide, "high": high, "strong": wide | high, "both_good": wide & high}
        if mask[37]:
            for key, valid in kinds.items():
                if key == "all" or valid.any():
                    self[key + "_offers"] += 1
                    self[key + "_chase"] += int(take)
        if one:
            self["one_choices"] += 1
        if take:
            return
        t = tile_id(action)
        keep = bool(obs[643, t] or obs[644, t])
        if one:
            self["one_discards"] += 1
            self["one_back"] += int(not keep)
            self["one_ready"] += int(ready[t])
            self["one_no_ready"] += int(not ready.any())
            self["one_no_ready_back"] += int(not ready.any() and not keep)
        if (wide | high).any():
            self["strong_discards"] += 1
            self["strong_taken"] += int(wide[t] or high[t])

"""Sanma discard study. Lock selection on paired hands before fresh matches."""

from tempo import FIXED, REFERENCE, SNAPSHOTS, SPLIT, START, check_pool

__all__ = ["FIXED", "REFERENCE", "SNAPSHOTS", "SPLIT", "START", "check_pool", "select_epoch"]
TEST_FIRST, TEST_SIZE = 2600000, 1024


def select_epoch(history):
    rows = [r for r in history if r["step"] in SNAPSHOTS]
    if [r["step"] for r in rows] != list(SNAPSHOTS):
        raise ValueError("Incomplete checkpoints")

    def key(row):
        v = row["dev"]
        safe = v["wins"] > 0 and v["deal"] <= 0 and v["heavy"] <= 0 and v["points"] >= 0
        gain = (
            v["wins"]
            - 1.5 * v["deal"]
            - 0.75 * v["heavy"]
            + 0.50 * v["points"] / 10000
            + 0.25 * v["rank_gain"]
        )
        return safe, gain, v["wins"], -row["step"]

    return max(rows, key=key)["step"]

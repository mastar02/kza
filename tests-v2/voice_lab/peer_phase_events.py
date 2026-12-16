"""HF6-S. Count scheduled work and mark intersections independently of the VAD."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from typing import NamedTuple

from experiment import require
from peer_voice import BLOCK, FRAME, FRAMES, N

LENGTHS = (24, 25, 74, 75, 76, 87, 99, 100, 166, 274, 275)
TAIL = N % BLOCK
BOTH = ("hf5", "dense")
COUNTS = (
    "opportunities assessed unavailable padded all_zero touching tail_only positive "
    "positive_outside any_hit hit first_ready_frame_sum no_opportunity incomplete "
    "no_contact negative"
).split()
PAIR = (
    "events gained lost early_opportunities closing_opportunities early_gain closing_gain closing_at_risk gain_at_risk "
    "earlier advance_frames both_hit new_outside_hit"
).split()


class Check(NamedTuple):
    bit: bool | None
    padded: bool = False
    silent: bool = False


@lru_cache(maxsize=64)
def schedule(n, closed=True):
    """Frame numbers are exclusive. A terminal window needs one extra valid frame."""
    require(type(n) is int and n >= 0 and type(closed) is bool, "hf6_run")
    slots = [
        (end, "hf5" if end >= 75 else "early") for end in range(FRAMES, n + 1, FRAMES)
    ]
    if closed and n >= FRAMES and n % FRAMES:
        slots.append((n, "closing"))
    return tuple(slots)


def classify(n, start, length, lookup, *, closed=True):
    """One marked trial or, for length zero only, one speech-free negative."""
    tally = Counter(events=1)
    first = {}
    risk = (n % FRAMES + 1) * 80 < 500
    outside = set()
    for end, kind in schedule(n, closed):
        delta = end * FRAME - start
        obs = lookup(delta)
        # Interval relative to onset [delta-N, delta), including the unscored tail.
        raw = length > 0 and delta > 0 and delta - N < length
        touches = raw and delta > TAIL
        if kind != "hf5":
            tally[kind + "_opportunities"] += 1
        if kind == "closing" and risk:
            tally["closing_at_risk"] += 1
        for arm in BOTH if kind == "hf5" else ("dense",):
            k = arm + "_"
            tally[k + "opportunities"] += 1
            if obs.bit is None:
                tally[k + "unavailable"] += 1
                continue
            tally[k + "assessed"] += 1
            if obs.padded:
                tally[k + "padded"] += 1
            if obs.silent:
                tally[k + "all_zero"] += 1
            if touches:
                tally[k + "touching"] += 1
            elif raw:
                tally[k + "tail_only"] += 1
            if not obs.bit:
                continue
            tally[k + "positive"] += 1
            if touches or not length:
                first.setdefault(arm, (end + int(kind == "closing"), kind))
            else:
                tally[k + "positive_outside"] += 1
                outside.add(arm)

    for arm in BOTH:
        k = arm + "_"
        if tally[k + "positive"]:
            tally[k + "any_hit"] = 1
        if arm in first:
            tally[k + "hit"] = 1
            tally[k + "first_ready_frame_sum"] = first[arm][0]
        elif not tally[k + "opportunities"]:
            tally[k + "no_opportunity"] = 1
        elif tally[k + "unavailable"]:
            tally[k + "incomplete"] = 1
        elif length and not tally[k + "touching"]:
            tally[k + "no_contact"] = 1
        else:
            tally[k + "negative"] = 1
    if "dense" in outside and "hf5" not in outside:
        tally["new_outside_hit"] = 1
    if "dense" in first and "hf5" not in first:
        phase = first["dense"][1]
        tally["gained"] = tally[phase + "_gain"] = 1
        tally["gain_at_risk"] = int(phase == "closing" and risk)
    if "hf5" in first and "dense" not in first:
        tally["lost"] = 1
    if len(first) == 2:
        advance = first["hf5"][0] - first["dense"][0]
        tally.update(both_hit=1, earlier=int(advance > 0), advance_frames=advance)
    return tally


def placements(n, length):
    """Every integral-frame onset whose direct interval intersects this run."""
    for frame in range(-((length - 1) // FRAME), n):
        start = frame * FRAME
        pre, post = start < 0, start + length > n * FRAME
        bounds = (
            "both" if pre and post else "left" if pre else "right" if post else "whole"
        )
        zone = (
            "before"
            if pre
            else "0_24"
            if frame < 25
            else "25_49"
            if frame < 50
            else "50_74"
            if frame < 75
            else "75_plus"
        )
        yield (
            start,
            dict(
                bounds=bounds,
                phase=frame % FRAMES,
                onset=zone,
                trailing=int(n >= FRAMES and frame >= (n // FRAMES) * FRAMES),
            ),
        )


def boundaries(length):
    end = 75 * FRAME
    return dict(
        ends_at_zero=-length,
        starts_at_end=end,
        only_tail=end - TAIL,
        one_scored=end - TAIL - 1,
    )


def _summary(tally):
    result = {k: tally[k] for k in PAIR}
    for arm in BOTH:
        data = {field: tally[arm + "_" + field] for field in COUNTS}
        require(
            data["hit"]
            + data["no_opportunity"]
            + data["incomplete"]
            + data["no_contact"]
            + data["negative"]
            == result["events"]
            and data["opportunities"] == data["assessed"] + data["unavailable"],
            "hf6_denominators",
        )
        data["logical_calls"] = data["opportunities"] * (N // BLOCK)
        data["first_ready_mean_ms"] = (
            data["first_ready_frame_sum"] * 80 / data["hit"] if data["hit"] else None
        )
        result[arm] = data
    result["extra_opportunities"] = (
        result["dense"]["opportunities"] - result["hf5"]["opportunities"]
    )
    require(
        result["hf5"]["hit"] + result["gained"]
        == result["dense"]["hit"] + result["lost"]
        and result["gained"] == result["early_gain"] + result["closing_gain"]
        and result["extra_opportunities"]
        == result["early_opportunities"] + result["closing_opportunities"],
        "hf6_pairs",
    )
    return result


class Table:
    def __init__(self):
        self.total = Counter()
        self.groups = defaultdict(lambda: defaultdict(Counter))

    def add(self, tally, **axes):
        self.total.update(tally)
        for axis, value in axes.items():
            self.groups[axis][str(value)].update(tally)

    def report(self):
        result = dict(total=_summary(self.total))
        for axis, groups in self.groups.items():
            require(
                sum(g["events"] for g in groups.values()) == self.total["events"],
                "hf6_strata",
            )
            result["by_" + axis] = {
                label: _summary(counts) for label, counts in groups.items()
            }
        return result

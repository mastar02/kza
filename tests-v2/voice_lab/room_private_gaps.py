"""HF225. Distinguish a suspended private view from lost public audio.

Only timestamps of technical events and presence bits for one room are
needed during this 480-poll assay. Never supply device payloads, text,
voice levels or IDs. The caller owns consent, clocks and data lifetime.
Follows audiod 2.5.52 with the installed 30-second follow-up duration.
"""

from itertools import groupby

from room_energy_read import _require


def _spans(events):
    """Maximal potential exclusions, not knowledge of the hidden grant.

    P is publication of COMMAND, D is a new primary detection and F a
    follow-up delivery. Not every published command opens a window. In
    particular the source may be ambiguous. A hidden follow-up may run
    past the window, or close before the journal records its publication.
    This model deliberately leaves any such discrepancy visible.
    """
    _require(type(events) is list and len(events) <= 1024)
    result = []
    start = None
    last = -1
    for item in events:
        _require(type(item) is tuple and len(item) == 2)
        stamp, marker = item
        _require(
            type(stamp) is int
            and last <= stamp < 2**63 - 30000
            and stamp > 0
            and type(marker) is str
            and marker in ("P", "D", "F")
        )
        last = stamp
        if start is not None:
            end = min(start + 30000, stamp)
            if end > start + 1920:
                result.append((start + 1920, end))
        start = stamp if marker == "P" else None
    if start is not None:
        result.append((start + 1920, start + 30000))
    return result


def score(samples, events):
    """Report overlap and residuals, never a time series or a causal label.

    Timestamps are epoch milliseconds measured on the same host. A
    private observation may remain queryable for two seconds from its
    last frame bound. Estimate a one-frame offset at 16 kHz, 1280 samples.
    Keep a separate ±400 ms band for frame phase, the getter and delivery.
    The negative control projects the same windows 40 seconds earlier,
    on all eligible observations. This is descriptive, not an independent
    experiment. Runs use consecutive scheduled samples, not inferred frames.
    """
    _require(type(samples) is list and len(samples) == 480)
    spans = _spans(events)
    last = None
    for pair in samples:
        _require(type(pair) is tuple and len(pair) == 2)
        stamp, missing = pair
        _require(
            type(stamp) is int
            and 0 < stamp < 2**63
            and type(missing) is bool
            and (last is None or 0 < stamp - last <= 1000)
        )
        last = stamp
    _require(130000 <= last - samples[0][0] <= 168000)

    def model(t, slack=0):
        return any(lo - slack <= t < hi + slack for lo, hi in spans)

    stats = dict.fromkeys(
        (
            "missing",
            "inside",
            "boundary",
            "outside",
            "predicted",
            "visible_inside",
            "runs",
            "longest",
            "full_length",
            "control_n",
            "control_missing",
            "control_predicted",
            "control_overlap",
        ),
        0,
    )
    for t, m in samples:
        predicted = model(t)
        stats["missing"] += m
        stats["predicted"] += predicted
        stats["visible_inside"] += predicted and not m
        if m:
            key = "inside" if predicted else "boundary" if model(t, 400) else "outside"
            stats[key] += 1
        # Both sides must be covered by the same journal observation.
        if t + 40000 <= last:
            stats["control_n"] += 1
            stats["control_missing"] += m
            stats["control_predicted"] += model(t + 40000)
            stats["control_overlap"] += m and model(t + 40000)
    for absent, group in groupby(samples, key=lambda x: x[1]):
        if absent:
            size = sum(1 for _ in group)
            stats["runs"] += 1
            stats["longest"] = max(stats["longest"], size)
            stats["full_length"] += size in (95, 96)
    return stats

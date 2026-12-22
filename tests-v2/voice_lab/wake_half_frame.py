"""WK562. Screen a fixed half-frame delay before any change to room capture.

The caller verifies the BA1 inventory, both native WK554 runs and all WT307
acquisitions. Here the inputs are immutable bytes in native order and the
per-position projections of journey_signal.capture plus the raw meters.
An extra-only crossing can be followed by a veto. Even two shifted crossings
are only an upper bound, without the VAD, endpoint, timing or household.
"""

from collections import Counter
import re

from experiment import require
from profile_stage import record

_METERS = (
    "primary_high extra_high detected selected published yielded guard_blocked_frames "
    "playback_blocked_frames incomplete no_speech dropped recovered unresolved_min"
).split()
_KEYS = "id sha256 samples primary40 shifted40 shifted60 trace_sha256".split()
_SIZES = {"reference": 80, "variant": 142, "control": 982}
_PIN = re.compile(r"[a-f0-9]{64}")


def _clock(raw, n):
    require(type(raw) is list and len(raw) <= n, "wk562_clock")
    previous = -1
    for i in raw:
        require(type(i) is int and previous < i < n, "wk562_clock")
        previous = i


def _pair(line, case):
    require(0 < len(line) <= 8192, "wk562_line")
    r = record(line, "wk562_line")
    require(type(r) is dict and list(r) == _KEYS, "wk562_fields")
    require(
        r["id"] == case["id"]
        and r["sha256"] == case["sha256"]
        and type(r["samples"]) is int
        and 1280 <= r["samples"] == case["samples"] <= 400_000
        and r["samples"] % 1280 == 0
        and all(
            type(r[k]) is str and _PIN.fullmatch(r[k])
            for k in ("sha256", "trace_sha256")
        ),
        "wk562_identity",
    )
    for field in _KEYS[3:6]:
        _clock(r[field], r["samples"] // 1280)
    hits = r["shifted60"]
    require(set(hits).issubset(r["shifted40"]), "wk562_nested")
    twice = any(a + 1 == b for a, b in zip(hits, hits[1:]))
    return len(r["primary40"]), bool(r["shifted40"]), bool(hits), twice


def _meters(row, case, high):
    orders = ("forward",) if case["cohort"] == "control" else ("forward", "reverse")
    wanted = {
        f"{model}-{order}" for model in ("base", "wla1", "wla2") for order in orders
    }
    require(
        type(row) is dict
        and set(row) == {"cohort", "goal", "sha256", "samples", "sessions"}
        and type(row["samples"]) is int
        and all(row[k] == case[k] for k in ("cohort", "goal", "sha256", "samples"))
        and type(row["sessions"]) is dict
        and row["sessions"].keys() == wanted,
        "wk562_projection",
    )
    series = row["sessions"]
    n = case["samples"] // 1280
    for v in series.values():
        require(
            type(v) is dict
            and set(v) == {"desk", "rest", "complete"}
            and v["complete"] is True,
            "wk562_capture",
        )
        for k, bound in (("desk", n), ("rest", 3 * n)):
            values = v[k]
            require(
                type(values) is list
                and len(values) == len(_METERS)
                and all(type(x) is int and 0 <= x <= bound for x in values),
                "wk562_counts",
            )
        # No transfer of attribution across readers, traversal or rooms.
        require(v == series["base-forward"] and not any(v["rest"]), "wk562_drift")
    counts = dict(zip(_METERS, series["base-forward"]["desk"], strict=True))
    require(counts["primary_high"] == high, "wk562_phase")
    return counts


def _update(counter, phase, meters):
    high, loose, strong, pair = phase
    counter["waves"] += 1
    counter["primary"] += bool(high)
    counter["shifted40"] += loose
    counter["shifted60"] += strong
    counter["pair"] += pair
    counter["pair_without_primary"] += pair and not high
    if meters is None:
        return
    seen = bool(high or meters["extra_high"])
    published = bool(meters["published"])
    counter["observed"] += 1
    counter["published"] += published
    counter["pair_without_crossing"] += pair and not seen
    if not published:
        counter["absent"] += 1
        counter["without_crossing"] += not seen
        counter["crossing_without_detection"] += seen and not meters["detected"]
        counter["detected_without_selection"] += (
            bool(meters["detected"]) and not meters["selected"]
        )
        counter["selected_without_publication"] += bool(meters["selected"])
        counter["absent_shifted40"] += loose
        counter["absent_shifted60"] += strong
        counter["absent_pair"] += pair


def report(cases, forward, reverse, requests, controls=None):
    """Reject drift. Without WT307 controls, omit their publication metrics."""
    require(
        type(cases) is dict
        and len(cases) == sum(_SIZES.values())
        and Counter(c["cohort"] for c in cases.values()) == _SIZES,
        "wk562_bank",
    )
    for body in (forward, reverse):
        require(
            type(body) is bytes
            and len(body) <= 10 << 20
            and body.endswith(b"\n")
            and body.count(b"\n") == len(cases)
            and b"\r" not in body,
            "wk562_series",
        )
    lines = forward[:-1].split(b"\n")
    require(lines == reverse[:-1].split(b"\n")[::-1], "wk562_repeat")
    for table, control in ((requests, False), (controls, True)):
        if table is None and control:
            continue
        require(
            type(table) is dict
            and table.keys() == {"fields", "rows"}
            and table["fields"] == _METERS
            and type(table["rows"]) is dict
            and table["rows"].keys()
            == {k for k, c in cases.items() if (c["cohort"] == "control") == control},
            "wk562_table",
        )
    buckets = {name: Counter() for name in (*_SIZES, "reference_f02", "variant_f02")}
    for (name, case), line in zip(cases.items(), lines, strict=True):
        require(case["id"] == name, "wk562_identity")
        cohort = case["cohort"]
        phase = _pair(line, case)
        table = controls if cohort == "control" else requests
        meters = None if table is None else _meters(table["rows"][name], case, phase[0])
        _update(buckets[cohort], phase, meters)
        if cohort != "control" and case["goal"] == "f02":
            _update(buckets[cohort + "_f02"], phase, meters)
    require(
        buckets["reference_f02"]["waves"] == 6
        and buckets["variant_f02"]["waves"] == 22,
        "wk562_goals",
    )
    return {key: dict(value) for key, value in buckets.items()}

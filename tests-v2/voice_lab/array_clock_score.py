"""AR413-S. Aggregate a fixed synthetic clock experiment, never make a decision.

The caller checks the underlying waveforms, arrival and frame sequences,
crossings and AR380 masks. Only the unique published role supplies timing.
A positive margin is a retrospective bound before arbitration. It proves
neither physical synchrony nor delivery. Repetitions are counted as runs.
"""

from itertools import product
from typing import NamedTuple

from experiment import require

INDICES = (8, 10, 12, 200, 472, 474, 476, 912, 936, 938, 940, 1216)
CONTROLS = (200, 912, 1216)
CRITICAL = (936, 938, 940)
DELAYS = (0, 40, 240, 640, 800)
ARMS = ("plain", *(str(ms) for ms in DELAYS))
_RUNS = (1, 2)
_MAX_SKEW_NS = 40_000_000
_ROW = {"run", "index", "delay", "observe", "publications", "historical", "witnesses"}
_SAFETY = ("solo", "ambiguous", "clipped", "recovered")
_EVENT = {"role", "start", "samples", *_SAFETY}
_CLOCK = {"w", "mask", "margin_ns", "skew_ns"}
_COMPARISONS = ("historical", "plain", "zero", "run1")
_VETO = (
    "critical_lost",
    "source_objection",
    "signal_drift",
    "missing_clock",
    "missing_close",
    "nonpositive_margin",
    "skew_over_40",
    "unsupported",
    "vs_plain_changed",
    "vs_zero_changed",
    "vs_run1_changed",
)
_FLAGS = (
    "observed",
    "published",
    "unpublished",
    "single",
    "multiple",
    "source_published",
    "other_published",
    "protected",
    "source_objection",
    "source_hypothetical",
    "signal_drift",
    "clocked",
    "missing_clock",
    "margin_n",
    "missing_close",
    "nonpositive_margin",
    "tie_margin",
    "negative_margin",
    "skew_over_40",
    "eligible",
    "one",
    "two",
    "timely",
    "other_ineligible",
    "supported",
    "unsupported",
    "supported_two",
    "critical_kept",
    "critical_lost",
    *(
        f"vs_{ref}_{field}"
        for ref in _COMPARISONS
        for field in ("n", "count", "role", "safety", "interval", "changed")
    ),
    *(
        f"vs_{ref}_{field}"
        for ref in ("zero", "run1")
        for field in (
            "clock_n",
            "margin_n",
            "alignment_lost",
            "alignment_gained",
            "margin_lost",
            "margin_gained",
        )
    ),
)


class _Observation(NamedTuple):
    run: int
    index: int
    arm: str
    flags: set[str]
    publications: int
    clock: dict | None


def _shape(value, fields):
    return (
        type(value) is dict
        and all(type(k) is str for k in value)
        and value.keys() == fields
    )


def _validate(row):
    require(
        _shape(row, _ROW)
        and type(row["run"]) is int
        and row["run"] in _RUNS
        and type(row["index"]) is int
        and row["index"] in INDICES
        and type(row["delay"]) is int
        and row["delay"] in DELAYS
        and type(row["observe"]) is bool
        and (row["observe"] or not row["delay"]),
        "ar413s_row",
    )
    for events in (row["historical"], row["publications"]):
        require(type(events) is list, "ar413s_events")
        for e in events:
            require(
                _shape(e, _EVENT)
                and all(type(e[k]) is int for k in ("role", "start", "samples"))
                and 0 <= e["role"] < 4
                and e["start"] >= 0
                and e["start"] % 1280 == 0
                and 0 < e["samples"] <= 112000
                and e["samples"] % 640 == 0
                and all(type(e[k]) is bool for k in _SAFETY)
                and not (e["solo"] and (e["ambiguous"] or e["recovered"])),
                "ar413s_event",
            )
    clocks = row["witnesses"]
    require(
        type(clocks) is list and len(clocks) == (4 if row["observe"] else 0),
        "ar413s_witnesses",
    )
    for clock in clocks:
        if clock is not None:
            require(
                _shape(clock, _CLOCK)
                and type(clock["w"]) is int
                and clock["w"] >= 0
                and type(clock["mask"]) is int
                and clock["mask"] in (0, 1, 3, 7)
                and type(clock["skew_ns"]) is int
                and clock["skew_ns"] >= 0
                and (clock["margin_ns"] is None or type(clock["margin_ns"]) is int),
                "ar413s_clock",
            )


def _grid(rows):
    require(type(rows) is list and len(rows) == 144, "ar413s_size")
    grid, history = {}, {}
    for row in rows:
        _validate(row)
        i = row["index"]
        arm = str(row["delay"]) if row["observe"] else "plain"
        key = row["run"], i, arm
        require(key not in grid, "ar413s_calendar")
        require(
            history.setdefault(i, row["historical"]) == row["historical"],
            "ar413s_history",
        )
        grid[key] = row
    require(grid.keys() == set(product(_RUNS, INDICES, ARMS)), "ar413s_calendar")
    return grid


def _compare(flags, ref, events, prior):
    # Publication order matters. Count changes separately from differences
    # in comparable fields of the common prefix.
    prefix = "vs_" + ref + "_"
    flags.add(prefix + "n")
    if events != prior:
        flags.add(prefix + "changed")
    if len(events) != len(prior):
        flags.add(prefix + "count")
    for a, b in zip(events, prior, strict=False):
        if a["role"] != b["role"]:
            flags.add(prefix + "role")
        if (a["start"], a["samples"]) != (b["start"], b["samples"]):
            flags.add(prefix + "interval")
        if any(a[k] != b[k] for k in _SAFETY):
            flags.add(prefix + "safety")


def _signature(row):
    return [None if c is None else (c["w"], c["mask"]) for c in row["witnesses"]]


def _compare_clocks(flags, ref, row, prior):
    events = row["publications"]
    if len(events) != 1 or events != prior["publications"]:
        return
    role = events[0]["role"]
    a, b = (r["witnesses"][role] for r in (prior, row))
    if a is None or b is None or (a["w"], a["mask"]) != (b["w"], b["mask"]):
        return
    prefix = f"vs_{ref}_"
    flags.add(prefix + "clock_n")
    before, after = (c["skew_ns"] <= _MAX_SKEW_NS for c in (a, b))
    if before != after:
        flags.add(prefix + ("alignment_gained" if after else "alignment_lost"))
    if a["margin_ns"] is not None and b["margin_ns"] is not None:
        flags.add(prefix + "margin_n")
        before, after = (c["margin_ns"] > 0 for c in (a, b))
        if before != after:
            flags.add(prefix + ("margin_gained" if after else "margin_lost"))


def _clock(flags, event, clock):
    if clock is None:
        flags.add("missing_clock")
        return
    flags.add("clocked")
    mask = clock["mask"]
    for bit, name in ((1, "eligible"), (2, "one"), (4, "two")):
        if mask & bit:
            flags.add(name)
    if event["role"] != 0 and not mask:
        flags.add("other_ineligible")
    if clock["skew_ns"] > _MAX_SKEW_NS:
        flags.add("skew_over_40")
    margin = clock["margin_ns"]
    if margin is None:
        flags.add("missing_close")
        return
    flags.add("margin_n")
    if margin <= 0:
        flags.update(
            ("nonpositive_margin", "tie_margin" if margin == 0 else "negative_margin")
        )
        return
    flags.add("timely")
    if not flags.intersection(("protected", "other_ineligible", "skew_over_40")):
        flags.add("supported")
        if mask == 7:
            flags.add("supported_two")


def _observation(grid, run, i, arm):
    row = grid[run, i, arm]
    events = row["publications"]
    roles = {e["role"] for e in events}
    flags = {"published" if events else "unpublished"}
    if events:
        flags.add("single" if len(events) == 1 else "multiple")
    if 0 in roles:
        flags.add("source_published")
    if roles - {0}:
        flags.add("other_published")
    if any(e["clipped"] or e["recovered"] or e["ambiguous"] for e in events):
        flags.add("protected")
    _compare(flags, "historical", events, row["historical"])
    if run == 2:
        _compare(flags, "run1", events, grid[1, i, arm]["publications"])
    clock = None
    if row["observe"]:
        flags.add("observed")
        _compare(flags, "plain", events, grid[run, i, "plain"]["publications"])
        if run == 2:
            _compare_clocks(flags, "run1", row, grid[1, i, arm])
        if row["delay"]:
            _compare(flags, "zero", events, grid[run, i, "0"]["publications"])
            _compare_clocks(flags, "zero", row, grid[run, i, "0"])
        if _signature(row) != _signature(grid[1, i, "0"]):
            flags.add("signal_drift")
        source = row["witnesses"][0]
        if source is not None and source["mask"] == 7:
            flags.add("source_objection" if 0 in roles else "source_hypothetical")
        if len(events) == 1:
            clock = row["witnesses"][events[0]["role"]]
            _clock(flags, events[0], clock)
        if events and "supported" not in flags:
            flags.add("unsupported")
        if i in CRITICAL:
            kept = roles == {2} and "supported_two" in flags
            flags.add("critical_kept" if kept else "critical_lost")
    return _Observation(run, i, arm, flags, len(events), clock)


def _counts(rows):
    clocks = [row.clock for row in rows if row.clock is not None]
    margins = [c["margin_ns"] for c in clocks if c["margin_ns"] is not None]
    return dict(
        n=len(rows),
        publications=sum(row.publications for row in rows),
        margin_min_ns=min(margins, default=None),
        margin_max_ns=max(margins, default=None),
        skew_max_ns=max((c["skew_ns"] for c in clocks), default=None),
        **{name: sum(name in row.flags for row in rows) for name in _FLAGS},
    )


def _panel(rows):
    return {
        "all": _counts(rows),
        "requests": _counts([r for r in rows if r.index not in CONTROLS]),
        "controls": _counts([r for r in rows if r.index in CONTROLS]),
        "critical": _counts([r for r in rows if r.index in CRITICAL]),
        **{
            f"critical_{i}": _counts([r for r in rows if r.index == i])
            for i in CRITICAL
        },
    }


def _arms(rows):
    return {arm: _panel([r for r in rows if r.arm == arm]) for arm in ARMS}


def report(rows):
    """Return aggregate trial counts and the sorted union of vetoes.

    Compare every run with history, each observed run with its plain peer,
    and stress against observed zero delay. Only run 2 compares to run 1.
    A common shift of a repeated arm and its comparator also blocks
    comparability. Historical differences alone are descriptive.
    Signal drift is relative to run 1, observed zero delay for each index.
    Clock deltas require the same unique publication, W and mask. They
    count changes in alignment or strictly positive margin, not jitter.
    Plain trials have no clocks. Absent and multiple publications cannot
    supply a unique timing. Margin and skew extrema are null without data.
    Support requires a clean singleton with timely, aligned observations.
    A published other room must also be eligible. Only mask 7 supplies a
    double objection. A mask 7 for unpublished role 0 stays hypothetical.
    """
    grid = _grid(rows)
    observations = [_observation(grid, *key) for key in grid]
    total = _panel(observations)
    runs = {str(n): [r for r in observations if r.run == n] for n in _RUNS}
    return dict(
        total=total,
        by_run={run: _panel(batch) for run, batch in runs.items()},
        arms=_arms(observations),
        by_run_arm={run: _arms(batch) for run, batch in runs.items()},
        veto=sorted(name for name in _VETO if total["all"][name]),
    )

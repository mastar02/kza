"""KS820. Synthetic whole-wave alert diagnostics for the three GP1 arms.

The caller authenticates the BA1 manifest, traces and capture counters with
GP815. A vote never changes a capture or receives credit for admission.
The first clip end is a sample boundary, not a wall-clock publication time.
Crossings are inclusive native thresholds on whole-wave maxima. The peaks
need not coincide, and a low bank score can include unavailable frames.
Neither peak identifies why publication failed.
"""

import adapt_grid as grid
from experiment import Invalid, require
import function_journey as fj
import guard_pressure as gp
from name_cover import BANK_MIN, native_score

ARMS = ("normal", "strict", "cooldown")
GROUPS = ("all", "requests", "f02", "controls", "unnamed")
CROSSINGS = ("neither", "primary_only", "secondary_only", "both")
PAST, THROUGH = 3, 13


def _groups(cases, votes):
    require(
        type(cases) is dict
        and cases
        and type(votes) is dict
        and cases.keys() == votes.keys()
        and all(type(k) is str for k in votes)
        and len({c["split"] for c in cases.values()}) == 1,
        "ks820_inventory",
    )
    groups = {name: set() for name in GROUPS}
    for key, case in cases.items():
        require(
            type(key) is str
            and type(case) is dict
            and case["id"] == key
            and all(type(case.get(k)) is int for k in ("samples", "onset", "end"))
            and case["samples"] % grid.FRAME == 0
            and 0 <= case["onset"] < case["end"] <= case["samples"],
            "ks820_marks",
        )
        annotation = fj._annotation(case)
        request = annotation["cohort"] != "control"
        require(
            case["request"] is request
            and type(case["named"]) is bool
            and (not request or case["named"]),
            "ks820_class",
        )
        groups["all"].add(key)
        groups["requests" if request else "controls"].add(key)
        if annotation["goal"] == "f02":
            groups["f02"].add(key)
        if not case["named"]:
            groups["unnamed"].add(key)
        vote = votes[key]
        require(type(vote) is dict and vote.keys() == {"vad", "alert"}, "ks820_vote")
        f, tick = vote["vad"], vote["alert"]
        frames = case["samples"] // grid.FRAME
        require(f is None or type(f) is int and 0 <= f < frames, "ks820_vad")
        require(
            tick is None
            or type(tick) is int
            and f is not None
            and tick == f + THROUGH <= frames,
            "ks820_alert",
        )
    return groups


def _crossings(cases, run):
    require(type(run) is dict and run.keys() == {"original", *ARMS}, "ks820_arms")
    crossings = {name: set() for name in CROSSINGS}
    for arm in ("original", *ARMS):
        events = run[arm]
        require(type(events) is dict, "ks820_arms")
        gp.inputs.validate_events(events, cases)
        for key, event in events.items():
            require(key == event["id"], "ks820_identity")
            if arm == "original":
                continue
            require(
                gp.binder.same(
                    [t[:2] for t in event["trace"]],
                    [t[:2] for t in run["original"][key]["trace"]],
                ),
                "ks820_trace",
            )
            if arm == "normal":
                primary = native_score(event["peak"]) >= gp.FLOOR[0]
                bank = native_score(event["secondary"]) >= BANK_MIN
                crossings[CROSSINGS[int(primary) + 2 * int(bank)]].add(key)
    return crossings


def _states(cases, votes):
    states = grid._states(cases, "alert", cases, votes)
    silent = set(cases) - states["any"]
    empty = {k for k in silent if votes[k]["vad"] is None}
    short = {
        k
        for k in silent - empty
        if votes[k]["vad"] + THROUGH > cases[k]["samples"] // grid.FRAME
    }
    return dict(
        states,
        no_alert=silent,
        no_vad=empty,
        short=short,
        complete_no_alert=silent - empty - short,
    )


def _counts(keys, states):
    return dict(n=len(keys), **{k: len(keys & v) for k, v in states.items()})


def _window(keys, cases, votes):
    onset = full = padded = 0
    missing = []
    for k in keys:
        f = votes[k]["vad"]
        start = max(f - PAST, 0) * grid.FRAME
        end = votes[k]["alert"] * grid.FRAME
        covered = start <= cases[k]["onset"] < end
        gap = max(0, cases[k]["end"] - end)
        onset += covered
        full += covered and gap == 0
        padded += f < PAST
        if gap:
            missing.append(gap)
    return dict(
        n=len(keys),
        onset_covered=onset,
        end_covered=len(keys) - len(missing),
        full=full,
        left_padded=padded,
        missing_end=len(missing),
        missing_end_samples=sum(missing),
        max_missing_end_samples=max(missing, default=0),
    )


def _panel(keys, events, cases, votes, states, crossings):
    published = {k for k in keys if events[k]["clips"]}
    absent = keys - published
    offsets = [
        votes[k]["alert"] * grid.FRAME - events[k]["clips"][0]["end"]
        for k in published & states["any"]
    ]
    return dict(
        n=len(keys),
        published=dict(
            _counts(published, states),
            before_first_end=sum(d < 0 for d in offsets),
            equal_first_end=offsets.count(0),
            after_first_end=sum(d > 0 for d in offsets),
        ),
        absent=dict(
            _counts(absent, states),
            crossings={
                name: _counts(absent & band, states) for name, band in crossings.items()
            },
            timely_window=_window(absent & states["timely"], cases, votes),
        ),
    )


def report(cases, run, votes):
    """Return arm → group → published/absent counts for one sealed split.

    no_alert comprises no_vad, short and complete_no_alert. The window
    [max(0, f-3), f+13) measures coverage only for timely absent alerts.
    Missing-end sample totals and maxima include only positive deficits.
    """
    try:
        groups = _groups(cases, votes)
        crossings = _crossings(cases, run)
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError, IndexError):
        raise Invalid("ks820_input") from None
    states = _states(cases, votes)
    return {
        arm: {
            name: _panel(keys, run[arm], cases, votes, states, crossings)
            for name, keys in groups.items()
        }
        for arm in ARMS
    }

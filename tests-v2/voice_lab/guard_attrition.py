"""GP803. Paired observations on one sealed GP800 synthetic split.

Only the three current arms enter the partitions. The original GP1 is a
historical drift check. Counts are waves, including guarded (at least one
blocked primary frame) and multiple (more than one publication). A dropped
event may precede selection. Neither a counter nor a trace maximum proves
the cause of a missing publication.

Crossing bands use whole-wave binary32 maxima on the common clock. They
need not occur on the same frame. The bank starts at 0.55 and cooldown
requires 0.85 even for it. A zero can include an unavailable score.
GP1 does not enable P12, so its 0.90 threshold does not apply here.
"""

from collections import Counter

from experiment import require
import function_journey as fj
import guard_pressure as gp
import guard_pressure_score as pressure
import guard_takeover as gt
from name_cover import BANK_MIN, native_score
from wake_evidence import _coverage

_ARMS = ("normal", "strict", "cooldown")
_STATES = ("no_detection", "detected_only", "selected_only", "published")
_PRIMARY = ("below_40", "40_to_45", "45_to_85", "at_least_85")
_BANK = ("below_55", "55_to_85", "at_least_85")
_FIRST = (
    "primary",
    "secondary",
    "full",
    "late",
    "late_over_100ms",
    "early_end",
    "disjoint",
    "cut",
)


def _view(case, event, arm):
    clips = event["clips"]
    # GP1 read_events enforces these bounds on disk. Recheck them on the
    # in-memory counters used for staging. Further rejections can tighten gates.
    primary = gp.FLOOR[gp.ARMS[arm]]
    bank = max(primary, BANK_MIN)
    # Short decimal traces use the same native comparisons as _bands.
    possible = blockable = 0
    for p, b, _ in event["trace"]:
        score = native_score(p)
        possible += score >= primary or native_score(b) >= bank
        blockable += gp.FLOOR[0] <= score < gp.FLOOR[9]
    require(
        event["selected"] <= len(clips) + event["dropped"]
        and event["selected"] + event["no_speech"] + event["incomplete"]
        <= event["detected"]
        <= possible
        and event["guard"] <= blockable,
        "gp803_counts",
    )
    if clips:
        state = "published"
        clip = clips[0]
        first = dict(
            _coverage(case, event),
            primary=clip["kind"] == 1,
            secondary=clip["kind"] == 5,
            cut=clip["leading_speech_cut"],
            late_over_100ms=pressure.late(
                case, (clip["start"], clip["end"], clip["kind"])
            ),
        )
    else:
        first = {}
        if event["selected"]:
            state = "selected_only"
        elif event["detected"]:
            state = "detected_only"
        else:
            state = "no_detection"
    return dict(
        state=state,
        first=first,
        guarded=bool(event["guard"]),
        multiple=len(clips) > 1,
        dropped=bool(event["dropped"]),
        no_speech=bool(event["no_speech"]),
        incomplete=bool(event["incomplete"]),
    )


def _bands(event):
    primary, bank = native_score(event["peak"]), native_score(event["secondary"])
    return (
        _PRIMARY[sum(primary >= gp.FLOOR[n] for n in (0, 3, 9))],
        _BANK[sum(bank >= floor for floor in (BANK_MIN, gp.FLOOR[9]))],
    )


def _arm(events):
    states = Counter(e["state"] for e in events)
    return dict(
        states={s: states[s] for s in _STATES},
        first={k: sum(e["first"].get(k, 0) for e in events) for k in _FIRST},
        **{
            k: sum(e[k] for e in events)
            for k in ("guarded", "multiple", "dropped", "no_speech", "incomplete")
        },
    )


def _slice(rows, arms):
    counts = Counter(r["bands"] for r in rows)
    return dict(
        n=len(rows),
        crossings={p: {b: counts[p, b] for b in _BANK} for p in _PRIMARY},
        arms={arm: _arm([r[arm] for r in rows]) for arm in arms},
    )


def _pair(rows, arm):
    pairs = [(r, r["normal"], r[arm]) for r in rows]
    transitions = Counter((a["state"], b["state"]) for _, a, b in pairs)
    published = pressure.paired(pairs, lambda e: e["first"])
    groups = {"lost": [], "gained": [], "neither": []}
    for row, a, b in pairs:
        if not b["first"]:
            groups["lost" if a["first"] else "neither"].append(row)
        elif not a["first"]:
            groups["gained"].append(row)
    net = published["gained"] - published["lost"]
    return dict(
        published=published,
        first_full=pressure.paired(pairs, lambda e: e["first"].get("full", False)),
        net_gain=max(net, 0),
        net_loss=max(-net, 0),
        transitions={s: {t: transitions[s, t] for t in _STATES} for s in _STATES},
        **{key: _slice(group, ("normal", arm)) for key, group in groups.items()},
    )


def _panel(rows):
    never = [r for r in rows if not any(r[arm]["first"] for arm in _ARMS)]
    return dict(
        _slice(rows, _ARMS),
        vs_normal={arm: _pair(rows, arm) for arm in _ARMS[1:]},
        never=_slice(never, _ARMS),
    )


def report(cases, run):
    """Consume guard_takeover.load output. Source and seal checks stay upstream.

    lost/gained/neither are relative to Normal for the given arm. never
    means no publication in any current arm. Every matrix includes empty
    cells. Full means first-clip coverage of [onset, end) irrespective of
    the separate cut flag. No arm, order or later clip repairs another.
    """
    validation = gt.report(cases, run, run)
    groups = {k: [] for k in validation["groups"]["normal"]}
    for key, case in cases.items():
        require(
            all(type(case.get(k)) is int for k in ("onset", "end", "samples"))
            and 0 <= case["onset"] < case["end"] <= case["samples"],
            "gp803_marks",
        )
        row = {arm: _view(case, run[arm][key], arm) for arm in _ARMS}
        row["bands"] = _bands(run["normal"][key])
        groups["all"].append(row)
        groups["requests" if case["request"] else "controls"].append(row)
        if fj._annotation(case)["goal"] == "f02":
            groups["f02"].append(row)
        if not case["named"]:
            groups["unnamed"].append(row)
    return dict(
        historical_drift=validation["historical"]["base"]["changed"],
        groups={k: _panel(rows) for k, rows in groups.items()},
    )

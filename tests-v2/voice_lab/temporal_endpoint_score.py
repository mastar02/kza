"""HX859. Paired synthetic BA1 captures for one guard mode and pulse arm.

A pulse or detection is not a delivery, admission or action. The caller
authenticates the inventory, complete clocks, unique PCM intervals and
repetitions. Clip identity includes the shadow and excludes only shadow_ms.
The ordinary traces do not say which path caused a publication.
"""

from collections import Counter
from typing import get_args

import bridge_proof_inputs as inputs
from corpus import EFFECTS
from experiment import Invalid, require
import function_journey as fj
import guard_takeover as gt
from name_cover import BANK_MIN, native_score
from wake_evidence import _coverage

_GROUPS = (
    "all",
    "requests",
    "actions",
    "off",
    "f02",
    "controls",
    "unnamed",
    "named_controls",
    *get_args(fj.Control),
)


def _groups(key, case):
    require(
        type(case) is dict
        and case["id"] == key
        and all(type(case[k]) is int for k in ("samples", "onset", "end"))
        and 0 <= case["onset"] < case["end"] <= case["samples"],
        "hx859_marks",
    )
    labels = fj._annotation(case)
    request = labels["cohort"] != "control"
    require(
        case["request"] is request
        and type(case["named"]) is bool
        and (not request or case["named"])
        and case["action"] is (case["expected"] in EFFECTS)
        and all(case.get(k, v) == v for k, v in labels.items()),
        "hx859_role",
    )
    if not request:
        return (
            "all",
            "controls",
            "named_controls" if case["named"] else "unnamed",
            labels["control"],
        )
    groups = ["all", "requests"]
    if case["action"]:
        groups.append("actions")
    if case["expected"] in ("off", "room_off"):
        groups.append("off")
    if labels["goal"] == "f02":
        groups.append("f02")
    return groups


def _side(case, event):
    clips = event["clips"]
    onset = end = full = disjoint = cut = False
    if clips:
        first = clips[0]
        start, stop = first["start"], first["end"]
        onset = start <= case["onset"] < stop
        end = start < case["end"] <= stop
        overlap = max(start, case["onset"]) < min(stop, case["end"])
        span = _coverage(case, event)
        require(
            type(span) is dict
            and span.keys() == {"full", "late", "early_end", "disjoint"}
            and span["full"] is (onset and end)
            and span["late"] is (start > case["onset"])
            and span["early_end"] is (stop < case["end"])
            and span["disjoint"] is (not overlap),
            "hx859_coverage",
        )
        full, disjoint = span["full"], span["disjoint"]
        cut = first["leading_speech_cut"]
    return dict(
        **{k: bool(event[k]) for k in inputs.COUNTERS},
        **{"total_" + k: event[k] for k in inputs.COUNTERS},
        primary_crossed=native_score(event["peak"]) >= gt.gp.FLOOR[0],
        secondary_crossed=native_score(event["secondary"]) >= BANK_MIN,
        no_detection=not event["detected"],
        detected_only=bool(event["detected"] and not event["selected"]),
        selected_only=bool(event["selected"] and not clips),
        published=bool(clips),
        unpublished=not clips,
        publications=len(clips),
        multiple=len(clips) > 1,
        onset=onset,
        end=end,
        full=full,
        disjoint=disjoint,
        cut=cut,
    )


def _delta(left, right):
    """Match repeated identities with multiplicity, retaining ordinal evidence."""
    before, after = Counter(left), Counter(right)
    added, lost = (after - before).total(), (before - after).total()
    common = min(len(left), len(right))
    return dict(
        clip_changed=left != right,
        first_changed=bool(common and left[0] != right[0]),
        displaced=left[:common] != right[:common],
        reordered=left != right and before == after,
        added_clips=added,
        lost_clips=lost,
        substituted=bool(added and lost),
        competitor=bool(added and len(right) > added),
        duplicate=bool(added and len(right) > 1),
    )


def _position(case, a, b, tick):
    require(
        tick is None or type(tick) is int and 1 <= tick <= a["frames"],
        "hx859_pulse",
    )
    require(
        a["id"] == b["id"] == case["id"]
        and inputs.binder.same(
            [t[:2] for t in a["trace"]], [t[:2] for t in b["trace"]]
        ),
        "hx859_identity",
    )
    left, right = _side(case, a), _side(case, b)
    change = _delta(gt._keys(a), gt._keys(b))
    changed = change["clip_changed"] or any(a[k] != b[k] for k in inputs.COUNTERS)
    require(tick is not None or not changed, "hx859_parity")
    gained = not left["published"] and right["published"]
    pair = dict(
        n=1,
        pulsed=tick is not None,
        changed=changed,
        **change,
        detected_gained=not left["detected"] and right["detected"],
        detected_lost=left["detected"] and not right["detected"],
        selected_gained=not left["selected"] and right["selected"],
        selected_lost=left["selected"] and not right["selected"],
        detected_increased=a["detected"] < b["detected"],
        selected_increased=a["selected"] < b["selected"],
        detected_decreased=a["detected"] > b["detected"],
        selected_decreased=a["selected"] > b["selected"],
        gained=gained,
        lost=left["published"] and not right["published"],
        both=left["published"] and right["published"],
        neither=left["unpublished"] and right["unpublished"],
        gained_full=gained and right["full"],
        gained_full_uncut=gained and right["full"] and not right["cut"],
        full_lost=left["full"] and not right["full"],
    )
    veto = dict(
        unnamed_pulse=not case["named"] and tick is not None,
        unnamed_detection=not case["named"] and pair["detected_increased"],
        unnamed_selection=not case["named"] and pair["selected_increased"],
        control_publication=not case["request"] and change["added_clips"] > 0,
        lost_clip=change["lost_clips"] > 0,
        **{
            k: pair[k]
            for k in (
                "displaced",
                "competitor",
                "duplicate",
                "detected_decreased",
                "selected_decreased",
            )
        },
    )
    return dict(pair=pair, base=left, trial=right, veto=veto)


def _panel(rows, schema):
    def counts(section):
        return {k: sum(r[section][k] for r in rows) for k in schema[section]}

    return dict(
        counts("pair"),
        base=counts("base"),
        trial=counts("trial"),
        veto={k: n for k, n in counts("veto").items() if n},
    )


def report(cases, base, trial, pulses):
    """Count waves once per group and split them by effective pulse presence.

    Coverage is geometric on the first clip only, separate from the cut flag.
    gained_full needs no publication at baseline. A competitor adds a clip
    alongside a retained one. A duplicate has multiple trial publications
    including an addition. Displacement compares every shared ordinal.
    Counts are waves except publications, *_clips and total_* event sums.
    Detection and selection gains/losses concern first presence. Increases
    and decreases count each wave with a change in multiplicity once. Any
    decrease vetoes, as does any increase on unnamed controls. Nonexclusive
    veto reasons are positive wave counts. The caller checks gains and KS840.
    """
    require(
        type(cases) is dict
        and cases
        and all(
            type(d) is dict
            and list(d) == list(cases)
            and all(type(k) is str for k in d)
            for d in (cases, base, trial, pulses)
        ),
        "hx859_inventory",
    )
    # Only translate malformed input at the GP789 and FJ1 decoding boundary.
    try:
        for events in (base, trial):
            inputs.validate_events(events, cases)
        labels = {key: _groups(key, case) for key, case in cases.items()}
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError):
        raise Invalid("hx859_input") from None

    groups = {name: [] for name in _GROUPS}
    for key, case in cases.items():
        row = _position(case, base[key], trial[key], pulses[key])
        for name in labels[key]:
            groups[name].append(row)
    schema = groups["all"][0]
    return {
        name: dict(
            _panel(rows, schema),
            with_pulse=_panel([r for r in rows if r["pair"]["pulsed"]], schema),
            without_pulse=_panel([r for r in rows if not r["pair"]["pulsed"]], schema),
        )
        for name, rows in groups.items()
    }

"""BA15-C. Compare two authenticated synthetic passes, never actions or ASR.

The caller seals the complete grid, recipes, waveforms and clocks. Invocation
is a property of the script. Only the native meter can attest a probe check.
"""

import bridge_proof_inputs as capture
import live_compare as live
import measure
from bridge_proof import native
from experiment import Invalid, require
from pair_safety_observe import coverage

_CATEGORIES = ("request", "negated", "cancelled", "quoted", "confusable", "omitted")
_PROFILES = ("near", "far", "pause", "overlap")
_GOALS = ("off",) * 4 + (
    "on",
    "on",
    "room_off",
    "room_on",
    "yellow",
    "forty",
    "time",
    "state",
)
_GEOMETRY = (
    "ordinary_crossing_waves",
    "detected_waves",
    "selected_waves",
    "complete",
    "partial",
    "missed",
    "prefix_cut",
    "suffix_cut",
    "leading_speech_cut",
)


def _labels(cases):
    split = next(iter(cases.values()))["split"]
    for key, c in cases.items():
        measure.check_case(key, c)
        require(
            c["id"] == key
            and c["split"] == split
            and all(type(c[k]) is int for k in ("samples", "onset", "end"))
            and bool(measure.words(c["text"])),
            "addressed_labels",
        )
        if split != "blind":
            require(
                "suite" not in c
                and c["expected"]
                in (*_GOALS, "none", "temperature", "ask_climate", "ask_scene"),
                "addressed_suite",
            )
            continue
        v, item, pair, profile = c["voice_index"], c["item"], c["pair"], c["profile"]
        require(
            c["suite"] == "ba15"
            and all(type(n) is int for n in (v, item, pair))
            and 0 <= v < 4
            and 0 <= item < 72
            and pair == item % 12
            and c["category"] == _CATEGORIES[item // 12]
            and c["named"] == (item < 36)
            and c["expected"] == (_GOALS[pair] if item < 12 else "none")
            and profile in _PROFILES
            and key == f"blind-{40+v}-{item:03d}-{_PROFILES.index(profile)}",
            "addressed_grid",
        )
    return split


def _geometry(c, event, stats):
    # The trace excludes the subordinate probe. Its attempted checks are
    # counted separately, even on WAVs with no ordinary threshold crossing.
    stats.update(dict.fromkeys(_GEOMETRY, 0))
    primary = native(event["peak"]) >= event["threshold"]
    bank = native(event["secondary"]) >= native(0.55)
    stats["ordinary_crossing_waves"] = int(primary or bank)
    stats["detected_waves"] = int(event["detected"] > 0)
    stats["selected_waves"] = int(event["selected"] > 0)
    # Bounds are half-open. A publication may omit both ends or miss
    # all speech. Neither bound says which words the recognizer lost.
    for clip in event["clips"]:
        shape = coverage((c["onset"], c["end"]), clip)["state"]
        stats[shape] += 1
        stats["prefix_cut"] += clip["start"] > c["onset"]
        stats["suffix_cut"] += clip["end"] < c["end"]
        stats["leading_speech_cut"] += clip["leading_speech_cut"]


def _cohort():
    group = live._cohort()
    for arm in live._ARMS:
        group[arm].update(dict.fromkeys(_GEOMETRY, 0))
    return group


def _add(group, wave):
    group["waves"] += 1
    for block in (*live._ARMS, "ba7"):
        for field, value in wave[block].items():
            group[block][field] += value


def _details(cases, run, meters, split, summary):
    summary.update(named_controls=_cohort(), unnamed_controls=_cohort())
    if split == "blind":
        summary.update(by_category={}, by_voice={}, by_profile={})
    for i, (key, c) in enumerate(cases.items()):
        if split != "blind" and c["request"]:
            continue
        # Reuse the complete BA14 per-wave witness, including literal vetoes
        # vs actual removals. The full inventory has already passed compare().
        row = {a: {key: events[key]} for a, events in run.items()}
        meter = {a: [rows[i]] for a, rows in meters.items()}
        detail, _ = live._pass({key: c}, row, meter)
        wave = detail["requests" if c["request"] else "controls"]
        for arm in live._ARMS:
            _geometry(c, run[arm][key], wave[arm])
        if not c["request"]:
            _add(summary["named_controls" if c["named"] else "unnamed_controls"], wave)
        if split == "blind":
            category = c["category"]
            for groups in (
                summary["by_category"],
                summary["by_voice"].setdefault(str(c["voice_index"]), {}),
                summary["by_profile"].setdefault(c["profile"], {}),
            ):
                if category not in groups:
                    groups[category] = _cohort()
                _add(groups[category], wave)


def compare(cases, runs, meters):
    """Keep BA14's audit and both passes separate, reporting only closed labels.

    Each BA15 voice and profile is split by category. These are overlapping
    views of the same waves. Cut counts are per publication. A meter check is
    a new opportunity even if there was no publication in either probe arm.
    """
    try:
        live._inventory(cases, runs, meters)
        split = _labels(cases)
        for run in runs:
            for events in run.values():
                capture.validate_events(events, cases)
        result = live.compare(cases, runs, meters)
        reasons = set(result["vetoes"])
        for run, meter, summary in zip(runs, meters, result["passes"], strict=True):
            _details(cases, run, meter, split, summary)
            if any(summary["controls"][a]["checked"] for a in live._SCREEN):
                reasons.add("internal_control")
            if any(summary["unnamed_controls"][a]["checked"] for a in live._SCREEN):
                reasons.add("unaddressed_check")
            requests = summary["requests"]
            if any(summary[g]["veto"]["missing"] for g in ("requests", "controls")):
                reasons.add("lost_publication")
            if (
                split != "guard"
                and requests["veto"]["deliveries"] <= requests["current"]["deliveries"]
            ):
                reasons.add("no_delivery_gain")
        return result | dict(vetoes=sorted(reasons))
    except (
        AttributeError,
        IndexError,
        KeyError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
    ):
        raise Invalid("addressed_evidence") from None

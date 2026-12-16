"""AC5. Paired acoustic and lexical changes on frozen synthetic publications.

The activity-only rule runs once per distinct interval and level. Text and
labels enter only after that choice. Count every publication in its own arm,
including repeated coordinates. Wave counts use the union of source waves.
No result constitutes a decision about an appliance or permission to deploy.
"""

from collections import Counter
from typing import NamedTuple

import measure
import q17_score as q17
import rate_views as rate
import spanish_adapter_inputs as inputs
import spanish_adapter_score as sc
import tdt_score as td
from experiment import Invalid, require
from hybrid_run import encode, sha

LEVELS = ("native", "quiet")
PROFILES = ("neutral", "peak", "hp100")
GRID = {"ks2": (79, 141, 164), "lq1": (113, 186, 213), "ma1": (337, 510, 598)}
INDICES = "84a1ec74fbd54dc16b3c84d1e64dbc38daf4e122ea17c5a55fa6afebff519ccd"
FLAGS = ("three_voiced",) + tuple(
    f for f in td.FLAGS if f not in ("turbo_agreement", "both_empty")
)
ALERTS = (
    "lost_exact_request",
    "lost_request_name",
    "new_exposed",
    "new_control_as_literal",
    "new_negation_dropped",
    "new_opposite",
)


class Reading(NamedTuple):
    flags: frozenset[str]
    errors: int
    missing: Counter


class Publication(NamedTuple):
    wave: int
    complete: bool
    words: int
    selected: str
    views: dict[str, Reading]


def _choose(profiles):
    """Prefer the neutral view at three VAD votes, even if nonconsecutive."""
    if profiles["neutral"][1] >= 3:
        return "neutral"
    eligible = {}
    for p in ("peak", "hp100"):
        _, voiced, strong, longest = profiles[p]
        if voiced >= 3 and longest >= 3:
            eligible[p] = longest, strong, voiced
    # max keeps the first occurrence (peak) on a full tie.
    return max(eligible, key=eligible.get, default="neutral")


def _grid(views):
    require(
        type(views) is dict
        and views.keys() == set(LEVELS)
        and all(type(v) is dict and v.keys() == set(PROFILES) for v in views.values()),
        "ac5_views",
    )
    return (x for level in views.values() for x in level.values())


def _selections(activity):
    require(
        type(activity) is dict
        and len(activity) == 975
        and all(type(i) is int for i in activity)
        and sha(encode(sorted(activity))) == INDICES,
        "ac5_indices",
    )
    chosen = {level: {} for level in LEVELS}
    for i, views in activity.items():
        frames = None
        for counts in _grid(views):
            require(
                type(counts) is tuple
                and len(counts) == 4
                and all(type(v) is int for v in counts),
                "ac5_counts",
            )
            n, voiced, strong, longest = counts
            require(
                29 <= n <= 74
                and (frames is None or n == frames)
                and 0 <= longest <= strong <= voiced <= n
                and strong <= longest * (n - strong + 1),
                "ac5_activity",
            )
            frames = n
        for level in LEVELS:
            chosen[level][i] = _choose(views[level])
    return chosen


def _inventory(rows, readings, activity):
    require(
        type(rows) is tuple
        and type(readings) is dict
        and readings.keys() == activity.keys()
        and all(type(i) is int for i in readings)
        and all(type(s) is str for v in readings.values() for s in _grid(v)),
        "ac5_readings",
    )
    inputs._check_rows(rows, 2119)
    banks = {suite: [] for suite in GRID}
    seen = set()
    for row in rows:
        banks[row["suite"]].append(row)
        for arm in q17.ARMS:
            require(type(row[arm]) is list, "ac5_arm")
            for clip in row[arm]:
                i = clip["index"]
                require(
                    type(clip) is dict
                    and type(i) is int
                    and i != row["whole"]
                    and type(clip["kind"]) is int
                    and clip["kind"] in (1, 5)
                    and type(clip["complete"]) is bool
                    and type(clip["shadow"]) is type(clip["turbo"]) is str
                    and readings[i]["native"]["neutral"] == clip["turbo"],
                    "ac5_clip",
                )
                seen.add(i)
    require(seen == readings.keys(), "ac5_bindings")
    for suite, waves in banks.items():
        counts = [sum(len(r[a]) for r in waves) for a in q17.ARMS]
        indices = {c["index"] for r in waves for a in q17.ARMS for c in r[a]}
        require((*counts, len(indices)) == GRID[suite], "ac5_grid")
    return banks


def _publication(row, clip, readings, activity, selected, level):
    """Use TD1's Q17 normalization, explicit initial name and plural probes.

    Ignore punctuation, case and acute accents, retain ñ and normalize 40%.
    Negation, polarity and repeated-verb probes describe word sequences only.
    Even a partial clip is compared to the whole phrase, in its own stratum.
    """
    i = clip["index"]
    ref = tuple(measure.words(row["text"]))
    required = Counter(rate.markers(ref))
    turbo = tuple(measure.words(clip["turbo"]))
    views = {}
    for p in PROFILES:
        tokens = tuple(measure.words(readings[i][level][p]))
        flags = td._flags(row["request"], ref, tokens, turbo)
        if activity[i][level][p][1] >= 3:
            flags = flags | {"three_voiced"}
        views[p] = Reading(
            flags,
            measure.edits(ref, tokens),
            required - Counter(rate.markers(tokens)),
        )
    views["selected"] = views[selected[i]]
    return Publication(row["whole"], clip["complete"], len(ref), selected[i], views)


def _groups(rows):
    groups = {
        k: set()
        for k in ("requests", "controls", "off_literal", "off_literal_controls")
    }
    for r in rows:
        request = r["request"]
        groups["requests" if request else "controls"].add(r["whole"])
        if r["pair"] == sc.LITERAL_PAIR[r["suite"]]:
            require(
                not request or tuple(measure.words(r["text"])) == q17.literal.LITERAL,
                "ac5_literal",
            )
            groups["off_literal" if request else "off_literal_controls"].add(r["whole"])
    return groups


def _coverage(waves, pubs):
    counts = Counter(p.wave for p in pubs)
    full = {p.wave for p in pubs if p.complete}
    partial = {p.wave for p in pubs if not p.complete}
    complete = sum(p.complete for p in pubs)
    return dict(
        waves=len(waves),
        unpublished=len(waves) - len(counts),
        published=len(counts),
        multiple=sum(n > 1 for n in counts.values()),
        with_complete=len(full),
        with_partial=len(partial),
        partial_only=len(partial - full),
        publications=len(pubs),
        complete_publications=complete,
        partial_publications=len(pubs) - complete,
    )


def _changes(pubs, profile):
    base = [p.views["neutral"] for p in pubs]
    tested = [p.views[profile] for p in pubs]
    old, new = ([v.flags for v in method] for method in (base, tested))
    changes = q17._change(old, new, FLAGS)
    up = [i for i in range(len(pubs)) if "three_voiced" in new[i] - old[i]]
    delta = [tested[i].errors - base[i].errors for i in up]
    require(len(up) == changes["gained"]["three_voiced"], "ac5_crossings")
    before, after = (sum(v.errors for v in method) for method in (base, tested))
    return dict(
        publications=len(pubs),
        waves=len({p.wave for p in pubs}),
        reference_words=sum(p.words for p in pubs),
        base=dict(word_errors=before, **q17._counts(old, FLAGS)),
        candidate=dict(word_errors=after, **q17._counts(new, FLAGS)),
        word_errors_delta=after - before,
        gained=changes["gained"],
        lost=changes["lost"],
        crossed_up=dict(
            publications=len(up),
            waves=len({pubs[i].wave for i in up}),
            fewer_errors=sum(d < 0 for d in delta),
            equal_errors=delta.count(0),
            more_errors=sum(d > 0 for d in delta),
            gained_exact=sum("exact" in new[i] - old[i] for i in up),
            lost_exact=sum("exact" in old[i] - new[i] for i in up),
        ),
    )


def _alerts(pubs, requests):
    """Changes on each selected delivery, never a difference of totals."""
    flags = {name: [] for name in (*ALERTS, "any")}
    for p in pubs:
        a, b = p.views["neutral"], p.views["selected"]
        lost, gained = a.flags - b.flags, b.flags - a.flags
        reasons = set()
        if p.wave in requests:
            if "exact" in lost:
                reasons.add("lost_exact_request")
            if "initial_nexa" in lost:
                reasons.add("lost_request_name")
        for f in ("exposed", "control_as_literal", "opposite"):
            if f in gained:
                reasons.add("new_" + f)
        # Losing another marker is a new risk even if one already was missing.
        if b.missing - a.missing:
            reasons.add("new_negation_dropped")
        if reasons:
            for key in reasons | {"any"}:
                flags[key].append(p.wave)
    return {k: dict(publications=len(w), waves=len(set(w))) for k, w in flags.items()}


def _frequencies(profiles):
    counts = Counter(profiles)
    return {p: counts[p] for p in PROFILES}


def _summary(waves, pubs):
    groups = _groups(waves)
    coverage = {}
    comparisons = {p: {} for p in ("peak", "hp100", "selected")}
    for label, keys in groups.items():
        subset = [p for p in pubs if p.wave in keys]
        coverage[label] = _coverage(keys, subset)
        for profile, out in comparisons.items():
            out[label] = {
                size: _changes([p for p in subset if p.complete == full], profile)
                for size, full in (("complete", True), ("partial", False))
            }
    alerts = _alerts(pubs, groups["requests"])
    reasons = [k for k in ALERTS if alerts[k]["publications"]]
    return dict(
        waves=len(waves),
        publications=len(pubs),
        coverage=coverage,
        selection=_frequencies(p.selected for p in pubs),
        comparisons=comparisons,
        alerts=alerts,
        blocked_by=reasons,
    )


def _level(rows, banks, readings, activity, selected, level):
    reports, all_pubs, reasons = {}, [], set()
    for suite, waves in banks.items():
        reports[suite] = {}
        for arm in q17.ARMS:
            pubs = [
                _publication(r, c, readings, activity, selected, level)
                for r in waves
                for c in r[arm]
            ]
            all_pubs.extend(pubs)
            result = reports[suite][arm] = _summary(waves, pubs)
            full = result["comparisons"]["selected"]["requests"]["complete"]
            if full["word_errors_delta"] > 0:
                result["blocked_by"].append("more_request_errors")
            reasons.update(result["blocked_by"])
    total = _summary(rows, all_pubs)
    literal = total["comparisons"]["selected"]["off_literal"]["complete"]
    if level == "quiet" and literal["candidate"]["exact"] <= literal["base"]["exact"]:
        reasons.add("no_quiet_off_literal_gain")
    total["blocked_by"] = sorted(reasons)
    return dict(
        selected_indices=_frequencies(selected.values()),
        banks=reports,
        total=total,
        blocked_by=sorted(reasons),
    )


def summarize(rows, readings, activity) -> dict:
    """Compare all 1,366 occurrences from 975 intervals. Never count whole WAVs.

    Only the selection sets alerts. Error totals cannot compensate across arms
    or banks. The required quiet gain is in exact complete literal requests.
    Exposure and loss vetoes include partial and later deliveries, even when
    the corresponding wave has another delivery without that change.
    """
    try:
        chosen = _selections(activity)
        banks = _inventory(rows, readings, activity)
        levels = {
            level: _level(rows, banks, readings, activity, chosen[level], level)
            for level in LEVELS
        }
    except (
        Invalid,
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        IndexError,
        OverflowError,
    ):
        raise Invalid("ac5_score") from None
    return dict(
        waves=len(rows),
        distinct_intervals=len(activity),
        totals_count_repeated_publications=True,
        levels=levels,
        blocked_by=sorted(
            {k for result in levels.values() for k in result["blocked_by"]}
        ),
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
    )

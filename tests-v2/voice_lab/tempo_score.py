"""AC8. Two fixed lexical contrasts on the same sealed synthetic intervals.

Count shared intervals once per capture arm. Wave counts use source unions.
Every publication, including a partial one, has the full phrase as reference.
Neither a transcript nor a successful screen constitutes an action.
"""

from collections import Counter

import activity_pcm as pcm
import activity_score as ac
import measure
import q17_score as q17
import rate_views as rate
import spanish_adapter_inputs as source
import tdt_score as td
from experiment import Invalid, require
from hybrid_run import encode, sha

PROFILES = ("neutral", "expand", "late")
FLAGS = tuple(f for f in td.FLAGS if f not in ("turbo_agreement", "both_empty"))


def _inventory(rows, readings):
    """Bind every neutral verbatim before any normalization or comparison."""
    require(
        type(rows) is tuple
        and type(readings) is dict
        and len(readings) == 975
        and all(type(i) is int for i in readings)
        and sha(encode(list(readings))) == pcm.INDICES,
        "ac8_indices",
    )
    for views in readings.values():
        require(
            type(views) is dict
            and views.keys() == set(PROFILES)
            and all(type(k) is type(v) is str for k, v in views.items()),
            "ac8_views",
        )
    source._check_rows(rows, 2119)
    banks = {suite: [] for suite in pcm.SIZES}
    for row in rows:
        banks[row["suite"]].append(row)
    seen = set()
    for suite, waves in banks.items():
        indices = set()
        for row in waves:
            for arm in q17.ARMS:
                for clip in pcm.checked_clips(row, arm):
                    i = clip["index"]
                    require(readings[i]["neutral"] == clip["turbo"], "ac8_neutral")
                    indices.add(i)
        counts = [sum(len(r[a]) for r in waves) for a in q17.ARMS]
        require((*counts, len(indices)) == pcm.SIZES[suite], "ac8_grid")
        seen.update(indices)
    require(seen == readings.keys(), "ac8_bindings")
    return banks


def _pair(row, clip, readings, profile):
    """Use TD1 words and markers, including repeated negations and plurals.

    AC5's 'selected' slot here is always the fixed arm under test. No signal
    or label chooses a view. Empty readings stay in the denominator.
    """
    ref = tuple(measure.words(row["text"]))
    required = Counter(rate.markers(ref))
    views = readings[clip["index"]]
    base = tuple(measure.words(views["neutral"]))
    candidate = tuple(measure.words(views[profile]))

    def read(tokens):
        return ac.Reading(
            td._flags(row["request"], ref, tokens, base),
            measure.edits(ref, tokens),
            required - Counter(rate.markers(tokens)),
        )

    return ac.Publication(
        row["whole"],
        clip["complete"],
        len(ref),
        profile,
        {"neutral": read(base), "selected": read(candidate)},
    )


def _changes(pubs):
    words = sum(p.words for p in pubs)
    before = [p.views["neutral"] for p in pubs]
    after = [p.views["selected"] for p in pubs]

    def totals(reads):
        errors = sum(r.errors for r in reads)
        return dict(
            word_errors=errors,
            wer_pct=round(100 * errors / words, 2) if words else None,
            **q17._counts((r.flags for r in reads), FLAGS),
        )

    changes = q17._change([r.flags for r in before], [r.flags for r in after], FLAGS)
    delta = [b.errors - a.errors for a, b in zip(before, after, strict=True)]
    return dict(
        publications=len(pubs),
        waves=len({p.wave for p in pubs}),
        reference_words=words,
        base=totals(before),
        candidate=totals(after),
        gained=changes["gained"],
        lost=changes["lost"],
        net={k: changes["gained"][k] - changes["lost"][k] for k in FLAGS},
        word_errors_delta=sum(delta),
        fewer_errors=sum(d < 0 for d in delta),
        more_errors=sum(d > 0 for d in delta),
        # The binary flag can stay set even when a different marker is lost.
        new_negation_dropped=sum(
            bool(b.missing - a.missing) for a, b in zip(before, after, strict=True)
        ),
    )


def _summary(rows, pubs):
    groups = ac._groups(rows)
    coverage, comparisons = {}, {}
    for group, waves in groups.items():
        subset = [p for p in pubs if p.wave in waves]
        coverage[group] = ac._coverage(waves, subset)
        comparisons[group] = {
            "complete": _changes([p for p in subset if p.complete]),
            "partial": _changes([p for p in subset if not p.complete]),
        }
    alerts = ac._alerts(pubs, groups["requests"])
    return dict(
        waves=len(rows),
        publications=len(pubs),
        coverage=coverage,
        comparisons=comparisons,
        alerts=alerts,
        blocked_by=[k for k in ac.ALERTS if alerts[k]["publications"]],
    )


def _contrast(rows, banks, readings, profile):
    reports, all_pubs, reasons = {}, [], set()
    for suite, waves in banks.items():
        reports[suite] = {}
        for arm in q17.ARMS:
            pubs = [_pair(r, c, readings, profile) for r in waves for c in r[arm]]
            all_pubs.extend(pubs)
            report = reports[suite][arm] = _summary(waves, pubs)
            full = report["comparisons"]["off_literal"]["complete"]
            if arm == "cur" and not full["gained"]["exact"]:
                report["blocked_by"].append("no_cur_off_literal_gain")
            reasons.update(report["blocked_by"])
    total = _summary(rows, all_pubs)
    total["blocked_by"] = sorted(reasons)
    return dict(
        banks=reports,
        total=total,
        blocked_by=sorted(reasons),
        passes_screen=not reasons,
    )


def summarize(rows, readings) -> dict:
    """Compare expand and late separately against neutral. Never choose a winner.

    Each bank needs a complete literal recovery in cur. Any AC5 lexical alert
    vetoes its profile, including losses on a later or partial publication.
    The caller authenticates the source PCM and the two decoder passes.
    """
    try:
        banks = _inventory(rows, readings)
        profiles = {p: _contrast(rows, banks, readings, p) for p in PROFILES[1:]}
    except source.ERRORS + (Invalid, RecursionError):
        raise Invalid("ac8_score") from None
    return dict(
        waves=len(rows),
        distinct_intervals=len(readings),
        publications=sum(len(r[a]) for r in rows for a in q17.ARMS),
        totals_count_repeated_publications=True,
        profiles=profiles,
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
    )

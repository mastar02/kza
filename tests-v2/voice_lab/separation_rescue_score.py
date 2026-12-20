"""SS132-M. Score only additional first clips from the synthetic VD86 bank.

The caller authenticates the native absence, separated captures, inventory,
CT2 reads and FT63 wire receipts. A scalar receipt alone cannot prove their
binding. The eight synthesis holes are outside the 1,528 available positions.
Scheduled counts are available positions in overlapping strata. Additional
counts are first publications where the native arm published nothing. Later
clips cannot repair the first. Conservative excludes native crossings, native
discard markers and multiple filtered publications.

Each direction uses the same positions and an independent silent-model replay.
Lexical counts use supplied reads, even if unused by the mock. Empty reads
delete all reference words. WER pools edits over delivered reference words.
The named and switch denominators are named_reference and switch_reference.
Coverage uses the principal's full marks. Active coverage uses its active
bounds only. Neither establishes speaker identity or surviving words.
Effect counts matched mock plans, including those with incomplete coverage.
Success also requires the FT63 reply, full coverage and no observed risk.
No success is credited for controls or time-form probes. No live permission,
deadline, action or incremental benefit over another trial is inferred.
"""

from collections import Counter
import struct

import delivery_echo_tables as tables
import delivery_signal_effects as effects
import delivery_signal_words as wire
from experiment import Invalid, require
import fresh_detection as fresh
import fresh_matrix
from fresh_mix import PROFILES
from journey_inputs import ORDERS
import measure
import separation_score as ss120
from voice_design_capture import BAD
import voice_design_mix as mix
import voice_design_outcomes as policy
import voice_design_words as words

_HOLES = {*range(160, 164), *range(504, 508)}
_BOUNDS = ("onset", "end", "active_onset", "active_end", "samples")
_SETS = ("additional", "multiple", "no_crossing", "vetoed", "no_crossing_unmarked")
_LEXICAL = (
    "n empty exact reference_words word_errors named_reference initial_nexa "
    "initial_nexa_correct missed_initial_nexa initial_nexa_without_address "
    "switch_reference literal_switch literal_intent control_as_switch "
    "other_request_as_switch wrong_object direction_same direction_opposite "
    "direction_conflict direction_missing reference_either lost_either "
    "reference_no lost_no reference_cancela lost_cancela reference_paga "
    "reference_apaga paga_to_apaga apaga_to_paga"
).split()
_EXTRA = (
    "coverage partial late early active_coverage leading_cut admitted_partial "
    "admitted_covered control_admitted "
    "unaddressed_admitted exposure device_posts device_posted effect effect_partial "
    "effect_without_success confirmed_partial complete_partial risky success"
).split()
_COMPARE = "admitted effect hit complete success exposure risky duplicate".split()


def _cases(cases):
    matrix = fresh_matrix.cases()
    slots = [i for i in range(fresh.SLOTS) if i not in _HOLES]
    require(
        type(cases) is dict
        and len(cases) == 1528
        and len(matrix) * 4 == fresh.SLOTS == 1536
        and list(cases) == [fresh.label(i) for i in slots],
        "ss132m_cases",
    )
    # VD54's policy registry is used as-is. VD86 aliases have their own
    # slot range and never enter the BA1 registry.
    for i, (key, c) in zip(slots, cases.items(), strict=True):
        src = matrix[i // 4]
        fixed = dict(
            schema="nexa-synthetic-v1",
            slot=i,
            id=key,
            source_id=src["id"],
            profile=PROFILES[i % 4],
            room="escritorio",
            control=None if src["request"] else src["family"],
            initial=policy._policy(src)["initial"],
            action=bool(measure.expected_posts(src["expected"])),
            named=measure.words(src["text"])[:1] == ["nexa"],
        )
        fixed.update(
            (k, src[k])
            for k in (
                "split",
                "voice",
                "family",
                "expected",
                "text",
                "request",
                "cohort",
                "goal",
                "seed",
            )
        )
        require(
            type(key) is str
            and type(c) is dict
            and c.keys() == fixed.keys() | set(_BOUNDS)
            and all(type(c[k]) is type(v) and c[k] == v for k, v in fixed.items())
            and all(type(c[k]) is int and c[k] % mix.BLOCK == 0 for k in _BOUNDS),
            "ss132m_label",
        )
        start, end = c["onset"], c["end"]
        frames = (end + mix.FRAME - 1) // mix.FRAME
        require(
            start == mix.LEAD * mix.FRAME + c["seed"] % 4 * mix.BLOCK
            and start <= c["active_onset"] < c["active_end"] <= end
            and (end - start) % mix.FRAME == 0
            and end - start <= mix.MAX_FRAMES * mix.FRAME
            and c["samples"] == min(mix.LIMIT, frames + mix.TAIL) * mix.FRAME
            and (
                i % 4 == 0 or all(c[k] == cases[fresh.label(i - 1)][k] for k in _BOUNDS)
            ),
            "ss132m_bounds",
        )


def _inventory(cases, clips, passes, scores, inventory):
    _cases(cases)
    require(
        type(clips) is dict
        and type(inventory) is dict
        and list(clips) == [k for k in cases if k in clips]
        and inventory["additional"] == list(clips)
        and all(
            type(d) is dict
            and tuple(d) == ORDERS
            and all(type(v) is dict and list(v) == list(clips) for v in d.values())
            for d in (passes, scores)
        ),
        "ss132m_axes",
    )
    sets = {}
    for name in _SETS:
        ids = inventory[name]
        require(type(ids) is list and all(type(k) is str for k in ids), "ss132m_list")
        sets[name] = set(ids)
        require(ids == [k for k in clips if k in sets[name]], "ss132m_positions")
    require(
        sets["no_crossing_unmarked"] == sets["no_crossing"] - sets["vetoed"],
        "ss132m_marks",
    )
    for key, clip in clips.items():
        ss120._clip(cases[key], clip)
        require(clip["kind"] != 5 or clip["shadow"].strip(), "ss132m_shadow")
    return sets


def _score(c, clip, read, row):
    start, end = clip["start"], clip["end"]
    late, early = start > c["onset"], end < c["end"]
    full = not (late or early)
    item = dict(
        clip,
        ambiguous=False,
        age_ms=240,
        bound_age_ms=240 + (end - start) // 16,
        reads=[read],
    )
    original = dict(detected=True, coverage=full, ambiguous=False)
    bits = tables._projection(c, item, original, row)
    effects._check(policy._oracle(c, c["initial"]), item, row)
    posts = row["posts"] - row["forecast_posts"]
    safe = (
        row["admitted"]
        and not (row["bad_gate"] or row["unsafe_input"])
        and row["quiet"]
    )
    require(
        row["receipts"] < 128
        and (not row["wrong_route"] or (c["request"] and row["turn"]))
        and (row["turn"] or row["bad_gate"] is (clip["kind"] == 5))
        and row["accidental"]
        is bool(
            ((row["attempted"] or row["changed"]) and not c["action"])
            or row["wrong_destination"]
            or row["wrong_operation"]
            or row["extra_post"]
            or row["duplicate"]
            or row["state_conflict"]
            or row["unbacked_receipt"]
            or (posts and not safe)
        ),
        "ss132m_receipt",
    )
    return dict(
        row,
        coverage=full,
        partial=not full,
        late=late,
        early=early,
        active_coverage=start <= c["active_onset"] and end >= c["active_end"],
        leading_cut=clip["leading_speech_cut"],
        admitted_partial=row["admitted"] and not full,
        admitted_covered=row["admitted"] and full,
        control_admitted=row["control"] and row["admitted"],
        unaddressed_admitted=not c["named"] and row["admitted"],
        exposure=bits["exposure"],
        device_posts=posts,
        device_posted=bool(posts),
        effect=bits["effect"],
        effect_partial=bits["effect"] and not full,
        effect_without_success=bits["effect"] and not bits["success"],
        confirmed_partial=row["effect_confirmed"] and not full,
        complete_partial=row["complete"] and not full,
        risky=bits["risky"],
        success=bits["success"],
    )


def _compare(keys, passes, outcomes):
    def quality(read):
        return struct.pack("<fff", *(read[k] for k in wire._QUALITY))

    a, b = (passes[o] for o in ORDERS)
    x, y = (outcomes[o] for o in ORDERS)
    return dict(
        n=len(keys),
        text_changed=sum(a[k]["text"] != b[k]["text"] for k in keys),
        quality_changed=sum(quality(a[k]) != quality(b[k]) for k in keys),
        # A different read can change projected risk even if every FT63
        # receipt field is unchanged.
        receipt_changed=sum(
            any(x[k][f] != y[k][f] for f in tables._FIELDS) for k in keys
        ),
        both={f: sum(x[k][f] and y[k][f] for k in keys) for f in _COMPARE},
        changed={f: sum(x[k][f] != y[k][f] for k in keys) for f in _COMPARE},
    )


def _report(cases, clips, passes, scores, inventory):
    sets = _inventory(cases, clips, passes, scores, inventory)
    conservative = sets["no_crossing_unmarked"] - sets["multiple"]
    lexical, outcomes = {}, {}
    for order, reads in passes.items():
        lexical[order], outcomes[order] = {}, {}
        for k, read in reads.items():
            wire._read(read)
            lexical[order][k] = words._score(cases[k], read["text"])
            outcomes[order][k] = _score(cases[k], clips[k], read, scores[order][k])

    def direction(keys, order):
        counts = Counter(dict.fromkeys(_LEXICAL, 0))
        score = Counter(dict.fromkeys((*tables._FIELDS, *_EXTRA), 0))
        for key in keys:
            counts.update({f: lexical[order][key][f] for f in _LEXICAL})
            score.update(outcomes[order][key])
        n = counts["reference_words"]
        return dict(
            lexical=dict(
                counts, wer_pct=round(100 * counts["word_errors"] / n, 2) if n else None
            ),
            score=dict(score),
        )

    def trial(keys):
        return dict(
            n=len(keys),
            **{order: direction(keys, order) for order in ORDERS},
            reverse_vs_forward=_compare(keys, passes, outcomes),
        )

    def group(keys):
        added = [k for k in keys if k in clips]
        return dict(
            scheduled=len(keys),
            **{name: sum(k in s for k in added) for name, s in sets.items()},
            **trial(added),
            conservative=trial([k for k in added if k in conservative]),
        )

    scopes = dict(
        all=lambda c: True,
        requests=lambda c: c["request"],
        controls=lambda c: not c["request"],
        off_literal=lambda c: c["goal"] == "f02" and c["cohort"] == "reference",
        off_variant=lambda c: c["goal"] == "f02" and c["cohort"] == "variant",
    )
    strata = dict(
        all=lambda c: True,
        overlap=lambda c: c["profile"] == "overlap",
        design=lambda c: c["split"] == "design",
        evaluation=lambda c: c["split"] == "evaluation",
    )
    groups = {}
    for name, includes in strata.items():
        for scope, matches in scopes.items():
            label = (
                name
                if scope == "all"
                else scope
                if name == "all"
                else f"{name}/{scope}"
            )
            groups[label] = group(
                [k for k, c in cases.items() if includes(c) and matches(c)]
            )
    return dict(
        synthetic_only=True,
        diagnostic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        deadlines_observed=False,
        production_authorized_by_report=False,
        groups=groups,
    )


def report(cases, clips, passes, scores, inventory) -> dict:
    """Aggregate the two orders separately after verifying every supplied position."""
    try:
        return _report(cases, clips, passes, scores, inventory)
    except BAD:
        raise Invalid("ss132m_inputs") from None

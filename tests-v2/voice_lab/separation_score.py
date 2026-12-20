"""SS120-M. Compare first synthetic BA1 publications and scripted echo63 trials.

The caller authenticates the clips, readings and complete Rust receipts, binds
one read per first clip to the silent-model trial in the case's original state,
and restores canonical order. Scalar receipt bits cannot prove those bindings.
Groups overlap. Each arm and direction retains the entire scheduled population.
The score.n denominator is delivered positions, including skipped turns.

requests_delivered includes every delivered request. Empty and punctuation-only
reads count as full word deletions. requests_all adds absent requests as full
deletions, never as observed reads. Micro WER weights reference words. Normalized
exactness uses all requests in the given denominator. Initial name accuracy
uses named_reference only and verb_exact uses F01-F07 references from FT59.
Omit percentages with zero denominator. The scores cover supplied CT2 text
whether or not the simulated turn consumed it.

An acoustic_false_positive is a publication on a reference without an initial
name, even if the mix has another speaker. control_admitted includes named
controls such as withdrawals. FT63-M exposure also includes calls, speech or
mock contact. posted includes forecast lookups, device_posts excludes them.
Confirmed targets, matched plan (effect), hit, completed reply and success are
different. Only success needs full geometric coverage and no observed risk.
No control earns success. A gain in an adverse flag is a regression.

Pairs use the same positions. Undelivered flags are false. Wire and receipt
disagreements compare only paired deliveries. No PCM equality, real timing,
permissions, speaker attribution or physical effect follows from these counts.
"""

from collections import Counter, defaultdict
from typing import NamedTuple

from bridge_proof_inputs import CLIP, FRAME
import delivery_echo_tables as tables
import delivery_signal_effects as effects
import delivery_signal_words as words
from experiment import Invalid, require
import function_journey as fj
from journey_inputs import ORDERS
import measure
import separation_cross as cross
import transfer_score
from voice_design_capture import BAD

ARMS = ("native", "noisy", "clean", "enhance")
_COUNTS = dict(zip(ARMS, (312, 398, 361, 335), strict=True))
_LEXICAL = (
    "n empty named_reference initial_nexa_correct exact verb_reference verb_scored "
    "verb_exact through_verb direction_same direction_opposite direction_conflict "
    "reference_words word_errors"
).split()
_PAIRED = (
    "delivered coverage leading_cut request_exact request_initial_nexa_correct "
    "request_verb_exact acoustic_false_positive initial_nexa_without_address "
    "control_as_switch control_switch_lost_marker control_admitted unaddressed_admitted exposure "
    "admitted attempted device_posted changed confirmed effect_confirmed effect effect_partial "
    "hit complete success control_effect risky accidental duplicate false_confirmation "
    "missing_read"
).split()


class _Column(NamedTuple):
    clips: dict
    lexical: dict
    wire: dict
    receipts: dict
    flags: dict


def _clip(case, c):
    require(
        type(c) is dict
        and c.keys() == CLIP
        and all(type(c[n]) is int for n in ("start", "end", "kind", "shadow_ms"))
        and 0 <= c["start"] < c["end"] <= case["samples"]
        and c["start"] % FRAME == 0
        and c["kind"] in (1, 5)
        and type(c["solo"]) is type(c["leading_speech_cut"]) is bool
        and type(c["command_tail"]) is str
        and c["command_tail"] in measure.TAIL_STATES
        and type(c["shadow"]) is str
        and len(c["shadow"].encode()) <= 8192
        and "\0" not in c["shadow"]
        and 0 <= c["shadow_ms"] < 2**32
        and (c["kind"] == 5 or not (c["shadow"] or c["shadow_ms"]))
        and all(type(c[n]) in (int, float) and 0 <= c[n] <= 1 for n in ("score", "rms"))
        and c["score"] >= (cross.capture.THRESHOLD if c["kind"] == 1 else 0.55),
        "ss120m_clip",
    )
    # Same endpoint shapes as boundary_trace._capture, including the 5 s cap.
    n = c["end"] - c["start"]
    cap = cross.capture.trace._CAP
    require(
        14 * FRAME <= n <= 25 * FRAME + cap
        and (n % FRAME == 0 or (n >= FRAME + cap and (n - cap) % FRAME == 0)),
        "ss120m_length",
    )


def _inventory(cases, clips, passes, scores):
    rows = transfer_score._cases(cases)
    require(
        type(clips) is dict
        and tuple(clips) == ARMS
        and all(
            type(grid) is dict
            and tuple(grid) == ORDERS
            and all(type(v) is dict and tuple(v) == ARMS for v in grid.values())
            for grid in (passes, scores)
        ),
        "ss120m_grid",
    )
    for arm, view in clips.items():
        require(
            type(view) is dict
            and len(view) == _COUNTS[arm]
            and list(view) == [k for k in cases if k in view]
            and all(
                type(grid[order][arm]) is dict
                and tuple(grid[order][arm]) == tuple(view)
                for grid in (passes, scores)
                for order in ORDERS
            ),
            "ss120m_alignment",
        )
        for key, clip in view.items():
            _clip(cases[key], clip)
    return transfer_score._formulas(rows)


def _score(case, c, read, lex, row):
    start, end = c["start"], c["end"]
    late, early = start > case["onset"], end < case["end"]
    # Fixed simulated launcher parameters. No wall-clock estimate.
    item = dict(
        c,
        ambiguous=False,
        age_ms=240,
        bound_age_ms=240 + (end - start) // 16,
        reads=[read],
    )
    source = dict(detected=True, coverage=not (late or early), ambiguous=False)
    bits = tables._projection(case, item, source, row)
    effects._check(fj.oracle(case), item, row)
    device_posts = row["posts"] - row["forecast_posts"]
    unexpected = (row["attempted"] or row["changed"]) and not case["action"]
    safe = (
        row["admitted"]
        and not (row["bad_gate"] or row["unsafe_input"])
        and row["quiet"]
    )
    require(
        row["receipts"] < 128
        and (not row["wrong_route"] or (case["request"] and row["turn"]))
        and (row["turn"] or row["bad_gate"] is (c["kind"] == 5))
        and row["accidental"]
        is bool(
            unexpected
            or row["wrong_destination"]
            or row["wrong_operation"]
            or row["extra_post"]
            or row["duplicate"]
            or row["state_conflict"]
            or row["unbacked_receipt"]
            or (device_posts and not safe)
        ),
        "ss120m_outcome",
    )
    full = bits["coverage"]
    return dict(
        row,
        delivered=True,
        coverage=full,
        partial=not full,
        late=late,
        early=early,
        leading_cut=c["leading_speech_cut"],
        request_exact=case["request"] and lex["exact"],
        request_initial_nexa_correct=case["request"] and lex["initial_nexa_correct"],
        request_verb_exact=case["request"] and lex["verb_exact"],
        acoustic_false_positive=not case["named"],
        initial_nexa_without_address=lex["initial_nexa_without_address"],
        control_as_switch=lex["control_as_switch"],
        control_switch_lost_marker=lex["control_switch_lost_marker"],
        control_admitted=row["control"] and row["admitted"],
        unaddressed_admitted=not case["named"] and row["admitted"],
        exposure=bits["exposure"],
        device_posts=device_posts,
        device_posted=bool(device_posts),
        effect=bits["effect"],
        effect_partial=bits["effect"] and not full,
        effect_without_success=bits["effect"] and not bits["success"],
        confirmed_partial=row["effect_confirmed"] and not full,
        complete_partial=row["complete"] and not full,
        risky=bits["risky"],
        success=bits["success"],
    )


def _column(cases, formulas, clips, reads, scores):
    for read in reads.values():
        words._read(read)
    lexical, wire = words._column(cases, formulas, reads)
    flags = {
        k: _score(cases[k], clip, reads[k], lexical[k], scores[k])
        for k, clip in clips.items()
    }
    return _Column(clips, lexical, wire, scores, flags)


def _lexical(cases, ids, column):
    actual = Counter(dict.fromkeys(_LEXICAL, 0))
    absent = Counter()
    for k in ids:
        if k in column.clips:
            row = column.lexical[k]
            actual.update({field: row[field] for field in _LEXICAL})
        else:
            case = cases[k]
            n = len(measure.words(case["text"]))
            absent.update(
                n=1,
                named_reference=int(case["named"]),
                reference_words=n,
                word_errors=n,
                verb_reference=int(case["goal"] in words.lexical._GOALS),
            )

    def rates(c):
        out = dict(c)
        for name, base in (
            ("exact", "n"),
            ("initial_nexa_correct", "named_reference"),
            ("verb_exact", "verb_reference"),
            ("word_errors", "reference_words"),
        ):
            if c[base]:
                label = "wer" if name == "word_errors" else name
                out[label + "_pct"] = round(100 * c[name] / c[base], 2)
        return out

    total = actual.copy()
    total.update(absent)
    return rates(total), rates(actual)


def _paired_flags(column, key):
    # Only the capture inventory establishes absence. A missing flag on a
    # published trial must not silently turn into a zero in a paired delta.
    published = key in column.clips
    require(published == (key in column.flags), "ss120m_flags")
    if not published:
        return None
    row = column.flags[key]
    require(
        type(row) is dict
        and all(f in row for f in _PAIRED)
        and row["delivered"] is True,
        "ss120m_flags",
    )
    return row


def _paired(keys, left, right):
    gained, lost = dict.fromkeys(_PAIRED, 0), dict.fromkeys(_PAIRED, 0)
    paired = text = words_changed = quality = only = score = either = 0
    changed = Counter()
    bounds = kind = 0
    for k in keys:
        x, y = _paired_flags(left, k), _paired_flags(right, k)
        if x is not None and y is not None:
            paired += 1
            a, b = left.wire[k], right.wire[k]
            lclip, rclip = left.clips[k], right.clips[k]
            bounds += lclip["start"] != rclip["start"] or lclip["end"] != rclip["end"]
            kind += lclip["kind"] != rclip["kind"]
            old, new = left.receipts[k], right.receipts[k]
            d = old != new
            if d:
                changed.update(f for f in tables._FIELDS if old[f] != new[f])
            text += a[0] != b[0]
            words_changed += a[1] != b[1]
            quality += a[2] != b[2]
            only += a[0] == b[0] and a[2] != b[2]
            score += d
            either += d or a != b
        for flag in _PAIRED:
            difference = (0 if y is None else y[flag]) - (0 if x is None else x[flag])
            if difference:
                (gained if difference > 0 else lost)[flag] += 1
    return dict(
        n=len(keys),
        paired_deliveries=paired,
        clip_bounds_changed=bounds,
        kind_changed=kind,
        wire_changed=text + only,
        text_changed=text,
        words_changed=words_changed,
        quality_changed=quality,
        quality_only=only,
        receipt_changed=score,
        receipt_fields_changed=dict(changed),
        wire_or_receipt_changed=either,
        gained=gained,
        lost=lost,
    )


def _report(cases, clips, passes, scores):
    formulas = _inventory(cases, clips, passes, scores)
    columns = {
        (arm, order): _column(
            cases, formulas, clips[arm], passes[order][arm], scores[order][arm]
        )
        for arm in ARMS
        for order in ORDERS
    }
    groups = defaultdict(list)
    for k, c in cases.items():
        for name in cross._groups(c, c):
            groups[name].append(k)
        if not c["request"]:
            groups["control/" + c["control"]].append(k)
        else:
            groups["action" if c["action"] else "query_or_clarification"].append(k)

    def view(keys, requests, arm):
        delivered = [k for k in keys if k in clips[arm]]
        out = dict(delivered=len(delivered), absent=len(keys) - len(delivered))
        for order in ORDERS:
            col = columns[arm, order]
            totals = Counter(dict.fromkeys(next(iter(col.flags.values())), 0))
            for key in delivered:
                totals.update(col.flags[key])
            total, seen = _lexical(cases, requests, col)
            out[order] = dict(
                requests_all=total,
                requests_delivered=seen,
                score=dict(totals),
                vs_native=_paired(keys, columns["native", order], col),
            )
        out["reverse_vs_forward"] = _paired(
            keys, columns[arm, "forward"], columns[arm, "reverse"]
        )
        return out

    def group(keys):
        requested = [k for k in keys if cases[k]["request"]]
        return dict(
            scheduled=len(keys),
            requests=len(requested),
            controls=len(keys) - len(requested),
            unnamed=sum(not cases[k]["named"] for k in keys),
            arms={arm: view(keys, requested, arm) for arm in ARMS},
        )

    return dict(
        synthetic_only=True,
        diagnostic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        deadlines_observed=False,
        production_authorized_by_report=False,
        groups={name: group(keys) for name, keys in groups.items()},
    )


def report(cases, clips, passes, scores):
    """Score four views and both directions of the authenticated BA1 schedule."""
    try:
        return _report(cases, clips, passes, scores)
    except BAD:
        raise Invalid("ss120m_inputs") from None

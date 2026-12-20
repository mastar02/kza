"""VD54-ZS. Aggregate paired first reads, offline and without transcripts.

The caller authenticates the pinned VD54-G inventory, capture repeats, A/B
agreement, VD54-Z matrix and VD54-I reader. This layer checks alignment and
scores each of the 240 scheduled positions once, including four failed waves
in coverage. The "all" group is the common observed portion of the nine
views. Absent reference words are reported separately, outside its WER.
No absence becomes a marker loss. The "either" denominator counts the
union of controls containing normalized "no" or "cancela", once per wave.
Empty or truncated *observed* reads do count, with their first text as-is.

Groups use the first original crop and the native activity envelope. A late
start is positive. Exactly 40 ms is late_40ms. A smaller positive delay is
neither late_40ms nor not_late. Complete covers both edges, including ties.
The geometric projections count only original samples restored by pre_last
or pre. Padding and synthetic background restore no native activity. The
original leading_speech_cut flag remains an independent veto indicator.
WER is 100 * total edits / total reference words, with no upper clamp.
A gained flag is present on the right only, including for adverse flags.
Normalized exact matches follow VD54-W. literal_off_exact additionally
requires an unquoted literal switch on the four-word local-off reference.
"""

from collections import Counter

from experiment import require
from hybrid_run import sha
import measure
import voice_design_borders as borders
import voice_design_intervals as intervals
import voice_design_journey as journey
import voice_design_pass as vd
import voice_design_words as words

PAIRS = (
    ("a", "pre_zero"),
    ("pre_zero", "post_silence"),
    ("pre_floor", "pre_last"),
    ("pre_zero", "pre_noise"),
    ("pre_noise", "pre"),
    ("pre_short", "sandwich"),
)
_OFF = ["nexa", "apaga", "la", "luz"]
_COMMON = ("exact", "initial_nexa_correct", "initial_nexa_without_address")
_RISKS = (
    "control_as_switch",
    "control_as_literal_off",
    "lost_no",
    "lost_cancela",
    "lost_either",
    "paga_to_apaga",
)
_HALF = vd.SLOTS // 2
_LATE = 640


def _columns(columns, names):
    require(type(columns) is dict and columns.keys() == set(names), "vd54zs_views")
    for row in columns.values():
        require(
            type(row) is list
            and len(row) == vd.SLOTS
            and row[:_HALF] == row[_HALF:]
            and all(
                k is None or (type(k) is str and vd.PINS.fullmatch(k)) for k in row
            ),
            "vd54zs_mirror",
        )


def _span(event, wave):
    if wave is None:
        require(event is None, "vd54zs_failed")
        return None
    bounds = borders._bounds(event, wave.size)
    if bounds is None:
        return None
    clip = event["clips"][0]
    cut = clip.get("leading_speech_cut")
    require(type(cut) is bool, "vd54zs_veto")
    return *bounds, cut, clip.get("kind"), clip.get("command_tail")


def _aligned(inv, views, readings):
    _columns(inv.views, vd.CORE)
    _columns(views, borders.VIEWS)
    require(
        len(inv.arms) == 2
        and all(len(arm) == vd.SLOTS for arm in inv.arms)
        and inv.views["a"] == inv.views["b"],
        "vd54zs_arms",
    )
    wanted = {key for col in views.values() for key in col if key is not None}
    require(
        type(readings) is dict and wanted and readings.keys() == wanted, "vd54zs_reads"
    )
    for item in readings.values():
        require(type(item) is dict, "vd54zs_read")
        # Only Q17 supplies token counts. The runner binds the actual engine.
        vd._check("q17" if item.get("tokens") is not None else None, item)
    require(
        len({item["tokens"] is None for item in readings.values()}) == 1,
        "vd54zs_tokens",
    )
    rows = list(
        words._grid(
            inv.slots,
            vd._column(views, readings, "a"),
            vd._column(views, readings, "pre"),
        )
    )
    journey._blocks(inv.slots)
    spans = {}
    seen = set()
    for i in range(_HALF):
        _, _, _, wave, marks = inv.slots[i]
        source = inv.views["whole"][i]
        first = inv.views["a"][i]
        require(source == (sha(wave) if wave is not None else None), "vd54zs_wave")
        spans_at_i = {_span(arm[j], wave) for arm in inv.arms for j in (i, i + _HALF)}
        require(len(spans_at_i) == 1, "vd54zs_intervals")
        span = spans_at_i.pop()
        eligible = False
        if span is None:
            require(first is None, "vd54zs_unpublished")
        else:
            lo, hi, cut, _, _ = span
            left, right = marks.get("active_onset"), marks.get("active_end")
            require(
                type(left) is type(right) is int
                and 0 <= left < right <= wave.size
                and sha(wave[lo:hi]) == first,
                "vd54zs_crop",
            )
            spans[i] = lo, hi, left, right, cut
            eligible = (
                lo >= borders.MARGIN and hi - lo + borders.MARGIN <= vd.CAPTURE_LIMIT
            )
        require(
            all((col[i] is not None) == eligible for col in views.values())
            and (not eligible or first == views["a"][i]),
            "vd54zs_population",
        )
        # Identical contrasts within one position share a read. Never assign
        # that PCM to another reference, profile or acoustic observation.
        keys = {source, first, *(col[i] for col in views.values())} - {None}
        require(seen.isdisjoint(keys), "vd54zs_alias")
        seen.update(keys)
    return [row[0] for row in rows[:_HALF]], spans


def _score(case, item):
    text = item["text"]
    s = words._score(case, text)
    off = s["literal_switch"] and measure.words(text) == _OFF
    return dict(
        s,
        reference_off_literal=int(
            case["request"] and measure.words(case["text"]) == _OFF
        ),
        literal_off_exact=int(off and s["exact"] and case["request"]),
        control_as_literal_off=int(off and not case["request"]),
        truncated=int(item["status"] == "truncated"),
    )


def _geometry(ids, spans, margin=0):
    left = right = both = short = cut = lost_start = lost_end = 0
    for i in ids:
        lo, hi, start, end, veto = spans[i]
        lo -= margin
        coverage = intervals._coverage(lo, hi, start, end)
        left += lo > start
        right += hi < end
        both += lo > start and hi < end
        short += 0 < lo - start < _LATE
        cut += veto
        lost_start += coverage["lost_start"]
        lost_end += coverage["lost_end"]
    return dict(
        n=len(ids),
        late=left,
        late_under_40ms=short,
        late_40ms=left - short,
        early_end=right,
        both=both,
        complete=len(ids) - left - right + both,
        lost_start_samples=lost_start,
        lost_end_samples=lost_end,
        original_leading_speech_cut=cut,
    )


def _cell(ids, flags, scores, views):
    ref = Counter()
    for i in ids:
        ref.update(scores["a"][i])
    total = ref["reference_words"]
    eligible = dict(
        named=ref["named_reference"],
        unnamed=len(ids) - ref["named_reference"],
        no=ref["reference_no"],
        cancela=ref["reference_cancela"],
        either=ref["reference_either"],
        paga=ref["reference_paga"],
        off_literal=ref["reference_off_literal"],
    )
    summaries = {}
    for name, column in scores.items():
        counts = Counter()
        for i in ids:
            counts.update(column[i])
        errors = counts["word_errors"]
        summaries[name] = dict(
            word_errors=errors,
            wer_pct=round(100 * errors / total, 2) if total else None,
            **{key: counts[key] for key in (*flags, "empty", "truncated")},
        )
    changes = {}
    for a, b in PAIRS:
        left, right = scores[a], scores[b]
        changes[a + "_to_" + b] = dict(
            same_pcm=sum(views[a][i] == views[b][i] for i in ids),
            **{
                flag: dict(
                    gained=sum(left[i][flag] < right[i][flag] for i in ids),
                    lost=sum(left[i][flag] > right[i][flag] for i in ids),
                )
                for flag in flags
            },
        )
    return dict(
        n=len(ids),
        reference_words=total,
        eligible=eligible,
        views=summaries,
        pairs=changes,
    )


def report(inv, views, readings):
    """Score the validated first read per digest, without invoking a reader."""
    cases, spans = _aligned(inv, views, readings)
    scored = {i for i in spans if views["a"][i] is not None}
    scores = {name: {} for name in borders.VIEWS}
    by_key = {}
    for i in sorted(scored):
        for name, column in scores.items():
            key = views[name][i]
            if key not in by_key:
                by_key[key] = _score(cases[i], readings[key])
            column[i] = by_key[key]

    def group(request):
        schedule = {i for i, c in enumerate(cases) if c["request"] == request}
        failed = {i for i in schedule if inv.slots[i][3] is None}
        published = schedule.intersection(spans)
        observed = schedule & scored
        flags = _COMMON + (("literal_off_exact",) if request else _RISKS)

        def cell(ids):
            return _cell(ids, flags, scores, views)

        not_late = {i for i in observed if spans[i][0] <= spans[i][2]}
        late = {i for i in observed if spans[i][0] - spans[i][2] >= _LATE}
        early = {i for i in observed if spans[i][1] < spans[i][3]}
        result = dict(
            coverage=dict(
                scheduled=len(schedule),
                missing_reference_words=sum(
                    len(measure.words(cases[i]["text"])) for i in schedule - observed
                ),
                failed=len(failed),
                failures=dict(Counter(inv.slots[i][-1]["status"] for i in failed)),
                readable=len(schedule - failed),
                unpublished=len(schedule - failed - published),
                published=len(published),
                insufficient_margin=len(published - observed),
                scored=len(observed),
                original=_geometry(published, spans),
                a=_geometry(observed, spans),
                pre_last=_geometry(observed, spans, borders.FRAME),
                pre=_geometry(observed, spans, borders.MARGIN),
            ),
            all=cell(observed),
            late_40ms=cell(late),
            not_late=cell(not_late),
            complete=cell(not_late - early),
            early_end=cell(early),
        )
        if request:
            off = {i for i in observed if scores["a"][i]["reference_off_literal"]}
            result["off_literal"] = cell(off)
        else:
            result["leading_speech_cut"] = cell({i for i in observed if spans[i][4]})
        return result

    return dict(
        schema="nexa-vd54zs-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        population=dict(
            slots=vd.SLOTS,
            scheduled=_HALF,
            unique_waves=sum(s[3] is not None for s in inv.slots[:_HALF]),
            published=len(spans),
            scored=len(scored),
            unique_inputs=len(readings),
        ),
        requests=group(True),
        controls=group(False),
    )

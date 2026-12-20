"""FT56-M. Geometry of the first publication on an authenticated VD54-G inventory.

The caller binds binaries and the four streams (af, bf, br, ar). VD54-G
checks within-arm repeats and retains the two forward streams. We also
match the two synthetic generations before counting positions 0..239 once.
changed_slots indexes all 480 original slots, including their mirrors.

The only allowed difference outside VD54-F's three timing fields is one
extra frame at the start of the first Command without a prefix veto.
An unknown or continued tail stays visible even for an extended clip.
The trace exposes two wake scores per frame, not frame VAD. Activity here
is VD54-C's native envelope including pauses. Positive start offsets mean
late, positive end deficits mean early. Sample losses are clipped to that
envelope. Geometry cannot establish intelligibility or functional success.
"""

from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import voice_design_adapter as adapter
import voice_design_border_score as border
import voice_design_capture as capture
import voice_design_intervals as intervals
import voice_design_journey as journey
import voice_design_mix as mix
import voice_design_pass as vd
import voice_design_words as words

_HALF = vd.SLOTS // 2


def _key(event):
    # The original alias is checked against the slot before comparing mirrors.
    # This is VD54-F's exact JSON comparison, including score, RMS and shadow.
    return measure.capture_keys({"wave": dict(event, id="wave")})[
        "capture_content_sha256"
    ]


def _extension(a, b):
    left, right = a["clips"], b["clips"]
    changed = bool(left and right and left[0]["start"] != right[0]["start"])
    if changed:
        old, new = left[0], right[0]
        require(
            old["kind"] == 1
            and not old["leading_speech_cut"]
            and new["start"] == old["start"] - mix.FRAME,
            "ft56m_prefix",
        )
        # Undo exactly that one edit on a copy. This also checks later clips,
        # the original endpoint and every exposed non-timing capture field.
        b = dict(b, clips=[dict(new, start=old["start"]), *right[1:]])
    require(_key(a) == _key(b), "ft56m_drift")
    return changed


def _bind(clips, wave, marks, spans):
    """Compare to VD54-G's interval proof, including subsequent publications."""
    key = None
    for ordinal, (c, stored) in enumerate(zip(clips, spans, strict=True)):
        span = intervals._span({}, wave, marks, c["start"], c["end"], selected=False)
        span.update(
            ordinal=ordinal,
            kind=c["kind"],
            leading_speech_cut=c["leading_speech_cut"],
            command_tail=c["command_tail"],
        )
        require(encode(span) == encode(stored), "ft56m_interval")
        if ordinal == 0:
            key = span["pcm_f32le_sha256"]
    return key


def _spans(inv):
    proof = inv.proof
    require(
        type(inv) is intervals.Inventory
        and proof["schema"] == "nexa-synthetic-vd54-intervals-v1"
        and proof["synthetic_only"] is proof["repeats_match"] is True
        and proof["production_authorized_by_report"] is False
        and proof["physical_actions_measured"]
        is proof["independent_validation"]
        is False
        and proof["files"].keys() == set(capture.RUNS)
        and len({adapter.bank._pin(pin) for pin in proof["files"].values()}) == 4
        and proof["views_sha256"] == sha(encode(inv.views))
        and len(inv.arms) == 2
        and len(proof["rows"]) == vd.SLOTS,
        "ft56m_inventory",
    )
    blank = [None] * vd.SLOTS
    grid = list(words._grid(inv.slots, blank, blank))
    journey._blocks(inv.slots)
    vd.matrix(inv, False)
    cases = {
        adapter.label(i): marks
        for i, (_, _, _, wave, marks) in enumerate(inv.slots)
        if wave is not None
    }
    a, b = inv.arms
    for arm in inv.arms:
        capture.native._capture(cases, [event for event in arm if event is not None])

    before, after, changed = {}, {}, set()
    for i, (_, _, _, wave, marks) in enumerate(inv.slots):
        row = proof["rows"][i]
        require(
            type(row["slot"]) is int
            and row["slot"] == i
            and row["status"] == marks["status"]
            and row["wav_sha256"] == marks["sha256"],
            "ft56m_row",
        )
        if wave is None:
            require(
                a[i] is b[i] is row["reference"] is None
                and row["a"] == row["b"] == []
                and all(v[i] is None for v in inv.views.values()),
                "ft56m_unavailable",
            )
            continue
        left, right = marks["active_onset"], marks["active_end"]
        require(
            type(left) is type(right) is int
            and marks["samples"] == wave.size
            and 0 <= marks["onset"] <= left < right <= marks["end"] <= wave.size
            and inv.views["whole"][i] == sha(wave)
            and encode(row["reference"])
            == encode(
                dict(native=[marks["onset"], marks["end"]], active=[left, right])
            ),
            "ft56m_activity",
        )
        for name, arm, spans in zip(
            intervals.ARMS, inv.arms, (before, after), strict=True
        ):
            event = arm[i]
            require(event["id"] == adapter.label(i), "ft56m_index")
            if i >= _HALF:
                require(_key(event) == _key(arm[i - _HALF]), "ft56m_mirror")
            key = _bind(event["clips"], wave, marks, row[name])
            if key is not None and i < _HALF:
                c = event["clips"][0]
                spans[i] = c["start"], c["end"], left, right, c["leading_speech_cut"]
            require(inv.views[name][i] == key, "ft56m_crop")
        if i < _HALF and _extension(a[i], b[i]):
            changed.add(i)
    require(proof["variants_match"] is (not changed), "ft56m_variants")
    return [row[0] for row in grid[:_HALF]], before, after, changed


def _geometry(ids, spans):
    stats = border._geometry(ids, spans)
    active = sum(spans[i][3] - spans[i][2] for i in ids)
    stats.update(
        active_samples=active,
        covered_samples=active
        - stats["lost_start_samples"]
        - stats["lost_end_samples"],
        start_offset_ms=measure.percentiles(
            [(spans[i][0] - spans[i][2]) / 16 for i in ids], signed=True
        ),
        end_deficit_ms=measure.percentiles(
            [(spans[i][3] - spans[i][1]) / 16 for i in ids], signed=True
        ),
    )
    return stats


def _group(ids, arm, before, after, changed):
    readable = {i for i in ids if arm[i] is not None}
    published = readable.intersection(before)
    affected = published & changed
    first = {i: arm[i]["clips"][0] for i in published}

    def delta(subset):
        a = border._geometry(subset, before)
        b = border._geometry(subset, after)
        edits = subset & affected
        return dict(
            published=len(subset),
            changed=len(edits),
            changed_nonquiet=sum(first[i]["command_tail"] != "quiet" for i in edits),
            initial_lost_samples=a["lost_start_samples"],
            remaining_lost_samples=b["lost_start_samples"],
            restored_samples=a["lost_start_samples"] - b["lost_start_samples"],
            recovered_onset=a["late"] - b["late"],
            gained_complete=b["complete"] - a["complete"],
        )

    # Freeze strata on A. An extended clip can recover the start and still
    # miss the end. Count such recoveries separately from complete intervals.
    bins = ("not_late", "late_under_40ms", "late_40ms")
    cells = {(delay, early): set() for delay in bins for early in (False, True)}
    for i in published:
        lo, hi, left, right, _ = before[i]
        delay = 0 if lo <= left else 1 if lo - left < border._LATE else 2
        cells[bins[delay], hi < right].add(i)
    return dict(
        scheduled=len(ids),
        failed=len(ids - readable),
        readable=len(readable),
        unpublished=len(readable - published),
        undetected=sum(not arm[i]["detected"] for i in readable),
        detected_unpublished=sum(
            bool(arm[i]["detected"]) for i in readable - published
        ),
        multiple=sum(len(arm[i]["clips"]) > 1 for i in published),
        first_command=sum(c["kind"] == 1 for c in first.values()),
        first_multi_rate=sum(c["kind"] == 5 for c in first.values()),
        positions=sorted(affected),
        nonquiet_positions=sorted(
            i for i in affected if first[i]["command_tail"] != "quiet"
        ),
        **delta(published),
        a=_geometry(published, before),
        b=_geometry(published, after),
        by_initial=[
            dict(start=delay, early_end=early, **delta(subset))
            for (delay, early), subset in cells.items()
        ],
    )


def report(inv: intervals.Inventory) -> dict:
    """Summarize VD54-G positions in memory, preserving failures and abstentions."""
    try:
        cases, before, after, changed = _spans(inv)
        ids = set(range(_HALF))
        requests = {i for i in ids if cases[i]["request"]}
        off = {i for i in requests if cases[i]["goal"] == "f02"}
        groups = dict(
            all=ids,
            request=requests,
            control=ids - requests,
            off_local=off,
            off_literal={i for i in off if cases[i]["cohort"] == "reference"},
        )
        return dict(
            schema="nexa-synthetic-ft56m-v1",
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            slots=len(inv.slots),
            readable_slots=sum(s[3] is not None for s in inv.slots),
            changed_slots=sorted(changed) + [i + _HALF for i in sorted(changed)],
            **{
                name: _group(subset, inv.arms[0], before, after, changed)
                for name, subset in groups.items()
            },
        )
    except capture.BAD:
        raise Invalid("ft56m_inventory") from None

"""SS98-C. Pair synthetic BA1 or VD86 captures before and after filtering.

Both directions must agree. Count a readable position once, including a miss.
Gained and lost describe transitions of the named flag, including adverse
ones. Coverage is geometric against the principal source marks on the original
timeline. It cannot identify the speaker, establish that words survived, or
prove an ASR call, permission or action. Later clips never repair the first.
Positions are zero-based canonical slots including holes. The launcher binds
binary identities. A half-frame end indicates the shape of the 5 s cap in
boundary_trace._capture, not the reason for closure or an inference deadline.
"""

from collections import defaultdict

import numpy as np

from experiment import Invalid, require
from fresh_bank import to_wave
import fresh_detection as fresh
from hybrid_run import encode, sha
import journey_inputs as inputs
import measure
import profile_stage as store
from signal_views import pcm_units
import voice_design_capture as capture

SIZES = dict(ba1=1204, vd86=fresh.SLOTS)
LIMIT = 64 << 20


def label(i: int) -> str:
    require(type(i) is int and 0 <= i < fresh.SLOTS, "ss98_slot")
    return f"blind-ss98-{i:04d}"


def _wav(pcm, n):
    require(
        type(pcm) is np.ndarray
        and pcm.shape == (n,)
        and pcm.dtype == np.dtype("<f4")
        and not np.any(pcm.view("<u4") == 0x80000000),
        "ss98_pcm",
    )
    units = pcm_units(pcm).astype("<i2")
    return sha(to_wave(units.tobytes()))


def _grid(suite, slots, baseline, filtered):
    require(
        type(suite) is str
        and suite in SIZES
        and all(
            type(x) is list and len(x) == SIZES[suite]
            for x in (slots, baseline, filtered)
        )
        and all(type(s) is tuple and len(s) == 3 for s in slots),
        "ss98_grid",
    )
    if suite == "vd86":
        # Restore the adapter's tuple layout for the VD86 matrix, pair,
        # background, missing-reason, marks and original S16/WAV checks.
        indices = fresh._grid([(c, m, x) for c, x, m in slots])
    else:
        # Rebuild the fixed BA1 matrix in memory. The annotation step in
        # _matrix overwrites labels, so compare the original fields as well.
        cases, info = inputs.fj._matrix([c for c, _, _ in slots])
        require(
            info["matrix_sha256"] == inputs.MATRIX
            and all(
                type(c) is type(m) is dict
                and encode(c) == encode(m) == encode(expected)
                for (c, _, m), expected in zip(slots, cases.values(), strict=True)
            ),
            "ss98_matrix",
        )
        indices = list(range(len(slots)))
    original, changed = {}, {}
    for i, ((case, pcm, marks), event, new) in enumerate(
        zip(slots, baseline, filtered, strict=True)
    ):
        if pcm is None:
            require(suite == "vd86" and event is new is None, "ss98_hole")
            continue
        n = marks["samples"]
        require(
            type(event) is dict
            and type(n) is int
            and 0 < n <= 400_000
            and n % capture.trace.FRAME == 0
            and type(marks["onset"]) is type(marks["end"]) is int
            and 0 <= marks["onset"] < marks["end"] <= n,
            "ss98_bounds",
        )
        if suite == "ba1":
            require(_wav(pcm, n) == marks["sha256"], "ss98_original")
        key = case["id"] if suite == "ba1" else fresh.label(i)
        original[key] = marks
        changed[label(i)] = dict(samples=n, sha256=_wav(new, n))
    _validate(original, [baseline[i] for i in indices], (slots[i][1] for i in indices))
    return indices, changed


def _validate(cases, records, signals):
    # This includes the ordered ids, waveform digests, exact frame count,
    # clip shapes, verifier eligibility, counters and trace maxima.
    capture.native._capture(cases, records)
    for row, pcm in zip(records, signals, strict=True):
        require(row["max_wake_ms"] <= float(np.finfo(np.float32).max), "ss98_clock")
        for clip in row["clips"]:
            capture._clip_pcm(pcm, clip)


def _keys(rows):
    return measure.capture_keys({r["id"]: r for r in rows if r is not None})


def _stream(indices, changed, filtered, raw):
    require(
        type(raw) is bytes
        and len(raw) <= LIMIT
        and raw.endswith(b"\n") == bool(indices)
        and raw.count(b"\n") == len(indices)
        and b"\r" not in raw,
        "ss98_stream",
    )
    records = [store.record(line, "ss98_json") for line in raw.splitlines()]
    _validate(
        {label(i): changed[label(i)] for i in indices},
        records,
        (filtered[i] for i in indices),
    )
    rows = [None] * len(filtered)
    for i, r in zip(indices, records, strict=True):
        rows[i] = r
    return rows, dict(sha256=sha(raw), **_keys(rows))


def _flags(m, e, active):
    clips = e["clips"]
    first = clips[0] if clips else None
    full = bool(first and first["start"] <= m["onset"] and first["end"] >= m["end"])
    clean = bool(
        first and first["command_tail"] == "quiet" and not first["leading_speech_cut"]
    )
    solo = bool(first and first["kind"] == 1 and first["solo"])
    clean_solo = clean and solo
    primary = e["peak"] >= capture.THRESHOLD
    secondary = e["secondary"] >= capture.native.SECONDARY
    flags = dict(
        primary_crossing=primary,
        secondary_crossing=secondary,
        crossing=primary or secondary,
        detected_without_crossing=bool(e["detected"]) and not (primary or secondary),
        detected=bool(e["detected"]),
        selected=bool(e["selected"]),
        published=bool(first),
        first_full=full,
        first_quiet_uncut=clean,
        first_full_quiet_uncut=full and clean,
        first_primary_solo=solo,
        first_primary_solo_quiet_uncut=clean_solo,
        first_full_primary_solo_quiet_uncut=full and clean_solo,
        single_full_primary_solo_quiet_uncut=full and clean_solo and len(clips) == 1,
        first_secondary=bool(first and first["kind"] == 5),
        first_cut=bool(first and first["leading_speech_cut"]),
        first_late=bool(first and first["start"] > m["onset"]),
        first_early=bool(first and first["end"] < m["end"]),
        first_continued=bool(first and first["command_tail"] == "continued"),
        first_tail_unknown=bool(first and first["command_tail"] == "unknown"),
        first_at_eof=bool(first and first["end"] == m["samples"]),
        first_cap_shape=bool(first and first["end"] % capture.trace.FRAME),
        multiple=len(clips) > 1,
        dropped=bool(e["dropped"]),
        guard=bool(e["guard"]),
        incomplete=bool(e["incomplete"]),
        no_speech=bool(e["no_speech"]),
        any_cut=any(c["leading_speech_cut"] for c in clips),
        any_continued=any(c["command_tail"] == "continued" for c in clips),
        any_tail_unknown=any(c["command_tail"] == "unknown" for c in clips),
    )
    if active:
        covered = bool(
            first
            and first["start"] <= m["active_onset"]
            and first["end"] >= m["active_end"]
        )
        flags.update(
            first_active=covered,
            first_active_quiet_uncut=covered and clean,
            first_active_primary_solo_quiet_uncut=covered and clean_solo,
        )
    return flags


def _clips(e):
    return [{k: v for k, v in c.items() if k != "shadow_ms"} for c in e["clips"]]


def _changes(a, b, x, y, request):
    left, right = _clips(a), _clips(b)
    # A different file digest need not change even one delivered sample.
    # Inputs have already passed exact S16 and negative-zero validation.
    paired = bool(left and right)
    different = [
        not np.array_equal(x[c["start"] : c["end"]], y[d["start"] : d["end"]])
        for c, d in zip(left, right)
    ]
    metadata = encode(left) != encode(right)
    return dict(
        wave_changed=a["sha256"] != b["sha256"],
        new_publication=not left and bool(right),
        lost_publication=bool(left) and not right,
        new_control_publication=not request and not left and bool(right),
        paired_first_bounds_changed=paired
        and any(left[0][k] != right[0][k] for k in ("start", "end")),
        paired_first_pcm_changed=paired and different[0],
        first_clip_changed=encode(left[:1]) != encode(right[:1])
        or (paired and different[0]),
        clip_metadata_changed=metadata,
        clips_changed=metadata or any(different),
    )


def _groups(c, m):
    profile = m["profile"]
    scope = "request" if c["request"] else "control"
    yield "all"
    yield scope
    yield "split/" + c["split"]
    yield "cohort/" + c["cohort"]
    yield "profile/" + profile
    yield f"profile/{profile}/{scope}"
    yield f"split/{c['split']}/{scope}"
    if c["goal"] == "f02":
        kind = "off_literal" if c["cohort"] == "reference" else "off_variant"
        yield kind
        yield f"profile/{profile}/{kind}"
        yield f"split/{c['split']}/{kind}"


def _transition(indices, before, after, flag):
    old = [i for i in indices if before[i][flag]]
    new = [i for i in indices if after[i][flag]]
    gained = [i for i in new if not before[i][flag]]
    lost = [i for i in old if not after[i][flag]]
    return dict(
        before=len(old),
        after=len(new),
        gained=len(gained),
        lost=len(lost),
        gained_positions=gained,
        lost_positions=lost,
    )


def _totals(rows, indices):
    return dict(
        detections=sum(rows[i]["detected"] for i in indices),
        selections=sum(rows[i]["selected"] for i in indices),
        publications=sum(len(rows[i]["clips"]) for i in indices),
        dropped=sum(rows[i]["dropped"] for i in indices),
        no_speech=sum(rows[i]["no_speech"] for i in indices),
        incomplete=sum(rows[i]["incomplete"] for i in indices),
        guard_frames=sum(rows[i]["guard"] for i in indices),
    )


def _report(suite, slots, baseline, filtered, rows, indices):
    groups, missing = defaultdict(list), defaultdict(list)
    before, after, changes = {}, {}, {}
    for i, (case, x, m) in enumerate(slots):
        for name in _groups(case, m):
            groups[name].append(i)
        if x is None:
            missing[m["status"]].append(i)
            continue
        before[i] = _flags(m, baseline[i], suite == "vd86")
        after[i] = _flags(m, rows[i], suite == "vd86")
        changes[i] = _changes(baseline[i], rows[i], x, filtered[i], case["request"])

    def group(ids):
        ready = [i for i in ids if i in before]
        return dict(
            scheduled=len(ids),
            readable=len(ready),
            missing=len(ids) - len(ready),
            missing_positions=[i for i in ids if i not in before],
            paired_publications=sum(
                before[i]["published"] and after[i]["published"] for i in ready
            ),
            totals=dict(before=_totals(baseline, ready), after=_totals(rows, ready)),
            transitions={
                k: _transition(ready, before, after, k) for k in before[indices[0]]
            }
            if indices
            else {},
            changes={
                k: [i for i in ready if changes[i][k]] for k in changes[indices[0]]
            }
            if indices
            else {},
        )

    return {k: group(ids) for k, ids in groups.items()}, dict(missing)


def validated(suite, slots, baseline, filtered, forward: bytes, reverse: bytes):
    """Return filtered forward events aligned with the original slots and report.

    The caller authenticates the baseline. Supply lists in canonical order
    for (case, original_pcm, marks), baseline event and filtered_pcm, retaining
    None in each unavailable signal and event. JSONL passes skip those holes
    and use label(i) in ascending and descending slot order respectively.
    """
    try:
        indices, changed = _grid(suite, slots, baseline, filtered)
        rows, a = _stream(indices, changed, filtered, forward)
        _, b = _stream(indices[::-1], changed, filtered, reverse)
        require(
            a["capture_content_sha256"] == b["capture_content_sha256"]
            and a["asr_input_sha256"] == b["asr_input_sha256"],
            "ss98_drift",
        )
        groups, missing = _report(suite, slots, baseline, filtered, rows, indices)
        return rows, dict(
            schema="nexa-synthetic-ss98-cross-v1",
            suite=suite,
            synthetic_only=True,
            geometric_coverage_only=True,
            functional_success_measured=False,
            physical_actions_measured=False,
            asr_content_measured=False,
            deadlines_observed=False,
            independent_validation=False,
            binary_identity_verified=False,
            production_authorized_by_report=False,
            matrix_sha256=inputs.MATRIX
            if suite == "ba1"
            else fresh.matrix.MATRIX_SHA256,
            scheduled=len(slots),
            readable=len(indices),
            repeats_match=True if indices else None,
            primary_threshold=capture.THRESHOLD,
            secondary_threshold=capture.native.SECONDARY,
            ignored_for_content=list(capture.TIMER_FIELDS),
            captures=dict(baseline=_keys(baseline), forward=a, reverse=b),
            unavailable=missing,
            groups=groups,
        )
    except capture.BAD:
        raise Invalid("ss98_input") from None

"""VD86-M. Compare two blind CPU passes in memory, then count each slot once.

The launcher authenticates the binary and the VD86-W synthesis and mixing
receipts. The reader binds the fixed assignments, marks and both streams to
the exact WAVs. Only validated clocks may differ. No classifier, text or audio
is returned by report(). The optional validated() also returns the unmodified
forward events, in canonical slots with None for unavailable inputs.

A crossing, detection, publication and complete interval are distinct. Marks
describe the principal synthesis, including in mixtures. Geometric overlap does
not identify the speaker, measure recognition or imply intent or authorization.
In paired counts, gained/lost mean a flag appeared/disappeared vs near, even
for adverse flags such as an initial cut. Different strata can overlap.
"""

from collections import Counter, defaultdict
import re

import numpy as np

from experiment import Invalid, require
import fresh_matrix as matrix
from fresh_mix import MIX_FAILURES, PROFILES
from fresh_waves import _wav
from hybrid_run import encode, sha
import measure
import profile_stage as stage
import voice_design_capture as capture
from voice_design_intervals import _coverage
import voice_design_mix as vd

SLOTS = 1536
_BOUNDS = ("onset", "end", "active_onset", "active_end")
_PAIRED = (
    "primary_crossing",
    "secondary_crossing",
    "crossing",
    "detected",
    "selected",
    "published",
    "multiple",
    "first_full",
    "first_active",
    "first_quiet_uncut",
    "first_full_quiet_uncut",
    "first_active_quiet_uncut",
)
_CROPS = (
    "first_cut",
    "first_late",
    "first_early",
    "first_active_late",
    "first_active_early",
    "first_disjoint",
    "first_active_disjoint",
)


def label(i: int) -> str:
    require(type(i) is int and 0 <= i < SLOTS, "vd86m_slot")
    return f"blind-vd86-{i:04d}"


def _marks(case, m, pcm, partner):
    n, digest = m["raw_samples"], m["raw_sha256"]
    overlap = m["profile"] == "overlap"
    require(
        m["background_id"] == (partner[0]["id"] if overlap else None)
        and m["background_sha256"] == (partner[1]["raw_sha256"] if overlap else None),
        "vd86m_background",
    )
    if n is None:
        require(digest is None, "vd86m_native")
        absent = "native_unavailable"
    else:
        require(
            type(n) is int
            and 0 < n <= vd.MAX_FRAMES * vd.NATIVE_FRAME
            and n % vd.NATIVE_FRAME == 0
            and re.fullmatch("[0-9a-f]{64}", digest),
            "vd86m_native",
        )
        absent = (
            "background_unavailable"
            if overlap and m["background_sha256"] is None
            else None
        )
    if pcm is None:
        status = m["status"]
        if absent is None:
            require(
                status in MIX_FAILURES
                and (
                    status.startswith("vd54_")
                    or overlap
                    or (
                        m["profile"] == "music"
                        and status
                        in ("vd86_background_no_baseband", "vd86_no_interference")
                    )
                ),
                "vd86m_missing",
            )
        require(
            (absent is None or status == absent)
            and all(
                m[k] is None for k in (*_BOUNDS, "samples", "sha256", "pcm_sha256")
            ),
            "vd86m_missing",
        )
        return None
    require(m["status"] == "ok" and absent is None, "vd86m_status")
    start = vd.LEAD * vd.FRAME + (case["seed"] % 4) * vd.BLOCK
    end = start + n // vd.NATIVE_FRAME * vd.FRAME
    frames = (end + vd.FRAME - 1) // vd.FRAME
    require(
        all(type(m[k]) is int for k in (*_BOUNDS, "samples"))
        and m["samples"] == min(vd.LIMIT, frames + vd.TAIL) * vd.FRAME
        and (m["onset"], m["end"]) == (start, end)
        and start <= m["active_onset"] < m["active_end"] <= end
        and m["active_onset"] % vd.BLOCK == m["active_end"] % vd.BLOCK == 0,
        "vd86m_bounds",
    )
    # Reuse VD86-W's exact S16 round trip and standard 44-byte WAV header.
    require(sha(_wav(pcm, m)) == m["sha256"], "vd86m_wav")
    return tuple(m[k] for k in _BOUNDS)


def _grid(slots):
    cases = matrix.cases()
    require(
        type(slots) is list
        and len(slots) == 4 * len(cases) == SLOTS
        and PROFILES == ("near", "far", "overlap", "music")
        and all(type(s) is tuple and len(s) == 3 for s in slots),
        "vd86m_grid",
    )
    indices = []
    for i, case in enumerate(cases):
        native, marks = set(), set()
        partner = slots[4 * (((i // 64) ^ 1) * 64 + 63)]
        for j, profile in enumerate(PROFILES):
            k = 4 * i + j
            actual, m, pcm = slots[k]
            require(
                type(actual) is dict
                and encode(actual) == encode(case)
                and type(m) is dict
                and type(m["slot"]) is int
                and m["slot"] == k
                and m["profile"] == profile,
                "vd86m_position",
            )
            bounds = _marks(case, m, pcm, partner)
            native.add((m["raw_samples"], m["raw_sha256"]))
            if bounds is not None:
                indices.append(k)
                marks.add(bounds)
        require(len(native) == 1 and len(marks) <= 1, "vd86m_pair")
    return indices


def _stream(slots, indices, raw):
    require(type(raw) is bytes and raw.endswith(b"\n") == bool(indices), "vd86m_stream")
    lines = raw.splitlines(keepends=True)
    require(
        len(lines) == len(indices)
        and all(line.endswith(b"\n") and b"\r" not in line for line in lines),
        "vd86m_lines",
    )
    records = [stage.record(line, "vd86m_json") for line in lines]
    cases = {label(i): slots[i][1] for i in indices}
    # Order is checked against this pass before any restoration to slot order.
    capture.native._capture(cases, records)
    rows = [None] * SLOTS
    for i, event in zip(indices, records, strict=True):
        require(event["max_wake_ms"] <= float(np.finfo(np.float32).max), "vd86m_clock")
        for clip in event["clips"]:
            capture._clip_pcm(slots[i][2], clip)
        rows[i] = event
    keys = measure.capture_keys({e["id"]: e for e in records})
    return rows, dict(sha256=sha(raw), **keys)


def _metrics(marks, event):
    flags = capture._metrics(marks, event)
    clips = event["clips"]
    first = clips[0] if clips else None
    flags.update(
        crossing=flags["primary_crossing"] or flags["secondary_crossing"],
        detections=event["detected"],
        publications=len(clips),
        command_clips=sum(c["kind"] == 1 for c in clips),
        multi_rate_clips=sum(c["kind"] == 5 for c in clips),
        first_cut=bool(first and first["leading_speech_cut"]),
        first_late=bool(first and first["start"] > marks["onset"]),
        first_early=bool(first and first["end"] < marks["end"]),
    )
    # Sum only published first intervals. No later clip repairs either edge.
    for prefix in ("", "active_"):
        left, right = marks[prefix + "onset"], marks[prefix + "end"]
        span = _coverage(first["start"], first["end"], left, right) if first else None
        flags["first_" + prefix + "disjoint"] = bool(first and not span["samples"])
        flags["first_" + prefix + "onset_covered"] = bool(
            first and first["start"] <= left < first["end"]
        )
        flags["first_" + prefix + "end_covered"] = bool(
            first and first["start"] < right <= first["end"]
        )
        flags.update(
            {
                "first_" + prefix + name + "_samples": value
                for name, value in (
                    ("marked", right - left if first else 0),
                    ("covered", span["samples"] if first else 0),
                    ("lost_start", span["lost_start"] if first else 0),
                    ("lost_end", span["lost_end"] if first else 0),
                )
            }
        )
    return {k: int(v) for k, v in flags.items()}


def _groups(case, m):
    # VD54-F's strata, minus its redundant synthesis orders and payment script.
    profile = m["profile"]
    for name in capture._groups((case, None, profile, None, m)):
        if not name.startswith("synthesis/") and name != "payment_literal":
            yield name
    split = case["split"]
    yield split + ("/requests" if case["request"] else "/controls")
    if case["goal"] == "f02":
        kind = "off_literal" if case["cohort"] == "reference" else "off_local_variant"
        yield f"{split}/{profile}/{kind}"


def _paired(metrics, ids, offset):
    # The denominator for cut and edge comparisons is *two publications*.
    # For availability and coverage it is two readable waves, including misses.
    a = {i for i in ids if metrics[i] is not None}
    b = {i for i in ids if metrics[i + offset] is not None}
    valid = a & b
    published = {
        i for i in valid if metrics[i]["published"] and metrics[i + offset]["published"]
    }

    def cells(keys, pairs):
        counts = {}
        for key in keys:
            labels = ("neither", "gained", "lost", "both")
            row = dict.fromkeys(labels, 0)
            for i in pairs:
                row[labels[2 * metrics[i][key] + metrics[i + offset][key]]] += 1
            counts[key] = row
        return counts

    return dict(
        scheduled=len(ids),
        near_only=len(a - b),
        profile_only=len(b - a),
        neither_available=len(ids) - len(a | b),
        n=len(valid),
        both_published=len(published),
        counts=cells(_PAIRED, valid),
        crops=cells(_CROPS, published),
    )


def _summary(slots, rows):
    groups, common, missing = {}, defaultdict(list), defaultdict(list)
    metrics = [None] * SLOTS
    for i, ((case, marks, _), event) in enumerate(zip(slots, rows, strict=True)):
        if event is None:
            missing[marks["status"]].append(i)
        else:
            metrics[i] = _metrics(marks, event)
    keys = next((row for row in metrics if row is not None), {})
    for i, (case, m, _) in enumerate(slots):
        names = list(_groups(case, m))
        if i % 4 == 0:
            # Only profile-independent strata can be compared to near.
            for name in names:
                if "near" not in name.split("/"):
                    common[name].append(i)
        for name in names:
            if name not in groups:
                groups[name] = dict(
                    slots=0,
                    readable=0,
                    status=Counter(),
                    counts=Counter(dict.fromkeys(keys, 0)),
                )
            g = groups[name]
            g["slots"] += 1
            g["status"][m["status"]] += 1
            if metrics[i] is not None:
                g["readable"] += 1
                g["counts"].update(metrics[i])
    paired = {
        p: {name: _paired(metrics, ids, j) for name, ids in common.items()}
        for j, p in enumerate(PROFILES)
        if j
    }
    return groups, dict(missing), paired


def validated(slots, forward: bytes, reverse: bytes):
    """Return (canonical first pass with holes, aggregate report). No I/O."""
    try:
        indices = _grid(slots)
        rows, a = _stream(slots, indices, forward)
        _, b = _stream(slots, indices[::-1], reverse)
        require(
            a["capture_content_sha256"] == b["capture_content_sha256"]
            and a["asr_input_sha256"] == b["asr_input_sha256"],
            "vd86m_drift",
        )
        groups, missing, paired = _summary(slots, rows)
        return rows, dict(
            schema="nexa-synthetic-vd86-detection-v1",
            synthetic_only=True,
            binary_identity_verified=False,
            independent_validation=False,
            functional_success_measured=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            matrix_sha256=matrix.MATRIX_SHA256,
            slots=SLOTS,
            readable=len(indices),
            repeats_match=True if indices else None,
            primary_threshold=capture.THRESHOLD,
            secondary_threshold=capture.native.SECONDARY,
            ignored_for_content=list(capture.TIMER_FIELDS),
            captures=dict(forward=a, reverse=b),
            unavailable=missing,
            groups=groups,
            paired=paired,
        )
    except capture.BAD:
        raise Invalid("vd86m_input") from None


def report(slots, forward: bytes, reverse: bytes) -> dict:
    """One vote per scheduled position. No text or raw evidence in the result."""
    return validated(slots, forward, reverse)[1]

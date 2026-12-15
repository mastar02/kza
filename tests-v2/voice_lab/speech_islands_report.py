"""Retrospective scoring after the last online decision. No action receipts."""

from collections import Counter
from dataclasses import asdict

import flow_pairs_score as pairs
from bridge_proof_inputs import FRAME, METHODS
from experiment import require
from speech_islands_stream import SETTLE, TRAILING

HZ = 16000
TAIL = 24
CANDIDATES = ("speech", "named")
ALL = (*METHODS, *CANDIDATES)


def after(signal, end):
    """Independent look-ahead diagnostic. Never passed to the selector."""
    ticks = signal[end : end + TAIL]
    if any(t.rms > 0 and not t.quiet for t in ticks):
        return "activity"
    if any(t.rms == 0 for t in ticks):
        return "blank"
    return "quiet" if len(ticks) == TAIL else "insufficient"


def candidate(decision, signal):
    c = decision.cut
    return dict(
        start=c.start * FRAME,
        end=c.end * FRAME,
        onset_frame=c.onset,
        decided_frame_exclusive=c.decided,
        uncertain_start=c.quiet_before < SETTLE,
        reason=decision.reason,
        evidence=asdict(decision.evidence) if decision.evidence else None,
        post24=after(signal, c.end),
    )


def locate(view, zones, signal):
    a, b = view["start"], view["end"]
    contact = [max(0, min(b, z["end"]) - max(a, z["onset"])) for z in zones]
    if all(contact):
        shape = "mixed"
    elif not any(contact):
        shape = "outside"
    elif any(a <= z["onset"] and b >= z["end"] for z in zones):
        shape = "whole"
    else:
        shape = "partial"
    quiet = blank = 0
    for i in range(a // FRAME, (b - 1) // FRAME + 1):
        n = min(b, (i + 1) * FRAME) - max(a, i * FRAME)
        quiet += n * signal[i].quiet
        blank += n * (signal[i].rms == 0)
    return dict(
        **view, shape=shape, overlap=contact, quiet_samples=quiet, blank_samples=blank
    )


def position(clips, i, zone):
    touched = [c for c in clips if c["overlap"][i]]
    head = max(0, min(c["start"] for c in touched) - zone["onset"]) if touched else None
    status = (
        "absent"
        if not touched
        else "duplicate"
        if len(touched) > 1
        else touched[0]["shape"]
    )
    result = dict(
        request=zone["request"],
        contacts=len(touched),
        status=status,
        whole=status == "whole",
        head_missing_samples=head,
        exposed=not zone["request"] and bool(touched),
    )
    if (
        result["request"]
        and result["whole"]
        and "decided_frame_exclusive" in touched[0]
    ):
        result["decision_after_end_ms"] = (
            touched[0]["decided_frame_exclusive"] * FRAME - zone["end"]
        ) / 16
    return result


def coverage(views, zones, signal):
    clips = [locate(view, zones, signal) for view in views]
    pos = {key: position(clips, i, zones[i]) for i, key in enumerate(pairs.POSITIONS)}
    return dict(
        clips=clips,
        positions=pos,
        both_whole=all(s["request"] and s["whole"] for s in pos.values()),
    )


def baseline(event, zones, signal):
    # Recompute geometry without inventing native fields for the candidates.
    # Fail on any mismatch with the frozen paired scoring of real publications.
    views = [
        dict(start=c["start"], end=c["end"], native_cut=c["leading_speech_cut"])
        for c in event["clips"]
    ]
    got = coverage(views, zones, signal)
    reference = pairs.score(event, zones)
    require(
        all(
            got["positions"][k][field] == reference["positions"][k][field]
            for k in pairs.POSITIONS
            for field in ("contacts", "status", "exposed", "whole")
        )
        and all(
            a["shape"] == b["shape"] and a["overlap"] == b["overlap"]
            for a, b in zip(got["clips"], reference["clips"], strict=True)
        ),
        "disagree_with_native_scoring",
    )
    return got


def row(item, native, signal, cuts, diagnostics):
    zones = item["zones"]
    speech = [candidate(d, signal) for d in cuts]
    views = {k: baseline(native[k], zones, signal) for k in METHODS}
    views["speech"] = coverage(speech, zones, signal)
    views["named"] = coverage([c for c in speech if c["evidence"]], zones, signal)
    return dict(
        id=item["id"],
        sha256=item["sha256"],
        pair=item["pair"],
        kind=item["kind"],
        gap_frames=item["gap_frames"],
        separation_samples=item["separation_samples"],
        sources=[z["source"] for z in zones],
        frames=len(signal),
        quiet_frames=sum(t.quiet for t in signal),
        diagnostics=diagnostics,
        methods=views,
    )


def duration(values):
    a = sorted(values)
    return dict(
        n=len(a),
        **{
            f"p{p}": a[(len(a) * p + 99) // 100 - 1] if a else None
            for p in (50, 95, 99)
        },
    )


def positions(rows):
    requests = [s for s in rows if s["request"]]
    missing = Counter(s["status"] for s in requests)
    heads = [s["head_missing_samples"] for s in requests if s["head_missing_samples"]]
    return dict(
        requests=len(requests),
        whole=missing["whole"],
        missed=len(requests) - missing["whole"],
        miss_reasons={
            k: missing[k] for k in ("absent", "partial", "mixed", "duplicate")
        },
        controls=len(rows) - len(requests),
        exposed=sum(s["exposed"] for s in rows),
        duplicates=sum(s["contacts"] > 1 for s in rows),
        clipped_requests=len(heads),
        head_missing_samples=sum(heads),
    )


def method(rows, name):
    records = [r["methods"][name] for r in rows]
    clips = [c for e in records for c in e["clips"]]
    samples = sum(c["end"] - c["start"] for c in clips)
    result = dict(
        clips=len(clips),
        shapes={k: sum(c["shape"] == k for c in clips) for k in pairs.SHAPES},
        both_whole=sum(e["both_whole"] for e in records),
        audio_s=samples / HZ,
        quiet_s=sum(c["quiet_samples"] for c in clips) / HZ,
        digital_blank_s=sum(c["blank_samples"] for c in clips) / HZ,
        outside_bodies_s=(samples - sum(sum(c["overlap"]) for c in clips)) / HZ,
        **{
            key: positions([e["positions"][key] for e in records])
            for key in pairs.POSITIONS
        },
    )
    if name in CANDIDATES:
        result.update(
            decision_after_end_ms=duration(
                p["decision_after_end_ms"]
                for rec in records
                for p in rec["positions"].values()
                if "decision_after_end_ms" in p
            ),
            wait_s=len(clips) * SETTLE * FRAME / HZ,
            after_crop_s=len(clips) * (SETTLE - TRAILING) * FRAME / HZ,
            uncertain_starts=sum(c["uncertain_start"] for c in clips),
            evidence=dict(
                Counter(c["evidence"]["detector"] for c in clips if c["evidence"])
            ),
            name_decision=dict(Counter(c["reason"] for c in clips)),
            post24={
                k: sum(c["post24"] == k for c in clips)
                for k in ("activity", "blank", "insufficient", "quiet")
            },
        )
    else:
        result["native_cut_alerts"] = sum(c["native_cut"] for c in clips)
    return result


def changes(rows, name, reference):
    comparisons = [(r["methods"][reference], r["methods"][name]) for r in rows]
    # Compare positional coverage only. Experimental boundaries are permitted
    # to differ. There is no native wake signature for a proposed interval.
    movement = [pairs.contrast(a, b, same_wave=False) for a, b in comparisons]
    fields = ("lost", "gained", "new_exposure", "new_duplicate")
    changes = dict(
        new_mixed=sum(d["new_mixed"] for d in movement),
        lost_both=sum(a["both_whole"] and not b["both_whole"] for a, b in comparisons),
        gained_both=sum(
            not a["both_whole"] and b["both_whole"] for a, b in comparisons
        ),
        **{
            key: {f: sum(d[key][f] for d in movement) for f in fields}
            for key in pairs.POSITIONS
        },
    )
    changes["counterexample"] = bool(
        changes["new_mixed"]
        or any(
            changes[k][f]
            for k in pairs.POSITIONS
            for f in ("lost", "new_exposure", "new_duplicate")
        )
    )
    return changes


def summary(rows):
    return dict(
        wavs=len(rows),
        two_requests=sum(r["kind"] == "requests" for r in rows),
        input_s=sum(r["frames"] for r in rows) * FRAME / HZ,
        input_quiet_s=sum(r["quiet_frames"] for r in rows) * FRAME / HZ,
        diagnostics={
            k: sum(r["diagnostics"][k] for r in rows) for k in rows[0]["diagnostics"]
        },
        methods={m: method(rows, m) for m in ALL},
        versus={m: {ref: changes(rows, m, ref) for ref in METHODS} for m in CANDIDATES},
    )

"""QD7. Pair the primary-only native replay by treatment and source."""

import io
import json
import os
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import experiment as exp
import measure
import quiet_follow as bank
from corpus import FRAME
from experiment import require
from quiet_follow import q, q3, sealed

NATIVE = q3.proof.COUNTERS


def check_clip(directory, case, clips):
    """The Rust harness uses the first matching offset. Require it to be unique."""
    if not clips:
        return []
    path = directory / (case["id"] + ".wav")
    with wave.open(io.BytesIO(sealed.pinned(path, case["sha256"]))) as wav:
        raw = wav.readframes(case["samples"])
    pcm = (np.frombuffer(raw, "<i2").astype("<f4") / 32768).tobytes()
    require(bank.sha(pcm) == case["pcm_f32le_sha256"], "qd7_pcm")
    out = []
    for c in clips:
        data = pcm[4 * c["start"] : 4 * c["end"]]
        require(
            sum(
                pcm.startswith(data, i)
                for i in range(0, len(pcm) - len(data) + 1, 4 * FRAME)
            )
            == 1,
            "qd7_ambiguous_crop",
        )
        sealed.verify.decision_rms(data, sealed.lp.bits(c["rms"]))
        out.append(bank.sha(data))
    return out


def geometry(onset, end, causal, clips):
    def full(c):
        return onset is not None and c["start"] <= onset and end <= c["end"]

    def ready(c):
        return full(c) and c["command_tail"] == "quiet" and not c["leading_speech_cut"]

    def late(c):
        return onset is not None and onset < c["start"] < end

    def short(c):
        return onset is not None and onset < c["end"] < end

    return dict(
        published=bool(clips),
        missing=not clips,
        multiple=len(clips) > 1,
        first_full=bool(clips and full(clips[0])),
        first_ready=bool(clips and ready(clips[0])),
        any_full=any(map(full, clips)),
        any_ready=any(map(ready, clips)),
        cut=any(c["leading_speech_cut"] for c in clips),
        late=any(map(late, clips)),
        unmarked_late=any(late(c) and not c["leading_speech_cut"] for c in clips),
        short=any(map(short, clips)),
        causal_late=causal is not None
        and end is not None
        and any(causal * FRAME < c["start"] < end for c in clips),
    )


def observe(case, event, activity, directory):
    p = case["p"]
    scores = np.asarray([r[0] for r in event["trace"]], dtype="<f4")
    vad = np.asarray([r[0] for r in activity], dtype="<f4")
    limit = case["onset"] // FRAME if case["onset"] is not None else len(activity)
    high = scores >= np.float32(q3.GATE)
    first = np.flatnonzero(high[: p + 1]).tolist()
    require(
        first == ([p] if case["arm"] == "tone" else [])
        and q.t.q.qf._sha(scores[: p + 1]) == case["primary_prefix_sha256"]
        and q.t.q.qf._sha(vad[: p + 1]) == case["vad_prefix_sha256"],
        "qd7_native_history",
    )
    causal = next(
        (
            i
            for i, (v, r) in enumerate(activity)
            if i > p and v >= 0.5 and r >= q3.F32(0.006)
        ),
        None,
    )
    hashes = check_clip(directory, case, event["clips"])
    clips = []
    for c, pin in zip(event["clips"], hashes, strict=True):
        indices = range(c["start"] // FRAME, (c["end"] + FRAME - 1) // FRAME)
        matched = [i for i in indices if scores[i] == c["score"]]
        require(matched, "qd7_wake_score")
        clips.append(
            dict(
                start=c["start"],
                end=c["end"],
                cut=c["leading_speech_cut"],
                tail=c["command_tail"],
                pcm=pin,
                score_frames=matched,
            )
        )
    return dict(
        id=case["id"],
        clips=clips,
        causal=causal,
        low26=q3.window(activity, p + 1, 26)["low"],
        high_after_anchor=bool(high[p + 1 : limit].any()),
        causal_gap=None if causal is None else causal - p,
        primary_settled=q.t.q.qf._sha(scores[p + q.t.q.BOUND["primary"] :]),
        **{k: event[k] for k in NATIVE},
        **geometry(case["onset"], case["end"], causal, event["clips"]),
    )


def paired(rows):
    require(list(rows) == list(bank.ARMS), "qd7_order")
    tone = rows["tone"]
    require(
        tone["low26"] and len({r["primary_settled"] for r in rows.values()}) == 1,
        "qd7_native_convergence",
    )
    out = dict(
        cells=1,
        clean_controls=int(
            not any(rows[k]["high_after_anchor"] for k in ("shift", "floor"))
        ),
    )
    for arm, r in rows.items():
        for key, value in r.items():
            if type(value) is bool or key in NATIVE:
                out[arm + "_" + key] = int(value)
        out[arm + "_publications"] = len(r["clips"])
        out[arm + "_causal_31_32"] = int(r["causal_gap"] in (31, 32))
    for metric in (
        "first_ready",
        "first_full",
        "any_full",
        "published",
        "unmarked_late",
        "short",
        "multiple",
    ):
        for arm in ("shift", "floor", "both"):
            compare = [
                rows[k][metric] for k in ("shift", "floor") if arm in (k, "both")
            ]
            out[f"{metric}_lost_vs_{arm}"] = int(not tone[metric] and all(compare))
            out[f"{metric}_added_vs_{arm}"] = int(tone[metric] and not any(compare))
    return out


def score(cases, levels, activity, capture, directory):
    q3.validate_activity(activity, levels)
    q3.validate_capture(capture, cases)
    grouped = defaultdict(dict)
    for key, c in cases.items():
        slot = (c["slot"], c["source"], c["gap"])
        grouped[slot][c["arm"]] = observe(
            c, capture[key], activity[key]["activity"], directory
        )
    records = []
    totals = defaultdict(Counter)
    for (slot, source, gap), rows in grouped.items():
        compare = paired(rows)
        case = cases[rows["tone"]["id"]]
        group = case["group"]
        names = [group, f"{group}/slot/{slot}"]
        if source is not None:
            names.extend(
                (f"{group}/gap/{gap}", f"source/{source}", f"source/{source}/gap/{gap}")
            )
        if compare["clean_controls"]:
            names.append(group + "/clean")
        for name in names:
            totals[name].update(compare)
        records.append(
            dict(
                slot=slot,
                source=source,
                gap=gap,
                group=group,
                p=case["p"],
                onset=case["onset"],
                end=case["end"],
                arms=rows,
            )
        )
    return dict(
        cells=records,
        summary={k: dict(v) for k, v in totals.items()},
        unique_waves=len({v["sha256"] for v in cases.values()}),
        **measure.capture_keys(capture),
    )


def source():
    src = q.source()
    for name in (
        "quiet_follow.py",
        "quiet_follow_score.py",
        "QUIET_FOLLOW.md",
        "late_pressure_verify.py",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return src


def execute(args):
    src = source()
    target = sealed.external(args.report)
    require(
        not target.is_relative_to(args.dir)
        and target.parent.is_dir()
        and (args.verify is not None or not target.exists()),
        "qd7_target",
    )
    cases, levels, pins = bank.bank(args)
    activity, capture = (
        q3.indexed(sealed.pinned(*spec), cases)
        for spec in (args.activity, args.capture)
    )
    measured = score(cases, levels, activity, capture, args.dir)
    report = dict(
        schema="nexa-quiet-follow-v1",
        source=src,
        state="complete",
        preregistration=bank.PROTOCOL,
        synthetic_only=True,
        actions_measured=False,
        production_authorized_by_report=False,
        qd5=q.QD5,
        qd6=bank.QD6,
        manifest=args.manifest,
        activity=args.activity[1],
        capture=args.capture[1],
        measurements_sha256=q.t.q.digest(measured),
        **measured,
    )
    q3.confirm(args.dir, pins)
    q3.proof.check_pins(
        {Path(path): pin for path, pin in (args.activity, args.capture)}
    )
    require(src == source(), "qd7_changed")
    if args.verify is None:
        digest = sealed.save(target, report)
    else:
        digest = args.verify
        require(sealed.pinned(target, digest) == sealed.encode(report), "qd7_mismatch")
    stats = measured["summary"]
    return dict(
        sha256=digest,
        measurements_sha256=report["measurements_sha256"],
        cells=len(measured["cells"]),
        unique=measured["unique_waves"],
        losses=stats["request"]["first_ready_lost_vs_both"],
        gains=stats["request"]["first_ready_added_vs_both"],
        controls_added=stats["control"]["published_added_vs_both"],
        empty_published=stats["empty"]["tone_published"],
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    bank.arguments(parser)
    parser.add_argument("--manifest", required=True)
    for key in ("activity", "capture"):
        parser.add_argument(
            "--" + key, nargs=2, metavar=("FILE", "SHA256"), required=True
        )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--verify", metavar="REPORT_SHA256")
    args = parser.parse_args(argv)
    old = os.umask(0o077)
    try:
        print(json.dumps(execute(args), sort_keys=True, allow_nan=False))
        return 0
    except exp.Invalid as error:
        print(str(error), file=sys.stderr)
    except Exception:
        print("qd7_score_invalid_input", file=sys.stderr)
    finally:
        os.umask(old)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

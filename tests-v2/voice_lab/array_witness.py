"""Test-only source veto from synchronized synthetic PCM and Silero histories."""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import wave
from collections import Counter
from pathlib import Path

import array_lab as lab
import array_onnx as engine
import array_onnx_p12 as probe
import experiment as exp
from experiment import require
from rebind_reads import same

PROTOCOL = "76acca99fe6599f2a69e67c23e640efd4875483b"
REFERENCE = "a284abf064ab3f436ee725d01ee26db0a7531995"
PINS = {
    False: (
        "80e8721eccf66f86c2e8f6b0c82d345435b6b787d0a3274ea3081598e100b5f8",
        "91db0109402188acc81bf1da44371b0672df834d9511128d05b04ff1c8817498",
    ),
    True: (
        "e4391665ef9f24128769cf5a1aa7a1fafbe9eefc19daedf89e37f7a1e7f91ada",
        "7a90ae7e2ea45acbab5c645a093bae486ed60e6c1aee6cf20833015eb51b64a0",
    ),
}
POLICIES = ("contradiction", "margin")


def source():
    state = engine.source()
    for path in (Path(__file__).resolve(), exp.LAB / "ARRAY_WITNESS.md"):
        state["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return state


def positive(bits):
    require(type(bits) is int and 0 <= bits < 2**32, "invalid_strength_bits")
    value = struct.unpack("<f", struct.pack("<I", bits))[0]
    require(math.isfinite(value) and value >= 1, "invalid_strength")
    return value


def evidence(clip, winner, frames):
    """Check measured spans without consulting expectations or wake choices."""
    require(set(clip) == {"start", "limit", "present", "peaks"}, "invalid_span")
    start, limit = clip["start"], clip["limit"]
    require(
        type(start) is type(limit) is int and 0 <= start <= limit < frames[winner],
        "invalid_interval",
    )
    present, peaks = clip["present"], clip["peaks"]
    require(
        same(present, [frames[room] >= limit for room in lab.ROOMS])
        and type(peaks) is list
        and len(peaks) == 4,
        "incomplete_evidence",
    )
    here = lab.ROOMS.index(winner)
    anchor = peaks[here]
    levels = []
    for active, peak in zip(present, peaks, strict=True):
        if peak is None:
            levels.append(0.0)
            continue
        require(
            active
            and anchor is not None
            and type(peak) is list
            and len(peak) == 2
            and type(peak[0]) is int
            and start <= peak[0] <= limit - 3
            and abs(peak[0] - anchor[0]) <= 2,
            "misaligned_peak",
        )
        levels.append(positive(peak[1]))
    if not all(present):
        return "missing_channel"
    if anchor is None:
        return "no_sustained_voice"
    own = levels.pop(here)
    peer = max(levels)
    # IEEE binary32 significands square exactly in binary64.
    if peer * peer >= 2 * own * own:
        return "contradiction"
    if own * own <= 2 * peer * peer:
        return "close"
    return "lead"


def collect(archive, row):
    observed = row["observed"]["arms"]
    detached = {}
    for arm in probe.ARMS:
        state = observed[arm]
        frames = {room: state["signals"][room]["frames"] for room in lab.ROOMS}
        detached[arm] = []
        for event in state["publications"]:
            clip = event.pop("witness")
            reason = evidence(clip, event["room"], frames)
            detached[arm].append(dict(event=event.copy(), reason=reason, **clip))
    archive.append(detached)
    return row


def verify_replay(old, current):
    for field in ("plan_sha256", "trace_sha256", "trace_summary"):
        require(same(old[field], current[field]), "trace_changed")
    for before, after in zip(old["results"], current["results"], strict=True):

        def canonical(item):
            return item | dict(
                arms={arm: probe.canonical(item["arms"][arm]) for arm in probe.ARMS}
            )

        require(same(canonical(before), canonical(after)), "publication_changed")


def transition(row, clips):
    events = row["observed"]["publications"]
    require(same(events, [c["event"] for c in clips]), "detached_event")
    if len(clips) != 1:
        category = "missing" if not clips else "duplicate"
        return category, dict.fromkeys(POLICIES, category)
    event = events[0]
    before = row["result"] + ("_ambiguous" if event["ambiguous"] else "_clear")
    after = {}
    for policy in POLICIES:
        exempt = ("lead", "close") if policy == "contradiction" else ("lead",)
        after[policy] = (
            before
            if event["ambiguous"] or clips[0]["reason"] in exempt
            else row["result"] + "_vetoed"
        )
    return before, after


def summarize(plan, rows, archive, full):
    strata = {arm: {} for arm in probe.ARMS}
    for i, (trial, item, details) in enumerate(
        zip(plan["trials"], rows, archive, strict=True)
    ):
        require(item["index"] == i, "missing_trial")
        for arm in probe.ARMS:
            row, clips = item["arms"][arm], details[arm]
            before, after = transition(row, clips)
            solo = "no_single"
            if len(clips) == 1:
                solo = "solo" if clips[0]["event"]["solo"] else "contested"
            groups = ["overall", "kind/" + row["kind"], "profile/" + trial["profile"]]
            if row["kind"] == "source":
                groups.extend(["source/" + row["origin"], "source/" + solo])
            for group in groups:
                counts = strata[arm].setdefault(
                    group, {key: Counter() for key in ("before", "reason", *POLICIES)}
                )
                counts["before"][before] += 1
                counts["reason"][clips[0]["reason"] if len(clips) == 1 else before] += 1
                for policy, value in after.items():
                    counts[policy][value] += 1
    return dict(
        by_arm=strata,
        candidate_for_native_test={
            policy: full and all(eligible(arm, policy) for arm in strata.values())
            for policy in POLICIES
        },
    )


def eligible(groups, policy):
    source = groups["kind/source"]
    before, after = source["before"], source[policy]
    return (
        before["wrong_clear"] > 0
        and before["correct_clear"] > 0
        and after["wrong_clear"] == 0
        and before["correct_clear"] == after["correct_clear"]
        and groups["overall"][policy]["duplicate"] == 0
        and set(groups["kind/quiet"][policy]) <= {"missing"}
        and not any(
            n and k.endswith("_clear")
            for kind in ("tie", "fallback")
            for k, n in groups["kind/" + kind][policy].items()
        )
    )


def run(args):
    require(
        not args.output.exists() and not args.output.is_symlink(), "existing_output"
    )
    src = source()
    bank, output, models, ort, prior = (
        exp.outside(Path(p))
        for p in (args.bank, args.output, *args.onnx[:2], args.prior)
    )
    require(
        not any(output.is_relative_to(p) for p in (bank, models, ort, prior)),
        "bad_output",
    )
    base, expected = PINS[args.full]
    require(exp.digest(prior) == expected, "prior_mismatch")
    old = exp.read_json(prior)
    cases, identity, pins = engine.verify(bank, models, ort, *args.onnx[2:])
    plan = lab.make_plan(cases, args.full)
    extra = probe.configure(
        args.p12, (args.reference, base), plan, identity, pins, False, args.full
    )
    require(
        old["source"]["git"] == REFERENCE
        and old["source"]["dirty"] is False
        and same(old["models"], pins)
        and same(old["plan"], plan)
        and same(old["bank"], identity)
        and all(same(old[k], v) for k, v in probe.metadata(extra).items()),
        "reference_changed",
    )
    archive = []
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        result = engine.invoke(
            plan,
            models,
            ort,
            bank,
            False,
            Path(tmp),
            extra,
            witness=lambda row: collect(archive, row),
        )
    verify_replay(old, result)
    require(
        engine.verify(bank, models, ort, *args.onnx[2:])[1:] == (identity, pins)
        and source() == src
        and exp.digest(prior) == expected
        and all(same(old[k], v) for k, v in probe.metadata(extra).items()),
        "changed_inputs",
    )
    summary = summarize(plan, result["results"], archive, args.full)
    report = dict(
        schema="nexa-synthetic-array-witness-v1",
        production_authorized_by_report=False,
        rollout_eligible=False,
        asr_measured=False,
        actions_measured=False,
        service_latency_measured=False,
        service_secondary_policy=False,
        source=src,
        preregistration=PROTOCOL,
        reference_git=REFERENCE,
        primary_report_sha256=base,
        counterfactual_report_sha256=expected,
        full=args.full,
        recovery="pair",
        frame_ms=80,
        rooms=lab.ROOMS,
        bank=identity,
        models=pins,
        probe_sha256=old["probe_sha256"],
        threshold_f32=old["threshold_f32"],
        probe_min_f32=old["probe_min_f32"],
        provider="cpu",
        plan_sha256=result["plan_sha256"],
        trace_sha256=result["trace_sha256"],
        observations_sha256=result["observations_sha256"],
        matched_trials=len(archive),
        observations=archive,
        summary=summary,
    )
    with output.open("x", encoding="utf8") as out:
        json.dump(report, out, sort_keys=True, separators=(",", ":"), allow_nan=False)
        out.write("\n")
    return dict(
        status="measured",
        trials=len(archive),
        candidate_for_native_test=summary["candidate_for_native_test"],
        report_sha256=exp.digest(output),
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for arg in ("bank", "output", "reference", "prior"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument(
        "--onnx",
        nargs=4,
        required=True,
        metavar=("MODELS", "ORT", "VAD_SHA256", "ORT_SHA256"),
    )
    parser.add_argument("--p12", type=Path, required=True)
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        message = run(args)
    except (
        exp.Invalid,
        KeyboardInterrupt,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        RuntimeError,
        EOFError,
        wave.Error,
        subprocess.SubprocessError,
    ) as exc:
        reason = (
            exc.args[0]
            if isinstance(exc, exp.Invalid)
            else "invalid_or_missing_evidence"
        )
        print(json.dumps({"status": "error", "reason": reason}), file=sys.stderr)
        return 2
    finally:
        os.umask(previous)
    print(json.dumps(message, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

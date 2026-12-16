"""QD4. Compare the 522 frozen synthetic primary traces at native float32 precision."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import sys
import wave
from collections import Counter
from pathlib import Path

import numpy as np

import experiment as exp
import quiet_memory as q
import quiet_replay as replay
from experiment import require
from quiet_replay import sealed

PROTOCOL = "944420fb4c78cfc2e80070cdeba171a815f7a0b2"
PINS = dict(
    manifest="c1c6b80ccff5915086bea9ab700f020b5e73f35815dc1e3dc77b7c02ce451ba6",
    activity="fc58f8c88bea7a740f5c7e8be5bb08076c483726f837ced5f5a218562b35a14e",
    capture="bae6950a0fe4c657624c3654e879f9bce5275adf5ef371f67e7e231183d81dd9",
    qd2=replay.REFERENCE,
    qd3="b38b4ecb55fa5004e91de46b14593b72f7ee3e5f3b322f9a572be5bc6f2a0ef5",
    rust_ort="12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b",
)
NEW, OLD = "1.32.0", "1.24.3"
STAGES = ("mel_input", "mel_output", "embedding_input", "embedding_output")
PENDING = q.WINDOWS["primary"] - 1
GATE = np.float32(replay.GATE)


def source():
    src = replay.source()
    for name in ("quiet_parity.py", "QUIET_PARITY.md"):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return src


def inputs(args):
    """Rebuild all signals and the independently pinned QD3 projection."""
    sealed.external(args.assets)
    cases, levels, waves = replay.material(args.bank, args.dir, PINS["manifest"])
    pins = {getattr(args, k): PINS[k] for k in ("activity", "capture", "qd2", "qd3")}
    native = args.assets / "lib/libonnxruntime.so"
    pins[exp.outside(native)] = PINS["rust_ort"]
    require(len(pins) == 5 and waves.keys().isdisjoint(pins), "qd4_paths")
    replay.proof.check_pins(pins)
    ref = replay.reference((args.qd2, PINS["qd2"]))
    report = sealed.parse(sealed.pinned(args.qd3, PINS["qd3"]))
    activity = replay.indexed(sealed.pinned(args.activity, PINS["activity"]), cases)
    events = replay.indexed(sealed.pinned(args.capture, PINS["capture"]), cases)
    replay.validate_activity(activity, levels)
    replay.validate_capture(events, cases)
    observed = replay.evaluate(cases, activity, events, ref)
    require(
        report["schema"] == "nexa-quiet-replay-v1"
        and report["preregistration"] == replay.PROTOCOL
        and report["synthetic_only"] is True
        and report["production_authorized"] is False
        and all(
            report[k + "_sha256"] == PINS[k]
            for k in ("activity", "capture", "manifest", "qd2")
        )
        and report["measurements_sha256"] == q.digest(observed)
        and sealed.encode({k: report[k] for k in observed}) == sealed.encode(observed)
        and ref["runtime"]["onnxruntime"] == NEW,
        "qd4_qd3_mismatch",
    )
    rust = {}
    for key, event in events.items():
        values = np.array([t[0] for t in event["trace"]], dtype="<f4")
        require(not values[:PENDING].view("<u4").any(), "qd4_warmup")
        rust[key] = values[PENDING:]
    require(len(rust) == 522 and sum(map(len, rust.values())) == 32538, "qd4_grid")
    return cases, rust, ref, waves, pins


def canonical(data, case):
    """Decode the exact external S16 image validated against quiet_replay.grid."""
    require(sealed.lp.sha(data) == case["sha256"], "qd4_bad_wave")
    with wave.open(io.BytesIO(data), "rb") as reader:
        require(reader.getparams()[:4] == (1, 2, 16000, case["samples"]), "qd4_format")
        encoded = reader.readframes(reader.getnframes())
    pcm = np.frombuffer(encoded, dtype="<i2").astype("<f4") / np.float32(32768)
    require(
        pcm.size == case["samples"] and q.qf._sha(pcm) == case["pcm_f32le_sha256"],
        "qd4_pcm",
    )
    return pcm


class Boundary:
    """Hash each real call in sequence, without modifying input or output buffers."""

    def __init__(self, session):
        self.session = session
        self.reset()

    def reset(self):
        self.calls = 0
        self.before = hashlib.sha256()
        self.after = hashlib.sha256()

    def run(self, outputs, feed):
        (samples,) = feed.values()
        require(samples.dtype == np.dtype("<f4"), "qd4_tensor")
        self.before.update(samples.tobytes())
        result = self.session.run(outputs, feed)
        (values,) = result
        require(values.dtype == np.dtype("<f4"), "qd4_result")
        self.after.update(values.tobytes())
        self.calls += 1
        return result

    def finish(self, frames):
        require(self.calls == frames, "qd4_calls")
        return self.before.hexdigest(), self.after.hexdigest()


def inference(args, cases):
    _, stream, heads, files, stamps, runtime = q.qf.load_models(args.assets)
    from onnxruntime.capi import onnxruntime_pybind11_state

    binding = Path(onnxruntime_pybind11_state.__file__).resolve(strict=True)
    require(runtime["onnxruntime"] in (NEW, OLD), "qd4_version")
    runtime.update(machine=platform.machine(), binding_sha256=exp.digest(binding))
    stream.mel = Boundary(stream.mel)
    stream.embed = Boundary(stream.embed)
    rows = []
    for key, case in cases.items():
        pcm = canonical(sealed.pinned(args.dir / (key + ".wav"), case["sha256"]), case)
        stream.mel.reset()
        stream.embed.reset()
        trial = q.scan(pcm, stream, heads)
        require(
            trial.frames * q.FRAME == case["samples"]
            and trial.pcm_sha256 == case["pcm_f32le_sha256"]
            and trial.tail_sha256 == case["tail_sha256"]
            and trial.scores["primary"][:PENDING] == [None] * PENDING,
            "qd4_trial",
        )
        output = np.asarray(trial.scores["primary"][PENDING:], dtype="<f4")
        scores = trial.fingerprints()["scores"]
        require(q.qf._sha(output) == scores["primary"], "qd4_serialization")
        stages = stream.mel.finish(trial.frames) + stream.embed.finish(trial.frames)
        rows.append(
            dict(
                id=key,
                primary_f32le=output.tobytes().hex(),
                probe_sha256=scores["probe"],
                stages=dict(zip(STAGES, stages, strict=True)),
            )
        )
    require(
        exp.stamps(files) == stamps
        and all(exp.digest(path) == runtime["sha256"][k] for k, path in files.items())
        and exp.digest(binding) == runtime["binding_sha256"],
        "qd4_assets_moved",
    )
    return runtime, rows


def is_sha(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def decode(cases, rows, ref, runtime):
    base = ref["runtime"]
    require(
        isinstance(runtime, dict)
        and runtime.keys() == base.keys() | {"machine", "binding_sha256"}
        and runtime["onnxruntime"] in (NEW, OLD)
        and is_sha(runtime["binding_sha256"])
        and isinstance(runtime["machine"], str)
        and runtime["machine"]
        and all(runtime[k] == base[k] for k in base if k != "onnxruntime"),
        "qd4_dependencies",
    )
    require(isinstance(rows, list) and len(rows) == len(cases), "qd4_count")
    python = {}
    fingerprints = []
    control_matches = 0
    for (key, case), row in zip(cases.items(), rows, strict=True):
        require(
            row.keys() == {"id", "primary_f32le", "probe_sha256", "stages"}
            and row["id"] == key
            and is_sha(row["probe_sha256"])
            and row["stages"].keys() == set(STAGES)
            and all(map(is_sha, row["stages"].values())),
            "qd4_trace",
        )
        n = case["samples"] // q.FRAME - PENDING
        encoded = row["primary_f32le"]
        require(
            isinstance(encoded, str)
            and len(encoded) == n * 8
            and re.fullmatch("[0-9a-f]+", encoded),
            "qd4_scores",
        )
        values = np.frombuffer(bytes.fromhex(encoded), dtype="<f4")
        require(np.all((0 <= values) & (values <= 1)), "qd4_probability")
        python[key] = values
        fp = dict(
            pcm=case["pcm_f32le_sha256"],
            tail=case["tail_sha256"],
            scores=dict(primary=q.qf._sha(values), probe=row["probe_sha256"]),
        )
        tail, p = case["tail"], case["prefix_frames"]
        if case["group"] == "control":
            control_matches += int(fp == ref["controls"][tail]["controls"][str(p)])
        else:
            fingerprints.append((tail, case["group"], p, fp))
    paired = q.digest(fingerprints) == ref["paired_input_scores_sha256"]
    require(
        runtime["onnxruntime"] != NEW or (control_matches == 18 and paired),
        "qd4_not_qd2",
    )
    return python, dict(
        exact_controls_both_heads=control_matches, paired_digest_equal=paired
    )


def statistics(pairs, *, late=False):
    """Count transitions with the actual preceding frame, even in the late band."""
    both = []
    locations = []
    waves = Counter(
        exact=0,
        left_high=0,
        right_high=0,
        left_only=0,
        right_only=0,
        first_earlier_left=0,
        first_earlier_right=0,
    )
    frames = Counter(left_rises=0, right_rises=0)
    changed = []
    for key, p, left, right in pairs:
        start, end = (p + 14 - PENDING, p + 25 - PENDING) if late else (0, len(left))
        a, b = left[start:end], right[start:end]
        base = start + PENDING + 1
        locations.extend((key, base + j) for j in range(len(a)))
        both.append((a, b))
        waves["exact"] += int(a.tobytes() == b.tobytes())
        x, y = a >= GATE, b >= GATE
        first = []
        for name, high, values in (("left", x, left), ("right", y, right)):
            previous = bool(start and values[start - 1] >= GATE)
            frames[name + "_rises"] += int(
                np.count_nonzero(high & ~np.r_[previous, high[:-1]])
            )
            crossed = bool(high.any())
            waves[name + "_high"] += int(crossed)
            first.append(base + int(np.argmax(high)) if crossed else None)
        i, j = first
        if i != j:
            if i is None or j is None:
                waves["left_only" if j is None else "right_only"] += 1
            else:
                waves["first_earlier_left" if i < j else "first_earlier_right"] += 1
        if not np.array_equal(x, y):
            changed.append(
                dict(
                    id=key,
                    first_left=i,
                    first_right=j,
                    left_only=(base + np.flatnonzero(x & ~y)).tolist(),
                    right_only=(base + np.flatnonzero(y & ~x)).tolist(),
                )
            )
    require(both, "qd4_empty")
    a, b = (np.concatenate(column) for column in zip(*both, strict=True))
    x, y = a >= GATE, b >= GATE
    exact = a.view("<u4") == b.view("<u4")
    frames.update(
        n=len(a),
        exact=int(exact.sum()),
        bit_different=int((~exact).sum()),
        left_high=int(x.sum()),
        right_high=int(y.sum()),
        left_only=int((x & ~y).sum()),
        right_only=int((y & ~x).sum()),
    )
    waves.update(
        n=len(both),
        bit_different=len(both) - waves["exact"],
        high_disagreements=len(changed),
        first_disagreements=sum(
            row["first_left"] != row["first_right"] for row in changed
        ),
    )

    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    sorted_delta = np.sort(delta)

    def point(pos):
        key, index = locations[pos]
        return dict(
            id=key,
            frame=index,
            left=float(a[pos]),
            right=float(b[pos]),
            abs=float(delta[pos]),
        )

    def margin(side):
        distance = np.abs(side.astype(np.float64) - float(GATE))
        pos = int(distance.argmin())
        return dict(**point(pos), distance=float(distance[pos]))

    ranks = {
        "p" + str(p): float(sorted_delta[(p * len(a) + 99) // 100 - 1])
        for p in (50, 95, 99)
    }
    return dict(
        frames=frames,
        waves=waves,
        abs_error=dict(mean=float(delta.mean()), max=float(delta.max()), **ranks),
        max_at=point(int(delta.argmax())),
        nearest_left=margin(a),
        nearest_right=margin(b),
        changed=changed,
    )


def contrast(cases, left, right):
    require(list(cases) == list(left) == list(right), "qd4_unaligned")
    pairs = []
    for key, case in cases.items():
        p = case["prefix_frames"]
        a, b = left[key], right[key]
        require(
            p in q.LENGTHS
            and all(
                isinstance(v, np.ndarray)
                and v.dtype == np.dtype("<f4")
                and v.shape == (p + q.TAIL - PENDING,)
                and np.all((0 <= v) & (v <= 1))
                for v in (a, b)
            ),
            "qd4_trace_length",
        )
        pairs.append((key, p, a, b))

    def breakdown(field):
        return {
            name: statistics(row for row in pairs if cases[row[0]][field] == name)
            for name in sorted({c[field] for c in cases.values()})
        }

    total = statistics(pairs)
    groups = breakdown("group")
    return dict(
        bit_parity=total["frames"]["exact"] == total["frames"]["n"],
        threshold_parity=not total["changed"],
        all=total,
        controls=groups.pop("control"),
        treatments=statistics(
            row for row in pairs if cases[row[0]]["group"] != "control"
        ),
        by_prefix=groups,
        by_tail=breakdown("tail"),
        late=statistics(pairs, late=True),
    )


def index_stages(new, old):
    """Compare hashes only between the two Python passes. Rust lacks these taps."""
    names = (*STAGES, "primary")
    counts = dict.fromkeys(names, 0)
    earliest = Counter(dict.fromkeys((*names, "equal"), 0))
    for a, b in zip(new, old, strict=True):
        require(a["id"] == b["id"], "qd4_stage_order")
        differences = [s for s in STAGES if a["stages"][s] != b["stages"][s]]
        if a["primary_f32le"] != b["primary_f32le"]:
            differences.append("primary")
        earliest[differences[0] if differences else "equal"] += 1
        for name in differences:
            counts[name] += 1
    require(not counts["mel_input"], "qd4_preprocessing")
    return dict(waves_with_difference=counts, first_difference=earliest)


def envelope(src, schema, result, **extra):
    return dict(
        schema=schema,
        preregistration=PROTOCOL,
        source=src,
        pins=PINS,
        synthetic_only=True,
        production_authorized=False,
        threshold=float(GATE),
        pending_per_wave=PENDING,
        physical_frames=40368,
        rust_onnxruntime=OLD,
        measurements_sha256=q.digest(result),
        **extra,
        **result,
    )


def run_report(src, cases, rust, ref, runtime, rows):
    values, identity = decode(cases, rows, ref, runtime)
    result = dict(
        qd2=identity,
        python_vs_rust=contrast(cases, values, rust),
        traces_sha256=q.digest(rows),
    )
    return envelope(
        src, "nexa-quiet-parity-v1", result, runtime=runtime, traces=rows
    ), values


def read_run(spec, src, cases, rust, ref):
    raw = sealed.pinned(*spec)
    data = sealed.parse(raw)
    report, values = run_report(src, cases, rust, ref, data["runtime"], data["traces"])
    require(sealed.encode(report) == raw, "qd4_changed_report")
    return report, values


def paired_report(args, src, cases, rust, ref):
    new, a = read_run(args.new, src, cases, rust, ref)
    old, b = read_run(args.old, src, cases, rust, ref)
    require(
        new["runtime"]["onnxruntime"] == NEW
        and old["runtime"]["onnxruntime"] == OLD
        and new["runtime"]["machine"] == old["runtime"]["machine"]
        and new["runtime"]["binding_sha256"] != old["runtime"]["binding_sha256"],
        "qd4_unpaired_runtime",
    )
    stages = index_stages(new["traces"], old["traces"])
    x, y = new["python_vs_rust"], old["python_vs_rust"]
    xy = contrast(cases, a, b)
    outcome = dict(
        new_vs_rust=x,
        old_vs_rust=y,
        new_vs_old=xy,
        python_stages=stages,
        old_matches_rust_only=y["bit_parity"] and not x["bit_parity"],
        residual_with_old=not y["bit_parity"],
        threshold_parity=all(c["threshold_parity"] for c in (x, y, xy)),
    )
    return envelope(
        src,
        "nexa-quiet-parity-pair-v1",
        outcome,
        new_sha256=args.new[1],
        old_sha256=args.old[1],
        new_runtime=new["runtime"],
        old_runtime=old["runtime"],
    )


def execute(args):
    target = sealed.external(args.report)
    src = source()
    cases, rust, ref, waves, pins = inputs(args)
    if args.mode == "compare":
        pins.update({Path(spec[0]): spec[1] for spec in (args.new, args.old)})
    require(
        target.parent.is_dir()
        and target not in pins
        and not any(
            target.is_relative_to(p) for p in (args.dir, args.bank, args.assets)
        )
        and (args.verify is not None or not target.exists()),
        "qd4_target",
    )
    if args.mode == "compare":
        report = paired_report(args, src, cases, rust, ref)
        summary = dict(
            old_matches_rust_only=report["old_matches_rust_only"],
            residual_with_old=report["residual_with_old"],
            threshold_parity=report["threshold_parity"],
            first_difference=report["python_stages"]["first_difference"],
        )
    else:
        if args.verify is not None:
            report, _ = read_run((target, args.verify), src, cases, rust, ref)
        else:
            report, _ = run_report(src, cases, rust, ref, *inference(args, cases))
        metrics = report["python_vs_rust"]
        summary = dict(
            version=report["runtime"]["onnxruntime"],
            bit_parity=metrics["bit_parity"],
            threshold_parity=metrics["threshold_parity"],
            frames=metrics["all"]["frames"],
            waves=metrics["all"]["waves"],
            abs_error=metrics["all"]["abs_error"],
        )
    replay.confirm(args.dir, waves)
    replay.proof.check_pins(pins)
    q.validate(args.bank)
    require(source() == src, "qd4_changed_sources")
    if args.verify is None:
        digest = sealed.save(target, report)
    else:
        digest = args.verify
        require(
            sealed.pinned(target, digest) == sealed.encode(report), "qd4_changed_report"
        )
    return dict(
        sha256=digest, measurements_sha256=report["measurements_sha256"], **summary
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("run", "compare"):
        cmd = commands.add_parser(mode, allow_abbrev=False)
        for name in (
            "assets",
            "bank",
            "dir",
            "activity",
            "capture",
            "qd2",
            "qd3",
            "report",
        ):
            cmd.add_argument("--" + name, type=Path, required=True)
        cmd.add_argument("--verify", metavar="REPORT_SHA256")
        if mode == "compare":
            for name in ("new", "old"):
                cmd.add_argument(
                    "--" + name, nargs=2, metavar=("FILE", "SHA256"), required=True
                )
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        print(json.dumps(execute(args), sort_keys=True, allow_nan=False))
        return 0
    except exp.Invalid as error:
        print(str(error), file=sys.stderr)
    except Exception:
        print("qd4_invalid_inputs", file=sys.stderr)
    finally:
        os.umask(previous)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

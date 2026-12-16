"""QD3. Reconstruct sealed QD2 inputs for synthetic Silero and primary capture."""

from __future__ import annotations

import io
import json
import os
import struct
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

import bridge_proof_inputs as proof
import experiment as exp
import late_pressure as sealed
import quiet_memory as q
from corpus import FRAME, HZ
from experiment import require

PROTOCOL = "d457133b886dfb598dab7ade6cc1774fb4fd4995"
REFERENCE = "020a4c476f49d168413157e4072587ef0f93ef9cc463d38a65b7e4080e39017a"
MEASUREMENTS = "6b337898681ccbfd360fb3381319f7b8f15d7c6e5545556694321da2a401e417"
ROWS = 522
MANIFEST = "manifest.jsonl"


def source():
    result = q.source()
    for name in ("quiet_replay.py", "QUIET_REPLAY.md", "late_pressure.py"):
        result["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    for name in (
        "tests/voice_lab.rs",
        "src/runtime.rs",
        "src/dsp.rs",
        "src/hw/onnx/mod.rs",
        "src/hw/onnx/wake.rs",
        "src/paired/incomplete/coverage/starts.rs",
    ):
        key = "crates/nexa-audiod/" + name
        result["runners"][key] = exp.digest(exp.ROOT / key)
    return result


def wave_bytes(pcm):
    import numpy as np

    require(
        pcm.ndim == 1
        and pcm.dtype == np.dtype("<f4")
        and pcm.size % FRAME == 0
        and np.isfinite(pcm).all()
        and np.all((-1 <= pcm) & (pcm < 1)),
        "qd3_pcm",
    )
    s16 = (pcm * np.float32(32768)).astype("<i2")
    restored = s16.astype("<f4") / np.float32(32768)
    require(restored.tobytes() == pcm.tobytes(), "qd3_not_s16")
    data = io.BytesIO()
    with wave.open(data, "wb") as w:
        w.setparams((1, 2, HZ, 0, "NONE", ""))
        w.writeframes(s16.tobytes())
    energy = np.square(s16.reshape(-1, FRAME), dtype=np.int64).sum(axis=1)
    rms = (np.sqrt(energy / FRAME) / 32768).astype("<f4").tolist()
    return data.getvalue(), rms


def grid(bank):
    import numpy as np

    cases = q.validate(bank)
    stimuli = q.prefixes(bank, cases)
    for i, (family, level) in enumerate(q.TAILS):
        full, info = q.scene(family, level)
        tail = full[q.JOIN * FRAME : (q.JOIN + q.TAIL) * FRAME]
        for k, (group, signal) in enumerate([("control", None), *stimuli]):
            for p in q.LENGTHS:
                prefix = (
                    full[(q.JOIN - p) * FRAME : q.JOIN * FRAME]
                    if not k
                    else signal[: p * FRAME]
                )
                pcm = np.concatenate((prefix, tail))
                require(
                    pcm.size == (p + q.TAIL) * FRAME
                    and q.qf._sha(pcm[p * FRAME :]) == info["tail_sha256"],
                    "qd3_splice",
                )
                data, rms = wave_bytes(pcm)
                row = dict(
                    schema="nexa-synthetic-v1",
                    split="tune",
                    id=f"tune-{10+i}-{k:03}-{p}",
                    samples=pcm.size,
                    sha256=sealed.lp.sha(data),
                    pcm_f32le_sha256=q.qf._sha(pcm),
                    tail_sha256=info["tail_sha256"],
                    group=group,
                    tail=f"{family}_{level}",
                    prefix_frames=p,
                )
                yield row, data, rms
    require(q.validate(bank) == cases, "qd3_changed_bank")


def material(bank, directory, pin=None):
    """Use the generated grid as the sole allowlist, never user-provided WAV names."""
    sealed.external(bank)
    sealed.external(directory)
    require(
        bank.is_dir()
        and bank.name == "tune"
        and directory.parent.is_dir()
        and not directory.is_relative_to(bank)
        and not bank.is_relative_to(directory),
        "qd3_paths",
    )
    writing = pin is None
    if writing:
        directory.mkdir(mode=0o700)
    require(directory.is_dir() and not directory.is_symlink(), "qd3_directory")
    cases, levels, pins = {}, {}, {}
    manifest = bytearray()
    for case, data, rms in grid(bank):
        key = case["id"]
        require(key not in cases, "qd3_duplicate")
        cases[key] = case
        levels[key] = rms
        path = directory / (key + ".wav")
        if writing:
            with path.open("xb") as out:
                out.write(data)
        pins[path] = case["sha256"]
        manifest.extend(sealed.encode(case))
    require(
        len(cases) == ROWS
        and sum(c["group"] != "control" for c in cases.values()) == q.PAIRS,
        "qd3_incomplete_grid",
    )
    digest = sealed.lp.sha(manifest)
    file = directory / MANIFEST
    if writing:
        with file.open("xb") as out:
            out.write(manifest)
    else:
        require(pin == digest, "qd3_manifest")
    pins[file] = digest
    confirm(directory, pins)
    return cases, levels, pins


def confirm(directory, pins):
    require(set(directory.iterdir()) == set(pins), "qd3_unexpected_files")
    q.qf.signal.frozen.check_pins(pins)


F32 = q.qf.signal.f32
GATE = q.qf.GATES["primary"]
SILENT_VAD = F32(0.20)
SILENT_RMS = F32(0.004)
BAND = range(15, 26)


def reference(spec):
    require(spec[1] == REFERENCE, "qd3_wrong_qd2")
    report = sealed.parse(sealed.pinned(*spec))
    keys = ("overall", "by", "controls", "criterion", "paired_input_scores_sha256")
    require(
        report["schema"] == "nexa-quiet-memory-v1"
        and report["state"] == "complete"
        and report["preregistration"] == q.PROTOCOL
        and report["manifest_sha256"] == q.TUNE
        and report["measurements_sha256"] == MEASUREMENTS
        and q.digest({k: report[k] for k in keys}) == MEASUREMENTS,
        "qd3_qd2_identity",
    )
    return report


def indexed(raw, cases):
    lines = raw.splitlines()
    require(len(lines) == len(cases), "qd3_missing_rows")
    rows = {}
    for key, line in zip(cases, lines, strict=True):
        row = sealed.parse(line)
        require(
            row["id"] == key and row["sha256"] == cases[key]["sha256"],
            "qd3_order_or_wave",
        )
        rows[key] = row
    return rows


def probability(x):
    return proof.binder.timing(x) and x <= 1 and F32(x) == x


def validate_activity(activity, levels):
    for key, row in activity.items():
        frames = row["activity"]
        require(
            row.keys() == {"id", "sha256", "activity"}
            and type(frames) is list
            and len(frames) == len(levels[key]),
            "qd3_activity",
        )
        for pair, rms in zip(frames, levels[key], strict=True):
            require(
                type(pair) is list
                and len(pair) == 2
                and all(map(probability, pair))
                and pair[1] == rms,
                "qd3_vad_or_level",
            )


def validate_capture(events, cases):
    proof.validate_events(events, cases)
    for e in events.values():
        trace = e["trace"]
        high = sum(t[0] >= GATE for t in trace)
        require(
            all(probability(t[0]) and t[1] == 0 for t in trace)
            and all(t[0] == 0 for t in trace[:15])
            and e["detected"] + e["guard"] <= high
            and e["selected"] + e["no_speech"] + e["incomplete"] <= e["detected"]
            and e["selected"] <= len(e["clips"]) + e["dropped"],
            "qd3_non_primary_or_balance",
        )
        previous = 0
        for c in e["clips"]:
            require(
                c["kind"] == 1
                and c["shadow"] == ""
                and c["shadow_ms"] == 0
                and previous <= c["start"]
                and c["end"] % FRAME in (0, FRAME // 2)
                and c["score"] >= GATE
                and any(
                    t[0] == c["score"]
                    for t in trace[
                        c["start"] // FRAME : (c["end"] + FRAME - 1) // FRAME
                    ]
                ),
                "qd3_publication",
            )
            previous = c["end"]


def window(frames, stop, count):
    # stop includes the current frame as a one-based index.
    require(count in (15, 26) and count <= stop <= len(frames), "qd3_bounds")
    part = frames[stop - count : stop]
    vad = sum(v >= SILENT_VAD for v, _ in part)
    rms = sum(x > SILENT_RMS for _, x in part)
    return dict(
        low=not (vad or rms),
        vad_failed=vad,
        rms_failed=rms,
        zero_frames=sum(x == 0 for _, x in part),
        fits_after_32=stop >= 32 + count,
    )


def classify(scores, baseline, p):
    """Independent primary indicators. Never substitute a score for the absent P12."""
    require(
        len(scores) == len(baseline) == p + q.TAIL and p in q.LENGTHS,
        "qd3_wrong_length",
    )
    require(
        struct.pack("<15f", *scores[p + 25 :])
        == struct.pack("<15f", *baseline[p + 25 :]),
        "qd3_native_history",
    )
    a, b = ([v >= GATE for v in values] for values in (baseline, scores))
    first_a = next((i for i, v in enumerate(a) if v), len(a))
    first_b = next((i for i, v in enumerate(b) if v), len(b))
    result = []
    for i in range(p, len(b)):
        x, y = a[i], b[i]
        prior = i > min(first_a, first_b)
        result.append(
            dict(
                both=x and y,
                neither=not x and not y,
                changed_only=y and not x,
                control_only=x and not y,
                changed_rise=y and not b[i - 1],
                control_rise=x and not a[i - 1],
                changed_carry=y and b[i - 1],
                control_carry=x and a[i - 1],
                changed_first=i == first_b,
                control_first=i == first_a,
                direct=y and not x and not prior,
                reverse=x and not y and not prior,
                changed_only_prior=y and not x and prior,
                control_only_prior=x and not y and prior,
            )
        )
    return result


class Contrast:
    def __init__(self):
        self.frames = [Counter() for _ in range(q.TAIL)]
        self.pairs = Counter()

    def add(self, rows):
        self.pairs["n"] += 1
        for dest, row in zip(self.frames, rows, strict=True):
            dest.update({k: int(v) for k, v in row.items()})
        self.pairs.update({k for j in BAND for k, v in rows[j - 1].items() if v})

    def verify(self, ref):
        require(
            ref["n"] == self.pairs["n"] and len(ref["by_frame"]) == q.TAIL,
            "qd3_qd2_denominator",
        )
        for dest, expected in zip(self.frames, ref["by_frame"], strict=True):
            require(
                all(expected["primary_" + k] == v for k, v in dest.items()),
                "qd3_threshold_mismatch",
            )
        require(
            all(
                ref["pairs_15_25"]["primary_" + k] == self.pairs[k]
                for k in self.frames[0]
            ),
            "qd3_pair_mismatch",
        )


def control(row, scores, ref):
    import numpy as np

    expected = ref["controls"][row["tail"]]["controls"][str(row["prefix_frames"])]
    require(
        row["pcm_f32le_sha256"] == expected["pcm"]
        and row["tail_sha256"] == expected["tail"],
        "qd3_control_pcm",
    )
    return (
        q.qf._sha(np.asarray(scores[15:], dtype="<f4")) == expected["scores"]["primary"]
    )


def late(frames, rows, p):
    hits = []
    for j in BAND:
        row = rows[j - 1]
        if row["both"] or row["changed_only"]:
            hits.append(
                dict(
                    j=j,
                    first=row["changed_first"],
                    exclusive=row["changed_only"],
                    direct=row["direct"],
                    carry=row["changed_carry"],
                    remaining=len(frames) - (p + j),
                    w15=window(frames, p + j, 15),
                    w26=window(frames, p + j, 26),
                )
            )
    return hits


def quality(events):
    counts = Counter(n=0, low15=0, low26=0, low15_only=0)
    for e in events:
        short, long = e["w15"], e["w26"]
        counts.update(
            n=1,
            low15=int(short["low"]),
            low26=int(long["low"]),
            low15_only=int(short["low"] and not long["low"]),
        )
        for name, win in (("15", short), ("26", long)):
            counts.update(
                {
                    k + name: int(bool(win[k]))
                    for k in (
                        "vad_failed",
                        "rms_failed",
                        "zero_frames",
                        "fits_after_32",
                    )
                }
            )
    return counts


def summarize(rows):
    events = [e for row in rows for e in row["late"]]
    totals = Counter()
    for row in rows:
        totals.update(row["wave_counts"])
    return dict(
        waves=len(rows),
        waves_with_late=sum(bool(row["late"]) for row in rows),
        wave_counts=totals,
        all_crossed_frames=quality(events),
        carry=quality(e for e in events if e["carry"]),
        first_in_band=quality(row["late"][0] for row in rows if row["late"]),
        first_since_start=quality(e for e in events if e["first"]),
        exclusive_first=quality(e for e in events if e["direct"]),
    )


def evaluate(cases, activity, events, ref):
    baselines = {}
    exact = 0
    overall = Contrast()
    groups = {k: defaultdict(Contrast) for k in ("prefix", "length", "tail")}
    rows = []
    for key, case in cases.items():
        p, tail, group = case["prefix_frames"], case["tail"], case["group"]
        event = events[key]
        scores = [t[0] for t in event["trace"]]
        if group == "control":
            require((p, tail) not in baselines, "qd3_duplicate_control")
            exact += int(control(case, scores, ref))
            baselines[p, tail] = scores
        paired = classify(scores, baselines[p, tail], p)
        if group != "control":
            for table in (
                overall,
                groups["prefix"][group],
                groups["length"][str(p)],
                groups["tail"][tail],
            ):
                table.add(paired)
        counts = {name: event[name] for name in proof.COUNTERS}
        counts["clips"] = len(event["clips"])
        rows.append(
            dict(
                id=key,
                prefix_frames=p,
                group=group,
                tail=tail,
                wave_counts=counts,
                late=late(activity[key]["activity"], paired, p),
            )
        )

    require(len(baselines) == 18 and overall.pairs["n"] == q.PAIRS, "qd3_coverage")
    overall.verify(ref["overall"])
    for name, cells in groups.items():
        require(cells.keys() == ref["by"][name].keys(), "qd3_groups")
        for label, table in cells.items():
            table.verify(ref["by"][name][label])
    changed = [r for r in rows if r["group"] != "control"]
    treatments = summarize(changed)
    focus = treatments["exclusive_first"]
    require(
        focus["n"] == ref["criterion"]["primary_exclusive_first"], "qd3_direct_count"
    )
    return dict(
        criterion=dict(
            direct=focus["n"],
            low15=focus["low15"],
            low26=focus["low26"],
            low15_only=focus["low15_only"],
            acoustic_match=bool(focus["low15"]),
        ),
        paired_crossings=overall.pairs,
        positions_checked=q.PAIRS * q.TAIL,
        exact_control_scores=exact,
        controls=summarize([r for r in rows if r["group"] == "control"]),
        treatments=treatments,
        by_prefix={
            g: summarize([r for r in changed if r["group"] == g])
            for g in groups["prefix"]
        },
        late_waves=[r for r in rows if r["late"]],
    )


def score(args, before, cases, levels, pins):
    target = sealed.external(args.report)
    require(
        target.parent.is_dir()
        and not target.is_relative_to(args.dir)
        and not target.is_relative_to(args.bank),
        "qd3_report_path",
    )
    evidence = {
        Path(spec[0]): spec[1] for spec in (args.qd2, args.activity, args.capture)
    }
    require(
        len(evidence) == 3
        and target not in evidence
        and not set(pins).intersection(evidence),
        "qd3_overlapping_artifacts",
    )
    ref = reference(args.qd2)
    activity = indexed(sealed.pinned(*args.activity), cases)
    events = indexed(sealed.pinned(*args.capture), cases)
    validate_activity(activity, levels)
    validate_capture(events, cases)
    result = evaluate(cases, activity, events, ref)
    report = dict(
        schema="nexa-quiet-replay-v1",
        preregistration=PROTOCOL,
        source=before,
        manifest_sha256=args.manifest,
        qd2_sha256=REFERENCE,
        activity_sha256=args.activity[1],
        capture_sha256=args.capture[1],
        tune_sha256=q.TUNE,
        measurements_sha256=q.digest(result),
        synthetic_only=True,
        private_coverage_observed=False,
        opening_frame_observed=False,
        completed_observed=False,
        production_authorized=False,
        **result,
    )
    confirm(args.dir, pins)
    proof.check_pins(evidence)
    require(before == source(), "qd3_checkout")
    if args.verify is None:
        pin = sealed.save(target, report)
    else:
        pin = args.verify
        require(
            sealed.pinned(target, pin) == sealed.encode(report), "qd3_report_mismatch"
        )
    return dict(
        sha256=pin,
        criterion=result["criterion"],
        exact_control_scores=result["exact_control_scores"],
        measurements_sha256=report["measurements_sha256"],
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("generate", "check", "score"):
        sub = modes.add_parser(name, allow_abbrev=False)
        sub.add_argument("--bank", type=Path, required=True)
        sub.add_argument("--dir", type=Path, required=True)
        if name != "generate":
            sub.add_argument("--manifest", required=True)
        if name == "score":
            for field in ("qd2", "activity", "capture"):
                sub.add_argument(
                    "--" + field, nargs=2, metavar=("FILE", "SHA256"), required=True
                )
            sub.add_argument("--report", type=Path, required=True)
            sub.add_argument("--verify", metavar="REPORT_SHA256")
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        before = source()
        cases, levels, pins = material(
            args.bank, args.dir, getattr(args, "manifest", None)
        )
        require(source() == before, "qd3_checkout")
        output = dict(cases=len(cases), sha256=pins[args.dir / MANIFEST])
        if args.mode == "score":
            output = score(args, before, cases, levels, pins)
        print(json.dumps(output, allow_nan=False, sort_keys=True))
        return 0
    except exp.Invalid as exc:
        print(str(exc), file=sys.stderr)
    except Exception:
        print("qd3_invalid_inputs", file=sys.stderr)
    finally:
        os.umask(previous)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

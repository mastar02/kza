"""HF5-C. Fixed synthetic peer windows, cold Silero, optional native witness."""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import endpoint_reads as ep
import experiment as exp
import quiet_floor
import wake_contrast
from adapt_window import BLOCK, CONTEXT
from boundary_audit import read
from corpus import FRAME, HZ
from experiment import Invalid, require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

PROTOCOL = "ef433b6a4f139380d3b1a1905f00227056c8a2909d6be3a46086f47361d5ff07"
TUNE = "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da"
VAD = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
ITEMS = {1: "request", 18: "no_name", 43: "conversation", 55: "mention"}
LEVELS = ("0.004", "0.012")
FRAMES, N, SIZE = 25, 32000, 184
LIMIT = 2**20


def _gain(source, level):
    rms = math.sqrt(float(np.square(source, dtype=np.float64).mean()))
    require(rms > 0 and math.isfinite(rms), "hf5_rms")
    return float(level) * 32768 / rms


def _s16(source, gain):
    y = np.rint(np.multiply(source, gain, dtype=np.float64))
    require(y.shape == (N,) and np.isfinite(y).all(), "hf5_window")
    return y.clip(-32768, 32767).astype("<i2")


def _voices(root):
    bank = root / "tune"
    cases, pin = ep.grid(bank, "tune")
    require(pin == TUNE, "hf5_tune")
    for voice in range(3):
        for item, content in ITEMS.items():
            for p, profile in enumerate(("near", "far")):
                key = f"tune-{voice}-{item:03}-{p}"
                row = cases[key]
                start, end = row["onset"], row["end"]
                require(
                    row["schema"] == "nexa-synthetic-v1"
                    and row["split"] == "tune"
                    and row["profile"] == profile
                    and 29440 <= start <= end - 2560
                    and end + 29440 <= row["samples"],
                    "hf5_marks",
                )
                src = ep.pcm(read(bank / f"{key}.wav", LIMIT), row)
                crops = dict(
                    main=start - 1600, first_160=start - 29440, last_160=end - 2560
                )
                for level in LEVELS:
                    gain = _gain(src[crops["main"] : crops["main"] + N], level)
                    for group, offset in crops.items():
                        yield (
                            _s16(src[offset : offset + N], gain),
                            dict(
                                group=group,
                                content=content,
                                voice=voice,
                                profile=profile,
                                level=level,
                            ),
                        )


def _controls():
    mains = quiet_floor.waveform("mains", 512)
    for name in ("white", "filtered", "mains", "pulsed", "tone", "knocks"):
        track = None
        if name == "mains":
            track = mains
        elif name != "tone":
            track = quiet_floor.waveform("white" if name == "knocks" else name, 512)
        for take, frame in enumerate((0, 250, 500)):
            if track is None:
                raw = np.sin((2 * np.pi * (250, 440, 1000)[take] / HZ) * np.arange(N))
            else:
                raw = track[frame * FRAME : frame * FRAME + N]
                if name == "knocks":
                    amp = np.zeros(N, np.int32)
                    for i in (3, 12, 20):
                        amp[i * FRAME : i * FRAME + 640] = np.arange(640, 0, -1)
                    raw = raw * amp
            for level in LEVELS:
                yield (
                    _s16(raw, _gain(raw, level)),
                    dict(group="control", family=name, take=take, level=level),
                )

    quiet = np.zeros(N, "<i2")
    tail = quiet.copy()
    tail[-256:] = 32767
    for family, pcm in (
        ("silence", quiet),
        ("dc", np.full(N, 32767, "<i2")),
        ("saturated", _s16(mains[:N], 128)),
        ("tail_16ms", tail),
    ):
        yield pcm, dict(group="control", family=family, level="fixed")


def windows(root):
    """Regenerate the 184 ephemeral S16LE vectors from the sealed training set."""
    require(root == exp.outside(root) and root.is_dir(), "hf5_root")
    require(
        exp.digest(Path(__file__).with_name("PEER_VOICE.md")) == PROTOCOL
        and (FRAME, HZ, BLOCK, CONTEXT) == (1280, 16000, 512, 64),
        "hf5_protocol",
    )
    seen = set()
    for source in (_voices(root), _controls()):
        for pcm, meta in source:
            pcm.setflags(write=False)
            pin = sha(pcm.tobytes())
            require(pin not in seen, "hf5_repeat")
            seen.add(pin)
            yield pin, pcm, meta
    require(len(seen) == SIZE, "hf5_grid")


def _seal(pins):
    return sha("".join(p + "\n" for p in pins).encode("ascii"))


def peaks(session, pcm):
    """Drop the last half-block. Each 512 belongs to the frame of its last sample."""
    require(
        isinstance(pcm, np.ndarray)
        and pcm.dtype == np.dtype("<i2")
        and pcm.shape == (N,),
        "hf5_s16",
    )
    audio = pcm.astype(np.float32) / np.float32(32768)
    rate = np.array(HZ, np.int64)
    state = np.zeros((2, 1, 128), np.float32)
    block = np.zeros((1, CONTEXT + BLOCK), np.float32)
    values = np.zeros(FRAMES, "<f4")
    for end in range(BLOCK, N + 1, BLOCK):
        block[0, CONTEXT:] = audio[end - BLOCK : end]
        score, state = session.run(
            ["output", "stateN"], dict(input=block, state=state, sr=rate)
        )
        require(
            score.shape == (1, 1)
            and state.shape == (2, 1, 128)
            and score.dtype == state.dtype == np.float32
            and np.isfinite(state).all()
            and 0 <= score.item() <= 1,
            "hf5_vad",
        )
        frame = (end - 1) // FRAME
        values[frame] = max(values[frame], score.item())
        block[0, :CONTEXT] = audio[end - CONTEXT : end]
    return values


def _run_length(values):
    longest = run = 0
    for hit in values >= 0.5:
        run = run + 1 if hit else 0
        longest = max(longest, run)
    return longest


def _native(raw, digest, pins):
    require(
        type(raw) is bytes and 0 < len(raw) <= LIMIT and sha(raw) == digest,
        "hf5_witness_sha",
    )
    rows = {}
    for line in raw.splitlines():
        row = parse(line)
        require(set(row) == {"pcm_sha256", "peaks", "detected"}, "hf5_fields")
        key, bits = row["pcm_sha256"], row["peaks"]
        require(
            type(key) is str
            and key in pins
            and key not in rows
            and type(row["detected"]) is bool
            and type(bits) is list
            and len(bits) == FRAMES
            and all(type(x) is int and 0 <= x < 2**32 for x in bits),
            "hf5_native_row",
        )
        scores = np.asarray(bits, dtype="<u4").view("<f4")
        require(np.all((scores >= 0) & (scores <= 1)), "hf5_native_probability")
        rows[key] = (scores, row["detected"])
    require(rows.keys() == set(pins), "hf5_coverage")
    return rows


def _compare(scores, witness):
    peaks_changed = windows_changed = crossings = 0
    native_rule = python_observer = native_observer = 0
    max_error = 0.0
    for pin, values in scores.items():
        rust, observed = witness[pin]
        diff = int(np.count_nonzero(values.view("<u4") != rust.view("<u4")))
        peaks_changed += diff
        windows_changed += diff > 0
        max_error = max(
            max_error, float(np.max(np.abs(values.astype(np.float64) - rust)))
        )
        crossings += int(np.count_nonzero((values >= 0.5) != (rust >= 0.5)))
        ref, alt = _run_length(values) >= 3, _run_length(rust) >= 3
        native_rule += ref != alt
        python_observer += ref != observed
        native_observer += alt != observed
    return dict(
        windows=len(scores),
        peaks=len(scores) * FRAMES,
        changed_windows=windows_changed,
        changed_peaks=peaks_changed,
        changed_crossings=crossings,
        max_abs_error=max_error,
        python_vs_native_rule=native_rule,
        python_vs_observer=python_observer,
        native_rule_vs_observer=native_observer,
        exact=peaks_changed == python_observer == 0,
    )


def _observation(meta, pcm, values):
    energy = np.square(pcm.reshape(FRAMES, FRAME), dtype=np.int64).sum(axis=1)
    full = FRAME * 32768**2
    run = _run_length(values)
    return dict(
        **meta,
        detected=run >= 3,
        longest=run,
        rms=math.sqrt(int(energy.sum()) / (full * FRAMES)),
        raised=int(np.count_nonzero(energy * 250**2 >= full)),
        strong=int(np.count_nonzero(energy * 250**2 >= 9 * full)),
    )


def _stats(rows):
    total = len(rows)
    hits = sum(r["detected"] for r in rows)
    return dict(
        windows=total,
        detected=hits,
        fraction=hits / total,
        longest_histogram=dict(Counter(str(r["longest"]) for r in rows)),
        mean_rms=math.fsum(r["rms"] for r in rows) / total,
        frames=total * FRAMES,
        raised_frames=sum(r["raised"] for r in rows),
        strong_frames=sum(r["strong"] for r in rows),
    )


def _summary(rows):
    def group(key, val):
        return [r for r in rows if r[key] == val]

    out = _stats(rows)
    for key in ("level", "family", "voice", "profile", "content"):
        if key in rows[0]:
            out["by_" + key] = {
                str(v): _stats(group(key, v)) for v in sorted({r[key] for r in rows})
            }
    keys = ("family", "take", "voice", "profile", "content")
    low, high = (group("level", level) for level in LEVELS)
    pairs = []
    for a, b in zip(low, high, strict=True):
        require(all(a.get(k) == b.get(k) for k in keys), "hf5_level_pair")
        pairs.append((a["detected"], b["detected"]))
    out["paired_levels"] = dict(
        pairs=len(pairs),
        both=pairs.count((True, True)),
        neither=pairs.count((False, False)),
        gained=pairs.count((False, True)),
        lost=pairs.count((True, False)),
    )
    return out


def _source():
    src = exp.source()
    for module in (
        "peer_voice",
        "quiet_floor",
        "wake_contrast",
        "adapt_window",
        "endpoint_reads",
        "boundary_audit",
        "phase_repeat_inputs",
        "hybrid_run",
    ):
        src["runners"][f"tests-v2/voice_lab/{module}.py"] = exp.digest(
            exp.LAB / f"{module}.py"
        )
    return src


def _engine(path):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    return wake_contrast.session(path), ort.__version__


def run(root, raw=None, rust_sha=None):
    source = _source()
    pins = [key for key, _, _ in windows(root)]
    witness = None if raw is None and rust_sha is None else _native(raw, rust_sha, pins)
    path = root / "assets/models/vad/silero_vad.onnx"

    def model():
        require(sha(read(path, 8 * LIMIT)) == VAD, "hf5_model")
        return exp.stamps({"vad": path})

    state = model()
    session, version = _engine(path)
    scores, groups = {}, {}
    for key, pcm, meta in windows(root):
        values = peaks(session, pcm)
        scores[key] = values
        groups.setdefault(meta["group"], []).append(_observation(meta, pcm, values))
    require(
        list(scores) == pins and model() == state and source == _source(), "hf5_drift"
    )
    # Last four inputs are silence, DC, clipping and the unconsumed tail.
    require(scores[pins[-4]].tobytes() == scores[pins[-1]].tobytes(), "hf5_remainder")
    return dict(
        schema="nexa-hf5-c-v1",
        source=source,
        protocol=PROTOCOL,
        manifest=TUNE,
        silero=VAD,
        onnxruntime=version,
        numpy=np.__version__,
        windows=len(pins),
        pcm_order_sha256=_seal(pins),
        peaks_f32le_sha256=sha(b"".join(x.tobytes() for x in scores.values())),
        by_group={key: _summary(rows) for key, rows in groups.items()},
        rust_sha256=rust_sha,
        comparison=None if witness is None else _compare(scores, witness),
        production_authorized_by_report=False,
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rust-sha")
    mode.add_argument("--seal", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.seal:
            print(_seal(key for key, _, _ in windows(args.root)))
        else:
            raw = None
            if args.rust_sha is not None:
                require(re.fullmatch("[a-f0-9]{64}", args.rust_sha), "hf5_digest")
                raw = sys.stdin.buffer.read(LIMIT + 1)
            print(encode(run(args.root, raw, args.rust_sha)).decode(), end="")
    except Invalid as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception:
        print("hf5_measurement_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

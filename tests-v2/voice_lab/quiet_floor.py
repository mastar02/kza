"""QF1. Paired detector thresholds on synthesized, speech-free PCM16."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import experiment as exp
import wake_contrast as contrast
import wake_signal as signal
from corpus import FRAME, HZ
from experiment import require

PROTOCOL = "433cc79df74ed0adb0c143d55b18e486a0923fda"
FRAMES = 750
CHECK, LEAD, TAIL = 150, 30, 10
LEVELS = (1, 12, 40, 90, 130, 256, 512)
SEEDS = {"white": 20261216, "filtered": 20261217, "mains": 20261218, "pulsed": 20261219}
PULSES = ((16, 1), (2, 4), (12, 0.25), (3, 2), (7, 1), (10, 0))
FILES = {"primary": "nexa.onnx", "probe": "probe-12.onnx"}
GATES = signal.GATES
CELLS = ("neither", "probe_only", "primary_only", "both")
PHASES = ("full", "warmup", "steady")


def source():
    src = signal.source()
    for name in (
        "quiet_floor.py",
        "QUIET_FLOOR.md",
        "wake_contrast.py",
        "wake_contrast_fit.py",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return src


def _sha(samples):
    return hashlib.sha256(samples.tobytes()).hexdigest()


def waveform(family, level):
    """Rewind only between scenes. Matched levels reuse the same realization."""
    import numpy as np

    n = FRAMES * FRAME
    require(type(level) is int, "qf1_level")
    if (family, level) == ("zero", 0):
        return np.zeros(n, dtype="<i2")
    require(family in SEEDS and level in LEVELS, "qf1_scene")
    rng = np.random.PCG64(SEEDS[family])
    raw = rng.random_raw(n + (31 if family == "filtered" else 0))
    x = ((raw >> 48).astype(np.float64) - 32767.5) / 32768
    if family == "filtered":
        sums = np.empty(n + 32, dtype=np.float64)
        sums[0] = 0
        np.cumsum(x, out=sums[1:])
        x = (sums[32:] - sums[:-32]) / 32
    elif family == "mains":
        phase = (np.arange(n) % 320) * (2 * np.pi / 320)
        x = np.sin(phase) + 0.45 * np.sin(2 * phase + 1.2) + 0.15 * x
    elif family == "pulsed":
        envelope = [gain for length, gain in PULSES for _ in range(length)]
        x.reshape(FRAMES, FRAME)[:] *= np.resize(envelope, FRAMES)[:, None]
    y = np.rint(x * (level / math.sqrt(float(np.mean(x * x)))))
    require(np.isfinite(y).all() and np.max(np.abs(y)) < 32768, "qf1_saturation")
    return y.astype("<i2")


def prepare(samples):
    import numpy as np

    require(
        samples.dtype == np.dtype("<i2") and samples.shape == (FRAMES * FRAME,),
        "qf1_pcm",
    )

    def stats(data):
        energy = int(np.square(data, dtype=np.int64).sum())
        return dict(
            rms=math.sqrt(energy / len(data)),
            zero_samples=int(data.size - np.count_nonzero(data)),
            zero_frames=int(np.all(data.reshape(FRAMES, FRAME) == 0, axis=1).sum()),
            sha256=_sha(data),
        )

    pcm = samples.astype(np.float32) / np.float32(32768)
    pcm.setflags(write=False)
    effective = np.trunc(pcm * np.float32(32767)).astype("<i2")
    return pcm, dict(
        s16=stats(samples),
        effective=stats(effective),
        pcm_f32le_sha256=_sha(pcm.astype("<f4", copy=False)),
    )


def scan(pcm, stream, heads):
    """One front-end call over the whole scene, with each head's own window."""
    import numpy as np

    vectors = stream(pcm)
    n = pcm.size // FRAME
    require(
        vectors.shape == (n, 96)
        and vectors.dtype == np.float32
        and np.isfinite(vectors).all()
        and set(heads) == set(FILES),
        "qf1_vectors",
    )
    result = {}
    for name in FILES:
        head = heads[name]
        window = head.window
        require(type(window) is int and 1 <= window <= min(n, 120), "qf1_window")
        scores = [None] * (window - 1)
        for end in range(window, n + 1):
            x = vectors[None, end - window : end]
            (value,) = head.session.run(None, {head.name: x})
            require(
                value.size == 1
                and value.dtype == np.float32
                and 0 <= value.item() <= 1,
                "qf1_score",
            )
            scores.append(float(value.item()))
        result[name] = scores
    return result


def verify(pcm, scores, warm, stream, heads, replay):
    """Independent 12-second oracle. Its lead and tail never enter the study."""
    import numpy as np

    prefix = pcm[: CHECK * FRAME]
    start = time.perf_counter()
    result = replay.evaluate(prefix)
    replay_s = time.perf_counter() - start
    require(result is not None and result.recipe == signal.RECIPE, "qf1_replay")
    padded = scan(np.pad(prefix, (LEAD * FRAME, TAIL * FRAME)), stream, heads)
    peaks = {}
    for name in FILES:
        observed = getattr(result, name + "_peak")
        position = getattr(result, name + "_frame")
        # WakeReplay uses score zero until a head's full window is available.
        check = [0.0 if value is None else value for value in padded[name][LEAD:]]
        peak = max(check)
        require(
            type(observed) is float
            and observed == peak
            and type(position) is int
            and position == check.index(peak) + 1
            and warm < CHECK
            and check[warm:CHECK] == scores[name][warm:CHECK],
            "qf1_peak_or_history_mismatch",
        )
        peaks[name] = dict(peak=peak, frame=position, in_tail=position > CHECK)
    return dict(heads=peaks, matched_frames=CHECK - warm, replay_s=replay_s)


def _cell(primary, probe):
    return CELLS[2 * int(primary) + int(probe)]


def phase(scores, begin, stop):
    """Frame numbers are absolute within the scene. Episodes belong to their onset."""
    require(
        0 <= begin < stop and all(len(scores[k]) >= stop for k in FILES), "qf1_range"
    )
    heads = {}
    for name, gate in GATES.items():
        series = scores[name]
        high = begin > 0 and series[begin - 1] is not None and series[begin - 1] >= gate
        pending = crossed = episodes = carry = 0
        peak = position = None
        for i in range(begin, stop):
            score = series[i]
            if score is None:
                pending += 1
                continue
            if peak is None or score > peak:
                peak, position = score, i + 1
            current = score >= gate
            if current:
                crossed += 1
                episodes += int(not high)
                carry += int(i == begin and high)
            high = current
        heads[name] = dict(
            pending_frames=pending,
            crossed_frames=crossed,
            episodes=episodes,
            carry_in=carry,
            peak=peak,
            peak_frame=position,
        )
    paired = Counter()
    for i in range(begin, stop):
        a, b = scores["primary"][i], scores["probe"][i]
        if a is not None and b is not None:
            paired[_cell(a >= GATES["primary"], b >= GATES["probe"])] += 1
    return dict(
        frames=stop - begin, heads=heads, paired_frames={k: paired[k] for k in CELLS}
    )


def aggregate(rows):
    require(rows, "qf1_empty_group")
    result = {"scenes": len(rows)}
    for part in PHASES:
        phases = [r[part] for r in rows]
        heads = {}
        for name in FILES:
            values = [p["heads"][name] for p in phases]
            counts = {
                k: sum(v[k] for v in values)
                for k in ("pending_frames", "crossed_frames", "episodes", "carry_in")
            }
            heads[name] = dict(
                **counts,
                peak=max(v["peak"] for v in values),
                crossing_scenes=sum(v["crossed_frames"] > 0 for v in values),
            )
        scenes = Counter(
            _cell(
                p["heads"]["primary"]["crossed_frames"] > 0,
                p["heads"]["probe"]["crossed_frames"] > 0,
            )
            for p in phases
        )
        result[part] = dict(
            frames=sum(p["frames"] for p in phases),
            heads=heads,
            paired_frames={
                k: sum(p["paired_frames"][k] for p in phases) for k in CELLS
            },
            paired_scenes={k: scenes[k] for k in CELLS},
        )
    return result


def criterion(rows):
    def compare(selected):
        cells = aggregate(selected)["steady"]["paired_scenes"]
        delta = cells["primary_only"] - cells["probe_only"]
        return dict(
            scenes=len(selected),
            paired_scenes=cells,
            difference=delta,
            more_primary=delta > 0,
        )

    nonzero = [r for r in rows if r["level"] != 0]
    return dict(
        nonzero=compare(nonzero),
        through_130=compare([r for r in nonzero if r["level"] <= 130]),
        zero=compare([r for r in rows if r["level"] == 0]),
    )


def load_models(assets):
    replay, files, meta = signal.runtime(assets)
    import onnxruntime as ort
    from nexa_ml import wake_replay

    ort.disable_telemetry_events()
    require(
        (wake_replay._FRAME, wake_replay._LEAD, wake_replay._TAIL)
        == (FRAME, LEAD, TAIL)
        and (FRAME, HZ) == (1280, 16000)
        and GATES == {"primary": signal.f32(0.40), "probe": signal.f32(0.90)},
        "qf1_replay_contract",
    )
    stamps = exp.stamps(files)
    stream = contrast.Stream(files)
    # contrast.detector is specialized to a twelve-frame head. The base
    # detector must retain the window in its own verified model.
    heads = {
        name: wake_replay._Head.open(contrast.session(files[file]))
        for name, file in FILES.items()
    }
    require(heads["probe"].window == 12, "qf1_probe_window")
    return replay, stream, heads, files, stamps, meta


def scene(family, level, warm, replay, stream, heads):
    import numpy as np

    start = time.perf_counter()
    pcm, stats = prepare(waveform(family, level))
    generated = time.perf_counter()
    scores = scan(pcm, stream, heads)
    scanned = time.perf_counter()
    control = verify(pcm, scores, warm, stream, heads, replay)
    checked = time.perf_counter()
    hashes = {
        name: _sha(np.asarray(scores[name][head.window - 1 :], dtype="<f4"))
        for name, head in heads.items()
    }
    require(
        stats["pcm_f32le_sha256"] == _sha(pcm.astype("<f4", copy=False)),
        "qf1_mutated_pcm",
    )
    times = dict(
        generate_s=generated - start,
        continuous_s=scanned - generated,
        check_s=checked - scanned,
        replay_s=control.pop("replay_s"),
    )
    row = dict(
        family=family,
        level=level,
        signal=stats,
        scores_f32le_sha256=hashes,
        verification=control,
        full=phase(scores, 0, FRAMES),
        warmup=phase(scores, 0, warm),
        steady=phase(scores, warm, FRAMES),
    )
    return row, times


def measure(replay, stream, heads):
    warm = max(30, max(h.window for h in heads.values()) + 10)
    grid = [("zero", 0)] + [(f, level) for f in SEEDS for level in LEVELS]
    rows = []
    elapsed = Counter()
    for family, level in grid:
        row, times = scene(family, level, warm, replay, stream, heads)
        if not rows:
            elapsed["first_replay_s"] = times["replay_s"]
        elapsed.update(times)
        rows.append(row)
    frozen = json.dumps(
        rows, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    return dict(
        settings=dict(
            hz=HZ,
            frame_samples=FRAME,
            frames_per_scene=FRAMES,
            warmup_frames=warm,
            evidence_seconds=len(rows) * FRAMES * FRAME / HZ,
            gates=GATES,
            seeds=SEEDS,
            pulses=[list(pair) for pair in PULSES],
            windows={name: h.window for name, h in heads.items()},
            check_frames=CHECK,
            check_lead=LEAD,
            check_tail=TAIL,
            provider="CPUExecutionProvider",
            workers=1,
            threads=1,
        ),
        measurements_sha256=hashlib.sha256(frozen).hexdigest(),
        timings=dict(elapsed),
        scenes=rows,
        overall=aggregate(rows),
        by_family={
            f: aggregate([r for r in rows if r["family"] == f])
            for f in ("zero", *SEEDS)
        },
        by_level={
            str(level): aggregate([r for r in rows if r["level"] == level])
            for level in (0, *LEVELS)
        },
        criterion=criterion(rows),
    )


def _paths(args):
    assets, target = args.assets, args.output
    require(
        all(p.is_absolute() and exp.outside(p) == p for p in (assets, target))
        and assets.is_dir()
        and target.parent.is_dir()
        and not target.is_relative_to(assets)
        and not target.is_symlink()
        and not target.exists(),
        "qf1_paths",
    )
    return assets, target


def publish(target, report):
    data = (
        json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n"
    ).encode()
    # A complete private file becomes visible in one step. A concurrent
    # producer that got there first keeps its result.
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / "report.json"
        with path.open("xb") as f:
            f.write(data)
        path.chmod(0o600)
        os.link(path, target)


def run(args):
    from datetime import UTC, datetime

    assets, target = _paths(args)
    src = source()
    start = datetime.now(UTC).isoformat()
    t0 = time.perf_counter()
    replay, stream, heads, files, stamps, meta = load_models(assets)
    t1 = time.perf_counter()
    result = measure(replay, stream, heads)
    require(
        all(
            p.resolve() == p and exp.digest(p) == meta["sha256"][k]
            for k, p in files.items()
        )
        and exp.stamps(files) == stamps
        and source() == src
        and _paths(args) == (assets, target),
        "qf1_inputs_changed",
    )
    result["timings"].update(initialization_s=t1 - t0, total_s=time.perf_counter() - t0)
    report = dict(
        schema="nexa-quiet-floor-v1",
        state="complete",
        preregistration=PROTOCOL,
        source=src,
        runtime=meta,
        started=start,
        ended=datetime.now(UTC).isoformat(),
        synthetic_only=True,
        asr_measured=False,
        actions_measured=False,
        production_authorized_by_report=False,
        **result,
    )
    publish(target, report)
    return report


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    # Set these before the first optional import of NumPy or ORT in this CLI.
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    try:
        report = run(args)
    except Exception:
        print("No se pudo validar la medición QF1.", file=sys.stderr)
        return 2
    print(json.dumps(report["criterion"], sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

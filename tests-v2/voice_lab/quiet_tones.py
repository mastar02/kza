"""QD5. Synthetic low-level tones, paired mel inputs and shared causal Silero."""

from __future__ import annotations

import copy
import itertools
import json
import os
import platform
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

import experiment as exp
import mic_masks_signal as vad
import quiet_memory as q
import quiet_replay as replay
from corpus import FRAME, HZ
from experiment import require
from quiet_replay import sealed

PROTOCOL = "4ba75be0440662353555f2ba4163d27e21ac4b6e"
ORT = "1.24.3"
PRIMARY = "9d72210e285f2b6b940b7ebd686154552fa02d70d8084b72289674d5421fac11"
FREQUENCIES = (
    50,
    100,
    200,
    375,
    733,
    1000,
    1475,
    1800,
    2200,
    2700,
    3000,
    3413,
    4100,
    5100,
    6000,
    7050,
)
LEVELS = (1, 3, 12, 22, 90, 130)
PROFILES = ("steady", "modulated")
FRAMES = 88
SAMPLES = FRAMES * FRAME
OVERLAP = 480
ARMS = "ABC"
PAIRS = ("AB", "AC", "BC")
GATES = q.qf.GATES


class Scene(NamedTuple):
    hz: int
    level: int
    profile: str
    phase: int


def grid():
    tones = itertools.product(FREQUENCIES, LEVELS, PROFILES, range(4))
    cases = [Scene(*row) for row in tones]
    cases.append(Scene(0, 0, "zero", 0))
    cases.extend(Scene(0, n, k, 0) for k in q.qf.SEEDS for n in (1, 12, 90, 130))
    require(len(cases) == len(set(cases)) == 785, "qd5_grid")
    return cases


def waveform(case):
    if case.hz == 0:
        return q.qf.waveform(case.profile, case.level)[:SAMPLES]
    i = np.arange(SAMPLES, dtype=np.int64)
    angle = 2 * np.pi * ((case.hz * i) % HZ) / HZ + case.phase * np.pi / 8
    y = (case.level * np.sqrt(2.0)) * np.sin(angle)
    if case.profile == "modulated":
        y *= 0.15 + 0.85 * np.sin(np.pi * (i % 7040) / 7040) ** 2
    y = np.rint(y)
    require(np.isfinite(y).all() and np.abs(y).max() < 32768, "qd5_saturation")
    return y.astype("<i2")


def native(pcm):
    return np.trunc(np.clip(pcm, -1, 1) * np.float32(32767))


def domain_check():
    n = np.arange(-32768, 32768, dtype=np.int32)
    x = n.astype("<f4") / np.float32(32768)
    a = native(x)
    require(
        a.dtype == np.float32
        and np.array_equal(a, n - np.sign(n))
        and np.array_equal(np.signbit(a), n < 0),
        "qd5_domain",
    )


def energy(x):
    return np.square(x.reshape(-1, FRAME), dtype=np.float64).sum(axis=1)


def inputs(samples):
    require(samples.dtype == np.dtype("<i2") and samples.shape == (SAMPLES,), "qd5_s16")
    b = samples.astype("<f4")
    pcm = b / np.float32(32768)
    a = native(pcm)
    target, base = energy(a), energy(b)
    gain = np.sqrt(np.divide(target, base, out=np.zeros_like(target), where=base > 0))
    c = (b.reshape(-1, FRAME) * gain[:, None]).astype("<f4").reshape(-1)
    require(
        np.all(gain <= 1) and np.allclose(energy(c), target, rtol=2e-7, atol=0),
        "qd5_match",
    )
    for data in (pcm, a, b, c):
        data.setflags(write=False)
    return pcm, {"A": a, "B": b, "C": c}


class MelInput:
    """Intercept only the mel feed. Audit even signed zero and previous overlap."""

    def __init__(self, model, baseline, arm):
        self.model = model
        self.original = np.pad(baseline, (OVERLAP, 0))
        self.arm = None if arm is baseline else np.pad(arm, (OVERLAP, 0))
        self.start = 0

    def run(self, outputs, feed):
        require(feed.keys() == {"input"}, "qd5_mel_key")
        tensor = feed["input"]
        end = self.start + OVERLAP + FRAME
        require(
            tensor.dtype == np.dtype("<f4")
            and tensor.shape == (1, OVERLAP + FRAME)
            and tensor.tobytes() == self.original[self.start : end].tobytes(),
            "qd5_mel_alignment",
        )
        if self.arm is not None:
            feed = {"input": self.arm[None, self.start : end]}
        self.start += FRAME
        return self.model.run(outputs, feed)


def observe(pcm, arms, number, model):
    silero, stream, heads = model
    before = q.qf._sha(pcm)
    bits = vad.silero(silero, pcm)
    traces = {"vad": np.asarray(bits, dtype="<u4").tobytes().hex()}
    offset = number % len(ARMS)
    for arm in ARMS[offset:] + ARMS[:offset]:
        lane = copy.copy(stream)
        lane.mel = MelInput(stream.mel, arms["A"], arms[arm])
        trial = q.scan(pcm, lane, heads)
        require(
            trial.pcm_sha256 == before and lane.mel.start == SAMPLES,
            "qd5_mel_steps",
        )
        scores = {}
        for head, window in q.WINDOWS.items():
            prefix = window - 1
            values = trial.scores[head]
            require(values[:prefix] == [None] * prefix, "qd5_warmup")
            scores[head] = np.asarray(values[prefix:], dtype="<f4").tobytes().hex()
        traces[arm] = scores
    return traces


def decode(text, pending=0):
    require(
        type(text) is str
        and len(text) == 8 * (FRAMES - pending)
        and re.fullmatch("[0-9a-f]+", text),
        "qd5_trace",
    )
    values = np.frombuffer(bytes.fromhex(text), dtype="<f4")
    require(np.all((0 <= values) & (values <= 1)), "qd5_score")
    return np.pad(values, (pending, 0))


def windows(rms, activity):
    valid = (rms <= np.float32(0.004)) & (activity < np.float32(0.20))
    frames = np.arange(1, FRAMES + 1)
    run = frames - np.maximum.accumulate(np.where(valid, 0, frames))
    return dict(
        all=frames > 0,
        low15=run >= 15,
        low26=run >= 26,
        warm_low15=(run >= 15) & (frames >= 32 + 15),
    )


def first(bits):
    rows = np.flatnonzero(bits)
    return int(rows[0]) + 1 if rows.size else None


def events(scores, head, masks):
    high = scores >= np.float32(GATES[head])
    rise = high & ~np.r_[False, high[:-1]]
    initial = first(high)
    result = {}
    for key, mask in masks.items():
        result[key] = dict(
            high=int((high & mask).sum()),
            rises=int((rise & mask).sum()),
            first=first(high & mask),
            first_qualified=initial is not None and bool(mask[initial - 1]),
        )
    return dict(peak=float(scores.max()), bands=result), high


def paired(left, right, mask):
    a, b = left & mask, right & mask
    i, j = first(a), first(b)
    both = i is not None and j is not None
    return dict(
        left_only_frames=int((a & ~b).sum()),
        right_only_frames=int((b & ~a).sum()),
        left_only=int(i is not None and j is None),
        right_only=int(j is not None and i is None),
        both=int(both),
        neither=int(i is None and j is None),
        earlier_left=int(both and i < j),
        earlier_right=int(both and j < i),
    )


def evaluate(traces, pcm):
    require(type(traces) is dict and traces.keys() == {"vad", *ARMS}, "qd5_arms")
    activity = decode(traces["vad"])
    rms = np.sqrt(energy(pcm) / FRAME).astype("<f4")
    masks = windows(rms, activity)
    result = dict(
        max_rms=float(rms.max()),
        max_vad=float(activity.max()),
        eligible={b: int(m.sum()) for b, m in masks.items()},
    )
    for head, window in q.WINDOWS.items():
        arms, highs = {}, {}
        for key in ARMS:
            require(
                type(traces[key]) is dict and traces[key].keys() == q.WINDOWS.keys(),
                "qd5_heads",
            )
            scores = decode(traces[key][head], window - 1)
            arms[key], highs[key] = events(scores, head, masks)
        pairs = {
            a + b: {k: paired(highs[a], highs[b], m) for k, m in masks.items()}
            for a, b in PAIRS
        }
        result[head] = dict(arms=arms, pairs=pairs)
    return result


def witness(row, band):
    measured = row["events"]
    primary = measured["primary"]["arms"]
    return (
        row["scene"]["hz"] != 0
        and primary["A"]["bands"][band]["first_qualified"]
        and not any(primary[k]["bands"]["all"]["high"] for k in "BC")
        and not measured["probe"]["arms"]["A"]["bands"]["all"]["high"]
    )


def decision(rows):
    strong = [r["scene"] for r in rows if witness(r, "warm_low15")]
    frequencies = sorted({s["hz"] for s in strong})
    profiles = sorted({s["profile"] for s in strong})
    added = {
        head: {
            k: sum(
                r["events"][head]["pairs"]["A" + k]["all"]["right_only"] for r in rows
            )
            for k in "BC"
        }
        for head in GATES
    }
    return dict(
        low15=sum(witness(r, "low15") for r in rows),
        warm_low15=len(strong),
        witnesses=strong,
        frequencies=frequencies,
        profiles=profiles,
        synthetic_pattern=len(frequencies) >= 2 and set(profiles) == set(PROFILES),
        new_waves=added,
        blocked_by_new_crossing=any(
            x for by_arm in added.values() for x in by_arm.values()
        ),
        independent_repeat_required=True,
        replacement_authorized=False,
    )


def totals(rows):
    measurements = [row["events"] for row in rows]
    out = dict(waves=len(rows), unique_s16=len({r["s16"] for r in rows}))
    for band in measurements[0]["eligible"]:
        band_result = {"eligible": sum(m["eligible"][band] for m in measurements)}
        for head in GATES:
            values = {}
            for arm in ARMS:
                agg = Counter()
                for m in measurements:
                    entry = m[head]["arms"][arm]["bands"][band]
                    agg.update(
                        high=entry["high"],
                        rises=entry["rises"],
                        any_high=int(entry["first"] is not None),
                        first_qualified=int(entry["first_qualified"]),
                    )
                values[arm] = dict(agg)
                if band == "all":
                    values[arm]["peak"] = max(
                        m[head]["arms"][arm]["peak"] for m in measurements
                    )
            for pair in PAIRS:
                agg = Counter()
                for m in measurements:
                    agg.update(m[head]["pairs"][pair][band])
                values[pair] = dict(agg)
            band_result[head] = values
        out[band] = band_result
    return out


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        scene = row["scene"]
        hz, level, profile = scene["hz"], scene["level"], scene["profile"]
        groups["tones" if hz else "controls"].append(row)
        groups["profile/" + profile].append(row)
        if hz:
            groups[f"hz/{hz}"].append(row)
            groups[f"level/{level}"].append(row)
            groups[f"tone/{hz}/{level}/{profile}"].append(row)
        else:
            groups[f"control/{profile}/{level}"].append(row)
    return dict(
        overall=totals(rows),
        groups={name: totals(subset) for name, subset in groups.items()},
        criterion=decision(rows),
    )


def harmonic(arms):
    # 7 kHz is the folded third harmonic of 3 kHz at 16 kHz.
    phase = 2 * np.pi * (7000 * np.arange(FRAME) % HZ) / HZ
    basis = np.exp(-1j * phase)
    return {
        k: float(2 * abs(np.sum(v[:FRAME] * basis)) / FRAME) for k, v in arms.items()
    }


def record(cache, pin, evidence):
    require(cache.setdefault(pin, evidence) == evidence, "qd5_inconsistent_repeat")


def measure(*, model=None, saved=None):
    domain_check()
    cases = grid()
    require(
        (model is not None and saved is None)
        or (model is None and type(saved) is list and len(saved) == len(cases)),
        "qd5_mode",
    )
    rows = []
    voice_cache, mel_cache = {}, {}
    folded = None
    for i, case in enumerate(cases):
        samples = waveform(case)
        pcm, arms = inputs(samples)
        pins = {k: q.qf._sha(data) for k, data in arms.items()}
        if saved is None:
            traces = observe(pcm, arms, i, model)
        else:
            traces = saved[i]["trace"]
        row = dict(
            scene=case._asdict(),
            s16=q.qf._sha(samples),
            pcm=q.qf._sha(pcm),
            mel_source=pins,
            trace=traces,
            events=evaluate(traces, pcm),
        )
        record(voice_cache, row["s16"], traces["vad"])
        for key in ARMS:
            record(mel_cache, pins[key], traces[key])
        if case == Scene(3000, 22, "steady", 0):
            folded = harmonic(arms)
        if saved is not None:
            require(sealed.encode(saved[i]) == sealed.encode(row), "qd5_row_mismatch")
        rows.append(row)
    require(folded is not None, "qd5_witness_missing")
    return dict(
        rows=rows,
        folded_7000_peak_s16=folded,
        **summarize(rows),
    )


def source():
    src = replay.source()
    for name in (
        "tests-v2/voice_lab/quiet_tones.py",
        "tests-v2/voice_lab/QUIET_TONES.md",
        "tests-v2/voice_lab/mic_masks_signal.py",
        "crates/nexa-audiod/src/hw/alsa.rs",
        "crates/nexa-audiod/src/paired/incomplete/coverage.rs",
    ):
        src["runners"][name] = exp.digest(exp.ROOT / name)
    return src


def models(assets):
    wake = assets / "models/wakeword"
    pins = {wake / k: v for k, v in q.qf.contrast.FRONT.items()}
    pins[wake / "nexa.onnx"] = PRIMARY
    pins[assets / "review-models/probe-12.onnx"] = q.qf.contrast.P12
    silero = assets / "models/vad/silero_vad.onnx"
    pins[silero] = vad.MODEL
    require(all(p.resolve() == p for p in pins), "qd5_paths")
    replay.proof.check_pins(pins)
    return pins, silero


def infer(assets, silero):
    import onnxruntime as ort
    from onnxruntime.capi import onnxruntime_pybind11_state

    require(ort.__version__ == ORT, "qd5_runtime")
    ort.disable_telemetry_events()
    binding = Path(onnxruntime_pybind11_state.__file__).resolve(strict=True)
    digest = exp.digest(binding)
    _, stream, heads, _, _, _ = q.qf.load_models(assets)
    session = q.qf.contrast.session(silero)
    result = measure(model=(session, stream, heads))
    require(digest == exp.digest(binding), "qd5_binding")
    return digest, result


def execute(args):
    assets = sealed.external(args.assets)
    target = sealed.external(args.report)
    require(
        assets.is_dir()
        and target.parent.is_dir()
        and not target.is_relative_to(assets)
        and (args.verify is not None or not target.exists()),
        "qd5_target",
    )
    src = source()
    pins, silero = models(assets)
    files = {p.name: p for p in pins}
    stamps = exp.stamps(files)
    if args.verify is None:
        binding, result = infer(assets, silero)
    else:
        original = sealed.pinned(target, args.verify)
        old = sealed.parse(original)
        binding = old["runtime"]["binding_sha256"]
        require(re.fullmatch("[0-9a-f]{64}", binding), "qd5_binding")
        result = measure(saved=old["rows"])
    report = dict(
        schema="nexa-quiet-tones-v1",
        state="complete",
        synthetic_only=True,
        openings_measured=False,
        actions_measured=False,
        production_authorized_by_report=False,
        preregistration=PROTOCOL,
        source=src,
        runtime=dict(
            machine=platform.machine(),
            python=platform.python_version(),
            numpy=np.__version__,
            onnxruntime=ORT,
            binding_sha256=binding,
            models={p.name: pin for p, pin in pins.items()},
        ),
        gates=GATES,
        frames=FRAMES,
        measurements_sha256=q.digest(result),
        **result,
    )
    require(
        source() == src and models(assets)[0] == pins and exp.stamps(files) == stamps,
        "qd5_inputs_changed",
    )
    if args.verify is None:
        digest = sealed.save(target, report)
    else:
        require(
            sealed.pinned(target, args.verify) == original == sealed.encode(report),
            "qd5_report_mismatch",
        )
        digest = args.verify
    return dict(
        sha256=digest,
        measurements_sha256=report["measurements_sha256"],
        signals=report["overall"]["waves"],
        witnesses=report["criterion"]["warm_low15"],
        synthetic_pattern=report["criterion"]["synthetic_pattern"],
        blocked_by_new_crossing=report["criterion"]["blocked_by_new_crossing"],
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--verify", metavar="REPORT_SHA256")
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        print(json.dumps(execute(args), sort_keys=True, allow_nan=False))
        return 0
    except exp.Invalid as error:
        print(str(error), file=sys.stderr)
    except Exception:
        print("qd5_invalid_input", file=sys.stderr)
    finally:
        os.umask(previous)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

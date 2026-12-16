"""RW2-ONNX. Compare a sealed EA3 subset with a native WakeBank report on stdin."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from struct import pack, unpack

import numpy as np

import endpoint_reads as ep
import experiment as exp
import measure
import wake_signal as ws
from boundary_audit import read
from experiment import require
from hybrid_run import encode, sha
from wake_tempo_reference import _pin, _unique

PROTOCOL = "a1bf4fab2971d89cfea6b72bb317dc956c9ef55764e7ec216c58b1b75d217f37"
DOC = Path(__file__).with_name("WAKE_TEMPO_ONNX.md")
ORT = {
    "1.24.3": ep.ORT,
    "1.32.0": "6c1585d1bbf45b0712ea4a21b705c5fcb4ba04ff2e30f1fbf81a49faf658638f",
}
PINS = dict(
    zip(
        ("nexa.onnx", "melspectrogram.onnx", "embedding_model.onnx", "probe-12.onnx"),
        [*ep.PRIMARY, ep.PROBE[0]],
        strict=True,
    )
)
SHAPES = (
    (None, 111360, 1),
    (-6400, 63999, 1),
    (4800, 48017, 1),
    (-2560, 63999, 4),
    (0, 1279, 1),
    (0, 1281, 1),
    (None, 192000, 1),
)
HEADS = ("primary", "probe", "rate_11", "rate_12")
RATES = (10, 10, 11, 12)
N = 64
BUDGET = 2_000_000_000
MARK = "RW2_ONNX="


def plan():
    raw = DOC.read_bytes()
    require(sha(raw) == PROTOCOL, "rw2_protocol")
    for line in raw.decode().splitlines():
        if line.startswith("RW2 "):
            k, v, p, w = map(int, line.split()[1:])
            for item in (k, k + 12):
                yield f"holdout-{80+v}-{item:03d}-{p}", w


def selection(root):
    require(root == exp.outside(root) and root.is_dir(), "rw2_root")
    bank = root / "ea3-bank-a"
    cases, manifest = ep.grid(bank, "ea3")
    seal = hashlib.sha256(f"{PROTOCOL}\n{manifest}\n".encode())
    clips = []
    for i, (key, shape) in enumerate(plan()):
        case = cases[key]
        data = ep.pcm(read(bank / (key + ".wav"), 2**20), case)
        offset, n, divisor = SHAPES[shape]
        start = 0 if offset is None else case["onset"] + offset
        require(0 <= start < len(data), "rw2_crop")
        clip = np.zeros(n, np.float32)
        part = data[start : start + n]
        np.divide(part, np.float32(divisor), out=clip[: len(part)])
        digest = _pin(clip)
        seal.update(
            f"{i} {key} {start} {n} {divisor} {case['sha256']} {digest}\n".encode()
        )
        clips.append((clip, digest))
    require(len(clips) == N, "rw2_size")
    return seal.hexdigest(), clips


def _checked(value, frame, n, rate):
    maximum = (40 + (n + 1279) // 1280) * rate // 10 - 3 * rate
    require(
        type(value) is float
        and 0 <= value <= 1
        and value == ws.f32(value)
        and type(frame) is int
        and 1 <= frame <= maximum,
        "rw2_peak",
    )
    return value, frame


def _decode(pair, n, rate):
    require(
        type(pair) is list
        and len(pair) == 2
        and type(pair[0]) is int
        and 0 <= pair[0] < 2**32,
        "rw2_bits",
    )
    return _checked(unpack("<f", pack("<I", pair[0]))[0], pair[1], n, rate)


def native(lines, seal, clips):
    records = [s.removeprefix(MARK) for s in lines if s.startswith(MARK)]
    require(len(records) == 1 and len(records[0]) < 2**20, "rw2_native")
    obj = json.loads(records[0], object_pairs_hook=_unique)
    raw = sha(encode(obj))
    rows = obj.pop("rows")
    require(
        obj
        == dict(
            schema="nexa-rw2-onnx-native-v1",
            protocol=PROTOCOL,
            manifest=ep.EA3,
            seal=seal,
            ort=ep.ORT,
            models=PINS,
        )
        and type(rows) is list
        and len(rows) == N,
        "rw2_identity",
    )
    results = []
    for i, (row, (x, pin)) in enumerate(zip(rows, clips, strict=True)):
        scores = row.pop("scores")
        us = row.pop("us")
        require(
            encode(row) == encode(dict(slot=i, n=len(x), pcm=pin))
            and type(us) is int
            and 0 <= us < 2**63
            and type(scores) is list
            and len(scores) == 4,
            "rw2_row",
        )
        values = {
            name: _decode(pair, len(x), rate)
            for name, rate, pair in zip(HEADS, RATES, scores, strict=True)
        }
        results.append((us, values))
    return raw, results


def _unpack(value, n, rates):
    base, extra = value if rates else (value, None)
    out = {}
    if base is not None:
        require(base.recipe == ws.RECIPE, "rw2_model")
        out["primary"] = _checked(base.primary_peak, base.primary_frame, n, 10)
        out["probe"] = _checked(base.probe_peak, base.probe_frame, n, 10)
    if extra is not None:
        require(base is not None, "rw2_base")
        out["rate_11"] = _checked(extra.peak_11, extra.frame_11, n, 11)
        out["rate_12"] = _checked(extra.peak_12, extra.frame_12, n, 12)
    return out


@dataclass
class Observation:
    ns: int
    complete: bool
    base_done: bool
    scores: dict
    retry_drift: bool


def _call(engine, clip, rates):
    pcm, pin = clip
    method = engine.evaluate_with_rates if rates else engine.evaluate
    start = time.perf_counter_ns()
    result = method(pcm, stop=lambda: time.perf_counter_ns() - start >= BUDGET)
    elapsed = time.perf_counter_ns() - start
    require(_pin(pcm) == pin, "rw2_mutation")
    timed = _unpack(result, len(pcm), rates)
    complete = len(timed) == (4 if rates else 2)
    # A diagnostic repeat never replaces the elapsed time or a completed head.
    extra = {} if complete else _unpack(method(pcm), len(pcm), rates)
    require(_pin(pcm) == pin, "rw2_mutation")
    return Observation(
        elapsed,
        complete,
        bool(timed),
        extra | timed,
        any(timed[k] != extra[k] for k in timed.keys() & extra.keys()),
    )


def _cost(rows, heads=2):
    ns = [r.ns for r in rows]
    return dict(
        ms=measure.percentiles([v / 1e6 for v in ns]),
        max_ms=max(ns) / 1e6,
        deadline_reached=sum(v >= BUDGET for v in ns),
        completed=sum(r.complete for r in rows),
        in_budget=sum(r.complete and r.ns < BUDGET for r in rows),
        timed_base=sum(r.base_done for r in rows),
        retries=sum(not r.complete for r in rows),
        recovered=sum(not r.complete and len(r.scores) == heads for r in rows),
        still_incomplete=sum(len(r.scores) < heads for r in rows),
        retry_drift=sum(r.retry_drift for r in rows),
    )


def _parity(before, after, name):
    paired = [
        (a[name], b[name])
        for a, b in zip(before, after, strict=True)
        if name in a and name in b
    ]
    frame = [j - i for (_, i), (_, j) in paired]
    errors = [abs(x - y) for (x, _), (y, _) in paired]
    out = dict(
        n=len(before),
        paired=len(paired),
        missing=len(before) - len(paired),
        bit_differences=sum(
            pack("<f", x) != pack("<f", y) for (x, _), (y, _) in paired
        ),
        max_abs_error=max(errors, default=None),
        above_1e_minus_6=sum(x > 1e-6 for x in errors),
        frame_differences=sum(delta != 0 for delta in frame),
        one_early=frame.count(-1),
        one_late=frame.count(1),
        max_abs_frames=max(map(abs, frame), default=None),
    )
    for percent in (40, 55, 90) if name == "probe" else (40, 55):
        gate = ws.f32(percent / 100)
        pairs = [(x >= gate, y >= gate) for (x, _), (y, _) in paired]
        out[f"at_{percent}"] = dict(
            both=sum(a and b for a, b in pairs),
            neither=sum(not a and not b for a, b in pairs),
            gained=sum(not a and b for a, b in pairs),
            lost=sum(a and not b for a, b in pairs),
        )
    return out


def compare(engine, clips, rust):
    cold = _call(engine, clips[0], False)
    require(engine.warm, "rw2_cold")
    base, three = [], []
    for i, clip in enumerate(clips):
        for rates in (True, False) if (i // 2) % 2 else (False, True):
            (three if rates else base).append(_call(engine, clip, rates))
    native_scores = [v for _, v in rust]
    a, b = ([r.scores for r in rows] for rows in (base, three))
    long = [i for i, (pcm, _) in enumerate(clips) if len(pcm) == 192000]
    require(len(long) == 8 and len(clips) == len(rust) == N, "rw2_grid")
    return dict(
        base_vs_native={k: _parity(native_scores, a, k) for k in HEADS[:2]},
        three_vs_native={k: _parity(native_scores, b, k) for k in HEADS},
        three_vs_base={k: _parity(a, b, k) for k in HEADS[:2]},
        native_ms=measure.percentiles([us / 1000 for us, _ in rust]),
        cold=_cost([cold]),
        base=_cost(base),
        three=_cost(three, 4),
        base_12s=_cost([base[i] for i in long]),
        three_12s=_cost([three[i] for i in long], 4),
    )


def _source():
    git = exp.source()
    paths = (
        "crates/nexa-audiod/tests/wake_tempo_onnx.rs",
        "crates/nexa-audiod/src/wake_bank.rs",
        "crates/nexa-audiod/src/hw/onnx/wake.rs",
        "crates/nexa-audiod/src/hw/onnx/mod.rs",
        "workers/nexa-ml/src/nexa_ml/wake_replay.py",
        "workers/nexa-ml/src/nexa_ml/offline.py",
        "tests-v2/voice_lab/wake_tempo_onnx.py",
        "tests-v2/voice_lab/wake_tempo_reference.py",
        "tests-v2/voice_lab/wake_signal.py",
        "tests-v2/voice_lab/endpoint_reads.py",
        "tests-v2/voice_lab/boundary_audit.py",
    )
    git["runners"].update({p: exp.digest(exp.ROOT / p) for p in paths})
    return git


def run(root, seal, lines):
    source = _source()
    pin, clips = selection(root)
    require(seal == pin, "rw2_seal")
    raw, rows = native(lines, pin, clips)
    engine, files, meta = ws.runtime(root / "assets")
    import onnxruntime as ort

    version = ort.__version__
    require(
        version in ORT and meta["onnxruntime"] == version and meta["sha256"] == PINS,
        "rw2_models",
    )
    lib = Path(ort.__file__).resolve().parent / "capi" / f"libonnxruntime.so.{version}"
    paths = files | dict(ort=lib)
    expected = PINS | dict(ort=ORT[version])
    before = exp.stamps(paths)

    def check_models():
        require(
            before == exp.stamps(paths)
            and {k: exp.digest(p) for k, p in paths.items()} == expected,
            "rw2_pins",
        )

    check_models()
    result = compare(engine, clips, rows)
    check_models()
    require(source == _source() and selection(root)[0] == pin, "rw2_drift")
    return dict(
        schema="nexa-rw2-onnx-v1",
        protocol=PROTOCOL,
        seal=pin,
        manifest=ep.EA3,
        native_sha256=raw,
        source=source,
        native_ort_sha256=ep.ORT,
        python_ort_sha256=ORT[version],
        runtime=meta,
        cases=N,
        unique_pcm=len({p for _, p in clips}),
        budget_ms=BUDGET // 1_000_000,
        production_authorized_by_report=False,
        **result,
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seal", action="store_true")
    mode.add_argument("--pin")
    args = parser.parse_args(argv)
    try:
        if args.seal:
            print(selection(args.root)[0])
        else:
            print(encode(run(args.root, args.pin, sys.stdin)).decode(), end="")
    except exp.Invalid as err:
        print(str(err), file=sys.stderr)
        return 1
    except Exception:
        print("rw2_measurement_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

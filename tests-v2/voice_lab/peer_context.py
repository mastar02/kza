"""HF19. Measure the live/peer VAD null on pinned synthetic PCM only."""

from __future__ import annotations

import os
from pathlib import Path
import platform
import re
import sys

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import peer_context_ledger as ledger
import peer_context_vad as observer
import peer_phase as phase
import peer_voice as hf
from profile_stage import private

PROTOCOL = "bdb638483c6d4cc4410c7a78fd35f05bf109836f6f6fba349f95f4d670f4cf14"
GROUPS = ("main", "first_160", "last_160", "control")
ARMS = (
    "cold",
    "phase",
    "zero24",
    "zero25",
    "white24",
    "white25",
    "main24",
    "main25",
    "edge24",
    "edge25",
)


def _inputs(root, path, pin):
    require(
        re.fullmatch(r"hf19-[a-z0-9-]{1,48}\.jsonl", path.name)
        and path.parent == root
        and re.fullmatch("[0-9a-f]{64}", pin),
        "hf19_input",
    )
    private(root, folder=True)
    info = private(path)
    require(0 < info.st_size <= ledger.MAX_BYTES, "hf19_size")
    raw = phase.read(path, ledger.MAX_BYTES)
    require(sha(raw) == pin, "hf19_ledger")
    source, stamps, model = phase._inputs(root)
    source["hf19"] = {
        f: exp.digest(exp.ROOT / f)
        for f in (
            "tests-v2/voice_lab/PEER_CONTEXT.md",
            "tests-v2/voice_lab/peer_context.py",
            "tests-v2/voice_lab/peer_context_ledger.py",
            "tests-v2/voice_lab/peer_context_vad.py",
            "crates/nexa-audiod/src/hw/onnx/mod.rs",
            "crates/nexa-audiod/src/hw/onnx/peer.rs",
            "crates/nexa-audiod/src/hw/onnx/peer/tests.rs",
            "crates/nexa-audiod/src/hw/onnx/peer/tests/contrast.rs",
            "crates/nexa-audiod/src/hw/onnx/peer/tests/contrast/context.rs",
        )
    }
    require(
        source["hf19"]["tests-v2/voice_lab/PEER_CONTEXT.md"] == PROTOCOL,
        "hf19_protocol",
    )
    return source, stamps | exp.stamps({"ledger": path}), model, raw


def _signals(root):
    pins, windows, meta = zip(*hf.windows(root), strict=True)
    require(len(pins) == 184 and hf._seal(pins) == phase.SERIES, "hf19_order")
    require(
        tuple(m["group"] for m in meta) == GROUPS[:3] * 48 + ("control",) * 40
        and meta[144]["family"] == "white"
        and meta[180]["family"] == "silence"
        and not np.any(windows[180]),
        "hf19_groups",
    )
    return pins, windows, meta


def _positive(matrix):
    hits = matrix >= 0.5
    return (hits[:, 2:] & hits[:, 1:-1] & hits[:, :-2]).any(axis=1)


def _valid(peaks):
    # Include negative zero, reject even negative subnormals if the FPU flushes.
    bits = peaks.view("<u4")
    return np.all((bits <= 0x3F800000) | (bits == 0x80000000))


def _cell(cold, current):
    require(
        0 < len(cold)
        and current.shape == cold.shape == (len(cold), hf.FRAMES)
        and current.dtype == cold.dtype == "<f4"
        and _valid(cold)
        and _valid(current),
        "hf19_peaks",
    )
    a, b = _positive(cold), _positive(current)
    changed = current.view("<u4") != cold.view("<u4")
    quiet = ~(current >= 0.5).any(axis=1)
    return dict(
        n=len(current),
        cold=int(a.sum()),
        live=int(b.sum()),
        gained_live=int((~a & b).sum()),
        lost_live=int((a & ~b).sum()),
        quiet_live=int(quiet.sum()),
        peer_quiet=int((a & quiet).sum()),
        both=int((a & b).sum()),
        changed_bits=int(changed.sum()),
        changed_windows=int(changed.any(axis=1).sum()),
        changed_crossings=int(((cold >= 0.5) != (current >= 0.5)).sum()),
    )


def _score(meta, native, python):
    require(tuple(native) == tuple(python) == ARMS, "hf19_arms")
    groups = np.array([row["group"] for row in meta])
    require(tuple(groups) == GROUPS[:3] * 48 + ("control",) * 40, "hf19_groups")
    report = {}
    for arm in ARMS:
        active = python[arm]
        witness = native[arm]
        require(
            active.shape == witness.shape == (len(groups), hf.FRAMES)
            and active.dtype == witness.dtype == "<f4"
            and active.tobytes() == witness.tobytes(),
            "hf19_native",
        )
        report[arm] = dict(
            peaks_f32le_sha256=sha(active.tobytes()),
            groups={
                k: _cell(python["cold"][groups == k], active[groups == k])
                for k in GROUPS
            },
        )
    return report


def run(root, path, digest):
    require(tuple(observer.ARMS) == tuple(ledger.ARMS) == ARMS, "hf19_plan")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "hf19_device")
    initial = _inputs(root, path, digest)
    source, _, model, raw = initial
    pins, windows, meta = _signals(root)
    readings = ledger.load(raw, digest, pins)
    session, version = hf._engine(model)
    require(
        version == phase.ORT and session.get_providers() == ["CPUExecutionProvider"],
        "hf19_engine",
    )
    python = {}
    for arm in ARMS:
        vectors = [observer.peaks(session, windows, i, arm) for i in range(len(pins))]
        require(
            all(p.shape == (hf.FRAMES,) and p.dtype == "<f4" for p in vectors),
            "hf19_result",
        )
        python[arm] = np.stack(vectors)
    report = _score(meta, readings, python)
    require(
        tuple(sha(w.tobytes()) for w in windows) == pins
        and _signals(root)[0] == pins
        and _inputs(root, path, digest) == initial,
        "hf19_drift",
    )
    return dict(
        schema="nexa-hf19-v1",
        protocol=PROTOCOL,
        source=source,
        ledger=digest,
        order=phase.SERIES,
        model=hf.VAD,
        corpus=hf.TUNE,
        runtime=dict(
            onnxruntime=version,
            numpy=np.__version__,
            python=platform.python_version(),
            device="cpu",
        ),
        plan=dict(
            arms=ARMS,
            windows=len(pins),
            frames=hf.FRAMES,
            threshold=0.5,
            consecutive=3,
            frame_samples=hf.FRAME,
            chunk=hf.BLOCK,
            context=hf.CONTEXT,
            prefixes=dict(zero=180, white=144, main=0, edge=1),
        ),
        native_orders=2,
        peaks_per_order=len(pins) * len(ARMS) * hf.FRAMES,
        exact_bits=True,
        report=report,
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
    )


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    try:
        require(
            len(args) == 3
            or (
                len(args) == 5
                and args[3] == "--verify"
                and re.fullmatch("[0-9a-f]{64}", args[4])
            ),
            "hf19_args",
        )
        result = encode(run(Path(args[0]), Path(args[1]), args[2]))
        if len(args) == 5:
            require(sha(result) == args[4], "hf19_previous")
            print(args[4])
        else:
            print(result.decode("ascii"), end="")
    except Exception as error:
        reason = str(error) if isinstance(error, exp.Invalid) else ""
        if not re.fullmatch("hf19_[a-z0-9_]+", reason):
            reason = "invalid"
        print("HF19 rejected", reason, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

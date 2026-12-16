"""AC6. Independent CPU oracle for 80 ms endpoints on synthetic crops."""

from itertools import groupby
import math
from pathlib import Path
import sys
import time

import numpy as np

import activity_pcm as pcm
import activity_record as rec
from signal_views import pcm_units
import trial_voice_parity_inputs as vad
import trial_voice_parity_score as stats
from experiment import require
from hybrid_run import sha

FRAME = 1280
WINDOW = 512
CONTEXT = 64


def block(frame_units):
    """Threshold after rounding the RMS once to float32, as in the DSP."""
    energy = int(frame_units @ frame_units)
    rms = math.sqrt(energy / FRAME) / 32768
    return np.float32(rms) >= np.float32(0.006)


def summaries(classes):
    def endpoints(target):
        indices = [i for i, v in enumerate(classes, 1) if v >= target]
        return (len(indices), indices[0], indices[-1]) if indices else (0, 0, 0)

    voice, first, last = endpoints(1)
    strong, begin, end = endpoints(2)
    run = max((sum(1 for _ in g) for k, g in groupby(classes) if k == 2), default=0)
    return (len(classes), voice, strong, run, first, last, begin, end)


def reference(session, samples, scalar):
    """Assign each completed window to the block containing its final sample."""
    # Enforce the same PCM16/32768 domain before squaring signed units.
    signed = pcm_units(samples)
    frames = len(samples) // FRAME
    require(1 <= frames <= 87 and len(samples) <= 112000, "ac6_length")
    x = samples[: frames * FRAME]
    units = signed[: frames * FRAME].astype(np.int64).reshape(frames, FRAME)
    buffered = np.pad(x, (CONTEXT, 0))
    state = np.zeros((2, 1, 128), dtype=np.float32)
    sr = np.array(16000 if scalar else [16000], dtype=np.int64)
    classes = [0] * frames
    for end in range(WINDOW, len(x) + 1, WINDOW):
        # Slice the full prefix directly from x. No moving context buffer.
        window = buffered[end - WINDOW : end + CONTEXT].reshape(1, -1)
        score, state = session.run(
            ["output", "stateN"], {"input": window, "state": state, "sr": sr}
        )
        require(
            type(score) is np.ndarray
            and score.dtype == np.float32
            and score.size == 1
            and 0 <= score.item() <= 1
            and type(state) is np.ndarray
            and state.dtype == np.float32
            and state.shape == (2, 1, 128)
            and np.isfinite(state).all(),
            "ac6_model",
        )
        if score.item() >= 0.5:
            at = (end - 1) // FRAME
            classes[at] = 2 if block(units[at]) else 1
    return summaries(classes)


def oracle(model, ort):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_profiling = False
    opts.log_severity_level = 4
    session = ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])
    require(session.get_providers() == ["CPUExecutionProvider"], "ac6_provider")
    shapes = {i.name: i.shape for i in session.get_inputs()}
    require(shapes.keys() == {"input", "state", "sr"}, "ac6_model")
    shape = shapes["sr"]
    require(
        shape == []
        or (len(shape) == 1 and (shape[0] in (None, -1, 1) or type(shape[0]) is str)),
        "ac6_model",
    )
    return session, shape == []


def checked(engine, x):
    value = engine.evaluate(x, stop=lambda: False)
    counts = stats.counts(value)
    require(value.valid_bounds(), "ac6_extension")
    b = value.bounds
    result = (*counts, b.first, b.last, b.first_strong, b.last_strong)
    require(all(type(n) is int for n in result), "ac6_extension")
    return result


def acquire(root, data, indices, model):
    engine_cls, ort = vad.runtime()
    require(
        Path(sys.modules["nexa_ml.offline"].__file__).resolve()
        == vad.WORKER / "nexa_ml/offline.py",
        "ac6_worker",
    )
    engine = engine_cls(root / "assets" / "models")
    independent, scalar = oracle(model, ort)
    runs = {}
    for name in rec.PASSES:
        runs[name] = rows = []
        for i, level, profile in rec.schedule(indices, name):
            if len(rows) % 500 == 0:
                print(name, len(rows), file=sys.stderr, flush=True)
            x = pcm.variant(data.pcm[i], level, profile)
            digest = sha(x)
            start = time.perf_counter_ns()
            actual = checked(engine, x)
            split = time.perf_counter_ns()
            expected = reference(independent, x, scalar)
            end = time.perf_counter_ns()
            require(vad.session(engine, ort) is not independent, "ac6_session")
            require(sha(x) == digest, "ac6_mutation")
            require(actual == expected, "ac6_oracle")
            rows.append(
                [
                    i,
                    level,
                    profile,
                    digest,
                    list(actual),
                    list(expected),
                    split - start,
                    end - split,
                ]
            )
    return runs

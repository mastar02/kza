"""VP1. One fixed-size summary per unique, verified synthetic clip."""

import hashlib
import math
import time

from experiment import require

WIDTH = 1280
SIZE = WIDTH * 4
MELS = 128
MAX_FRAMES = 3000


def signal_digest(pcm):
    import numpy as np

    require(
        isinstance(pcm, np.ndarray)
        and pcm.ndim == 1
        and pcm.dtype == np.dtype("<f4")
        and 1600 <= pcm.size <= 16_000 * 29
        and np.isfinite(pcm).all()
        and np.max(np.abs(pcm)) <= 1.0,
        "vp_invalid_pcm",
    )
    return hashlib.sha256(pcm.tobytes()).hexdigest()


def prepare(features, sample_count):
    """Match the first window of WhisperModel.generate_segments, before padding."""
    import numpy as np

    frames = sample_count // 160
    require(
        6 <= frames < MAX_FRAMES
        and features.shape == (MELS, frames + 1)
        and features.dtype == np.float32
        and np.isfinite(features).all(),
        "vp_invalid_mels",
    )
    result = np.zeros((1, MELS, MAX_FRAMES), dtype=np.float32)
    result[0, :, :frames] = features[:, :frames]
    return result, (frames + 1) // 2


def summarize(encoded, usable):
    import numpy as np

    require(
        encoded.shape == (1, MAX_FRAMES // 2, WIDTH)
        and encoded.dtype in (np.float16, np.float32)
        and 3 <= usable <= MAX_FRAMES // 2
        and np.isfinite(encoded).all(),
        "vp_invalid_encoder",
    )
    active = encoded[0, :usable].astype(np.float64)
    pieces = [x.mean(axis=0) for x in np.array_split(active, 3, axis=0)]
    value = np.concatenate([*pieces, active.std(axis=0)]).astype("<f4")
    require(np.isfinite(value).all(), "vp_invalid_pool")
    return value


def load(assets):
    import ctranslate2
    import numpy as np
    from faster_whisper import WhisperModel

    from nbest import MODEL

    worker = WhisperModel(
        str(assets / "models" / MODEL),
        device="cuda",
        device_index=0,
        compute_type="float16",
        cpu_threads=2,
        num_workers=1,
        local_files_only=True,
    )
    model = worker.model
    require(
        model.device == "cuda"
        and model.device_index == [0]
        and model.compute_type == "float16"
        and model.n_mels == MELS
        and model.is_multilingual
        and worker.feature_extractor.hop_length == 160,
        "vp_model_geometry",
    )

    def encode(pcm):
        inputs, n = prepare(worker.feature_extractor(pcm), len(pcm))
        x = ctranslate2.StorageView.from_array(inputs)
        # Copy to host inside the timer. GPU work must have finished on return.
        return summarize(np.asarray(model.encode(x, to_cpu=True)), n)

    return encode


def measure(encode, pcm):
    start_cpu = time.process_time_ns()
    start = time.perf_counter_ns()
    vector = encode(pcm)
    elapsed = time.perf_counter_ns() - start
    cpu = time.process_time_ns() - start_cpu
    return vector, (elapsed, cpu)


def unique(items, encode, expected, gpu_mib):
    """Only the PCM is passed to encode. Identical samples share the same vector."""
    import numpy as np

    matrix = np.empty((expected, SIZE), dtype="<f4")
    seen = {}
    indices, times, gpu = [], [], []
    for i, (sha, pcm) in enumerate(items):
        require(i < expected and signal_digest(pcm) == sha, "vp_changed_samples")
        if sha not in seen:
            ix = len(seen)
            vector, timing = measure(encode, pcm)
            require(
                vector.shape == (SIZE,)
                and vector.dtype == matrix.dtype
                and np.isfinite(vector).all()
                and signal_digest(pcm) == sha,
                "vp_changed_inference",
            )
            matrix[ix] = vector
            seen[sha] = ix
            times.append(timing)
            if ix % 25 == 0:
                gpu.append(gpu_mib())
        indices.append(seen[sha])
    require(len(indices) == expected and times, "vp_missing_input")
    return matrix[: len(seen)], indices, times, gpu


def elapsed(values):
    require(values and all(type(x) is int and x >= 0 for x in values), "vp_bad_timer")
    data = sorted(values)
    return {
        f"p{p}": round(data[math.ceil(p * len(data) / 100) - 1] / 1e6, 4)
        for p in (50, 95, 99)
    }


def cost(timings, gpu, count):
    require(
        len(timings) == count
        and all(len(t) == 2 for t in timings)
        and len(gpu) == math.ceil(count / 25)
        and all(v is None or (type(v) is int and v > 0) for v in gpu),
        "vp_timing_count",
    )
    live = [v for v in gpu if v is not None]
    return dict(
        n=count,
        wall_ms=elapsed([x for x, _ in timings]),
        cpu_ms=elapsed([y for _, y in timings]),
        gpu_sampled_mib=max(live, default=None),
        gpu_samples=len(live),
        samples_requested=len(gpu),
    )

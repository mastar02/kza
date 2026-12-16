"""Capture-format mixtures, streaming Silero replica and original-trace audit."""

from __future__ import annotations

import hashlib
import sys
from typing import TYPE_CHECKING

import corpus
import mic_levels_signal as audio
import mic_masks_score as score
import wake_signal as wake
from experiment import require

if TYPE_CHECKING:
    import numpy as np

MODEL = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
ORT = "1.32.0"
TOLERANCE = 1e-5
CHUNK = 512
CONTEXT = 64
SUPPRESS = 2560
VIEWS = ("original", "A", "B", "C", "A160")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def runtime(data):
    import onnxruntime as ort

    require(
        sys.version_info[:2] == (3, 13)
        and ort.__version__ == ORT
        and sha(data) == MODEL,
        "wrong_runtime",
    )
    settings = ort.SessionOptions()
    settings.inter_op_num_threads = settings.intra_op_num_threads = 1
    session = ort.InferenceSession(
        data, sess_options=settings, providers=["CPUExecutionProvider"]
    )
    require(session.get_providers() == ["CPUExecutionProvider"], "expected_cpu")
    return session


def silero(session, pcm: np.ndarray) -> list[int]:
    """hw/onnx/mod.rs. One fresh stream, peak over complete chunks per frame."""
    import numpy as np

    require(
        pcm.ndim == 1
        and pcm.dtype == np.float32
        and len(pcm) > 0
        and len(pcm) % corpus.FRAME == 0
        and np.isfinite(pcm).all(),
        "invalid_pcm",
    )
    inputs = {x.name: x.shape for x in session.get_inputs()}
    require(inputs.keys() == {"sr", "state", "input"}, "wrong_inputs")
    shape = inputs["sr"]
    require(
        shape == []
        or len(shape) == 1
        and (shape[0] in (1, -1, None) or isinstance(shape[0], str)),
        "wrong_sr",
    )
    state = np.zeros((2, 1, 128), np.float32)
    rate = np.array(corpus.HZ if not shape else [corpus.HZ], dtype=np.int64)
    audio = np.zeros((1, CHUNK + CONTEXT), np.float32)
    peaks = np.zeros(len(pcm) // corpus.FRAME, np.float32)
    start = 0
    for i in range(len(peaks)):
        stop = (i + 1) * corpus.FRAME
        while start + CHUNK <= stop:
            audio[0, CONTEXT:] = pcm[start : start + CHUNK]
            value, after = session.run(
                ["output", "stateN"], dict(input=audio, state=state, sr=rate)
            )
            require(
                value.dtype == np.float32
                and value.size == 1
                and 0 <= value.item() <= 1
                and after.dtype == np.float32
                and after.size == state.size
                and np.isfinite(after).all(),
                "bad_silero_output",
            )
            peaks[i] = max(peaks[i], value.item())
            state = after.reshape(state.shape)
            audio[0, :CONTEXT] = audio[0, -CONTEXT:]
            start += CHUNK
    require(start == len(pcm) // CHUNK * CHUNK, "wrong_chunk_count")
    return peaks.view(np.uint32).tolist()


def unpack(bits) -> list[float]:
    import numpy as np

    require(
        type(bits) is list
        and len(bits) == wake.FRAMES
        and all(type(v) is int and 0 <= v < 2**32 for v in bits),
        "invalid_bits",
    )
    return np.array(bits, dtype=np.uint32).view(np.float32).tolist()


def capture(signal: np.ndarray):
    """Emulate signed capture once. The wake detector's diagnostic copy is unused."""
    import numpy as np

    require(signal.dtype == np.float32 and np.isfinite(signal).all(), "bad_signal")
    rounded = np.rint(signal * np.float32(32768))
    s16 = np.clip(rounded, -32768, 32767).astype("<i2")
    samples = s16.astype(np.float32) / np.float32(32768)
    energy = (
        np.square(s16.reshape(-1, corpus.FRAME), dtype=np.int64).sum(axis=1).tolist()
    )
    return (
        samples,
        energy,
        dict(
            s16le_sha256=sha(s16.tobytes()),
            clipped=int(np.count_nonzero((rounded < -32768) | (rounded > 32767))),
        ),
    )


def signals(case, pcm):
    """Remove the source component only. Keep the additive noise in the same place."""
    import numpy as np

    onset, end = case["onset"], case["end"]
    mixes, details = audio.mixtures(pcm, onset, end, case["sha256"])
    result = {k: v.astype(np.float32) for k, v in mixes.items()}
    region = slice(onset, min(end, onset + SUPPRESS, wake.SAMPLES))
    cut = mixes["A"].copy()
    cut[region] -= (
        pcm[region].astype(np.float64) * details["levels"]["A"]["source_gain"]
    )
    result["A160"] = cut.astype(np.float32)
    return {"original": pcm, **result}, details


def reference(case, pcm, item):
    """Rust's cache hashes the full WAV and every complete F32LE block."""
    frames = item["signal"]["frames"]
    require(
        item["signal"]["wav"] == case["sha256"]
        and item["signal"]["id"] == case["id"]
        and len(frames) == len(item["scores"]) == case["samples"] // corpus.FRAME
        and len(frames) >= wake.FRAMES,
        "wrong_reference",
    )
    for chunk, wanted in zip(
        pcm.reshape(-1, corpus.FRAME), frames[: wake.FRAMES], strict=True
    ):
        require(sha(chunk.astype("<f4", copy=False).tobytes()) == wanted, "changed_pcm")
    return [s["vad"] for s in item["scores"][: wake.FRAMES]]


def parity(bits, expected):
    a, b = unpack(bits), unpack(expected)
    changed = sum(x != y for x, y in zip(score.labels(a), score.labels(b), strict=True))
    maximum = max(abs(x - y) for x, y in zip(a, b, strict=True))
    require(not changed and maximum <= TOLERANCE, "silero_drift")
    return dict(
        frames=len(bits),
        classes_changed=changed,
        max_abs_error=maximum,
        bits_changed=sum(x != y for x, y in zip(bits, expected, strict=True)),
    )


def observe(case, pcm, item, *, session=None, saved=None):
    require(
        (session is None) != (saved is None) and case["profile"] == "near",
        "wrong_source",
    )
    expected = reference(case, pcm, item)
    waves, mixing = signals(case, pcm)
    masks = {"window": score.window(case["onset"], case["end"])}
    views, energy = {}, {}
    for name in VIEWS:
        signal, energy[name], meta = capture(waves[name])
        if name == "original":
            require(signal.tobytes() == pcm.tobytes(), "changed_reference_pcm")
        signal.flags.writeable = False
        bits = (
            silero(session, signal)
            if saved is None
            else saved["views"][name]["vad_bits"]
        )
        masks[name] = score.labels(unpack(bits))
        views[name] = dict(**meta, vad_bits=bits)
        if name == "original":
            check = parity(bits, expected)
    pairs = {}
    for pair in score.PAIRS:
        left, right = pair.split("/")
        pairs[pair] = {
            source: score.fixed_pair(energy[left], energy[right], masks[key])
            for source, key in (
                ("first", left),
                ("second", right),
                ("window", "window"),
            )
        }
    return dict(
        id=case["id"],
        voice_index=int(case["id"].split("-")[1]),
        sha256=case["sha256"],
        cache_check=check,
        mixing=mixing,
        views=views,
        masks=masks,
        pairs=pairs,
    )

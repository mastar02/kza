"""FT60-G. Paired primary wake probabilities on synthetic BA1 waves only.

Reader(root).read(pcm) resets both histories. Frame i consumes exactly the
i-th block of 1280 samples. Neither arm supplies VAD, a tempo bank or a gate.
load(root) requires bit parity with both sealed Rust traces and a fresh pass.
"""

import math
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

import causal_transfer as transfer
import causal_voice as voice
import experiment as exp
from experiment import Invalid, require
from hybrid_run import sha
import journey_inputs as journey
import quiet_tones as qd
from rebind_reads import PRIMARY
import transfer_acoustics as acoustic

FRAME = voice.FRAME
WINDOW = 16
OVERLAP = 480
ORT = "1.24.3"
_NAMES = ("nexa.onnx", "melspectrogram.onnx", "embedding_model.onnx")
PINS = dict(zip(_NAMES, PRIMARY, strict=True))


class Scores(NamedTuple):
    native: tuple[float, ...]
    exact: tuple[float, ...]


def _worker():
    # Only use the local verified-byte loader and the pinned head contract.
    # WakeReplay adds a lead and tail, which would change the frame clock.
    src = exp.ROOT / "workers/nexa-ml/src"
    sys.path.insert(0, str(src))
    try:
        from nexa_ml import wake_replay
    finally:
        del sys.path[0]
    for name in ("__init__", "offline", "wake_replay"):
        module = sys.modules["nexa_ml" if name == "__init__" else f"nexa_ml.{name}"]
        require(
            Path(module.__file__).resolve() == src / "nexa_ml" / f"{name}.py",
            "ft60g_worker",
        )
    return wake_replay


def _models(root):
    require(
        isinstance(root, Path) and root.is_absolute() and exp.outside(root) == root,
        "ft60g_root",
    )
    worker = _worker()
    require(
        worker._FRAME == FRAME == 1280
        and OVERLAP == qd.OVERLAP
        and tuple(PINS) == _NAMES
        and all(worker._PINS[k] == pin for k, pin in PINS.items()),
        "ft60g_contract",
    )
    base = root / "assets/models/wakeword"
    blobs = {k: worker._verified(base / k, pin) for k, pin in PINS.items()}

    import onnxruntime as ort

    require(ort.__version__ == ORT, "ft60g_runtime")
    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.enable_profiling = False
    opts.log_severity_level = 4

    def session(name, key, shape):
        obj = ort.InferenceSession(
            blobs.pop(name), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        require(obj.get_providers() == ["CPUExecutionProvider"], "ft60g_provider")
        (node,) = obj.get_inputs()
        (output,) = obj.get_outputs()
        require(
            node.type == output.type == "tensor(float)"
            and type(node.name) is str
            and node.name
            and (key is None or node.name == key)
            and len(node.shape) == len(shape)
            and all(
                dim is None
                or isinstance(dim, str)
                or type(dim) is int
                and dim in (-1, n)
                for dim, n in zip(node.shape, shape, strict=True)
            ),
            "ft60g_tensor",
        )
        return obj

    mel = session("melspectrogram.onnx", "input", (1, OVERLAP + FRAME))
    embed = session("embedding_model.onnx", "input_1", (1, 76, 32, 1))
    primary = worker._Head.open(session("nexa.onnx", None, (1, WINDOW, 96)))
    require(primary.window == WINDOW, "ft60g_window")
    return mel, embed, primary


def _output(model, feed, shape):
    (value,) = model.run(None, feed)
    require(
        type(value) is np.ndarray
        and value.dtype == np.float32
        and value.size == math.prod(shape)
        and (not shape or value.shape[-len(shape) :] == shape)
        and np.isfinite(value).all(),
        "ft60g_output",
    )
    return value.reshape(shape)


class Reader:
    """Use the same three CPU models for both unit scales. No history crosses calls."""

    def __init__(self, root: Path):
        try:
            self._mel, self._embed, self._head = _models(root)
        except Invalid:
            raise
        except Exception:
            # ORT exceptions may contain paths and model details.
            raise Invalid("ft60g_models") from None

    def _scan(self, units):
        # Same history as audiod's OpenWakeWord.reset and wake_contrast.Stream.
        # The latter binds the 32767 conversion and a minimum clip length.
        signal = np.pad(units, (OVERLAP, 0))
        history = np.ones((76, 32), np.float32)
        vectors = np.empty((units.size // FRAME, 96), np.float32)
        scores = []
        for i in range(len(vectors)):
            start = i * FRAME
            frame = signal[None, start : start + OVERLAP + FRAME]
            mel = _output(self._mel, {"input": frame}, (8, 32))
            history[:-8] = history[8:]
            history[-8:] = mel / np.float32(10) + np.float32(2)
            vectors[i] = _output(
                self._embed, {"input_1": history[None, ..., None]}, (96,)
            )
            end = i + 1
            if end < WINDOW:
                scores.append(0.0)
                continue
            x = vectors[None, end - WINDOW : end]
            score = _output(self._head.session, {self._head.name: x}, ()).item()
            require(0 <= score <= 1, "ft60g_probability")
            scores.append(score)
        return tuple(scores)

    def read(self, pcm: np.ndarray) -> Scores:
        try:
            require(
                type(pcm) is np.ndarray
                and 0 < pcm.size <= 400_000
                and pcm.size % FRAME == 0,
                "ft60g_pcm",
            )
            voice._validate(pcm)  # exact canonical S16, excluding negative zero
            before = sha(pcm)
            scores = Scores(
                self._scan(qd.native(pcm)), self._scan(pcm * np.float32(32768))
            )
            require(sha(pcm) == before, "ft60g_mutation")
            return scores
        except Invalid:
            raise
        except Exception:
            raise Invalid("ft60g_read") from None


def diagnose(scores: Scores, frames: tuple[acoustic.Frame, ...]) -> dict:
    """Compare one native arm to Rust, counting even signed-zero mismatches."""
    require(
        type(scores) is Scores
        and type(frames) is tuple
        and frames
        and all(type(f) is acoustic.Frame for f in frames),
        "ft60g_frames",
    )
    expected = tuple(f.primary for f in frames)
    for values in (*scores, expected):
        require(type(values) is tuple, "ft60g_lane")
        transfer._validate(list(values), len(frames) * FRAME)
    x, y = np.asarray((scores.native, expected), dtype="<f4")
    return dict(
        frames=len(frames),
        mismatches=int(np.count_nonzero(x.view("<u4") != y.view("<u4"))),
        max_abs=float(np.abs(x.astype(np.float64) - y).max()),
    )


def load(root: Path) -> dict[str, Scores]:
    """Return only a complete double read in FJ1 order, without writing a cache."""
    frames = acoustic.load(root)
    cases = journey.bank(root)
    ledger = transfer._ledger(cases)
    require(
        list(cases) == list(frames)
        and sum(map(len, frames.values())) == acoustic._FRAMES,
        "ft60g_grid",
    )
    result = {}
    for repeat in (False, True):
        reader = Reader(root)
        for key in reversed(cases) if repeat else cases:
            pcm = transfer._wave(root, cases[key])
            scores = reader.read(pcm)
            check = diagnose(scores, frames[key])
            require(
                check["frames"] * FRAME == pcm.size and not check["mismatches"],
                "ft60g_parity",
            )
            if repeat:
                require(
                    np.asarray(scores, dtype="<f4").tobytes()
                    == np.asarray(result[key], dtype="<f4").tobytes(),
                    "ft60g_repeat",
                )
            else:
                result[key] = scores
        del reader
    require(transfer._ledger(journey.bank(root)) == ledger, "ft60g_drift")
    return result

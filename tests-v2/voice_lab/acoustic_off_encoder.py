"""AP973. Frozen mHuBERT-147 over whole synthetic utterances, without labels."""

from dataclasses import dataclass
import time

import numpy as np

from experiment import require
from hybrid_run import sha
import ssl_encoder as prefix

WIDTHS = {"mean": 768, "thirds": 4608, "eighths": 6144}
_MAX = 20 * 16000


def steps(raw):
    require(
        type(raw) is bytes and 0 < len(raw) <= 2 * _MAX and not len(raw) % 2,
        "ap973_pcm",
    )
    # The frozen front end has a 400-sample receptive field and 320-sample stride.
    return max(0, 1 + (len(raw) // 2 - 400) // 320)


def _frozen(values, n):
    x = np.frombuffer(values.astype("<f4", copy=False).tobytes(), dtype="<f4")
    require(x.shape == (n,) and np.isfinite(x).all(), "ap973_pool")
    return x


def pool(seq):
    """Compute three representations in one pass with float64 reductions."""
    require(
        type(seq) is np.ndarray
        and seq.ndim == 2
        and 8 <= seq.shape[0] <= (_MAX - 400) // 320 + 1
        and seq.shape[1] == 768
        and seq.dtype == np.float32
        and seq.dtype.metadata is None
        and np.isfinite(seq).all(),
        "ap973_sequence",
    )
    x = seq.astype(np.float64, copy=True)
    third = [v for p in np.array_split(x, 3) for v in (p.mean(0), p.std(0))]
    return {
        "mean": _frozen(x.mean(0), WIDTHS["mean"]),
        "thirds": _frozen(np.concatenate(third), WIDTHS["thirds"]),
        "eighths": _frozen(
            np.concatenate([p.mean(0) for p in np.array_split(x, 8)]),
            WIDTHS["eighths"],
        ),
    }


@dataclass(frozen=True, slots=True, repr=False)
class Observation:
    states: str
    views: dict
    wall_ns: int
    cpu_ns: int

    def digests(self):
        return {k: sha(self.views[k].tobytes()) for k in WIDTHS}


class Extractor:
    """The original encoder verifies offline mode, asset pins, and layer parity."""

    def __init__(self, root):
        self._encoder = prefix.Encoder(root, "mh")
        self.check()

    def check(self):
        engine = self._encoder
        engine.check()
        config = engine._model.config
        require(
            engine.spec == prefix.MODELS["mh"]
            and engine.spec.depth == 9
            and engine.spec.width == 768
            and tuple(config.conv_kernel) == (10, 3, 3, 3, 3, 2, 2)
            and tuple(config.conv_stride) == (5, 2, 2, 2, 2, 2, 2),
            "ap973_encoder",
        )
        return dict(
            hub=engine.spec.hub,
            revision=engine.spec.revision,
            layer=engine.spec.depth,
            files=dict(zip(prefix.FILES, engine.spec.pins, strict=True)),
            tones=list(engine.tones),
            load_ns=engine.load_ns,
            prepare_ns=engine.prepare_ns,
        )

    def extract(self, raw):
        count = steps(raw)
        require(count >= 8, "ap973_short")
        start, cpu = time.perf_counter_ns(), time.process_time_ns()
        engine = self._encoder
        with engine._torch.inference_mode():
            x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768)
            batch = engine._front(x, sampling_rate=16000, return_tensors="pt")
            out = engine._model(**batch, output_hidden_states=False)
            seq = out.last_hidden_state.detach().numpy()
            require(seq.shape == (1, count, 768), "ap973_frames")
            views = pool(seq[0])
        wall_ns = time.perf_counter_ns() - start
        cpu_ns = time.process_time_ns() - cpu
        require(wall_ns > 0 and cpu_ns >= 0, "ap973_time")
        return Observation(
            sha(seq.astype("<f4", copy=False).tobytes()), views, wall_ns, cpu_ns
        )

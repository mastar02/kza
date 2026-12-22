"""Optional offline review reader. Independent of live ASR, wake and action admission."""

from __future__ import annotations

import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nexa_ml._spanish_marks import Marks, marks
from nexa_ml._spanish_net import Network
from nexa_ml.literal_probe import _verified
from nexa_ml.offline import reject_remote_source
from nexa_ml.trial_voice import _canonical, _check, _Stop

MIN_SAMPLES = 5120
_LEAD = 2560  # 160 ms of digital silence. Never borrow neighbouring room PCM.
MAX_SAMPLES = 112000 - _LEAD  # The longer view also fits in seven seconds.
RECIPE = "es-rnnt-160-v1"
_TOKENS = (10871, "6191b4853e3654f053c42f6fd184ca53b402987aefdd6ff6baa68034d803ee85")
# RV360 median load over 10 Linux runs was 4.4 ms for decoder, 1.7 ms for joiner and 455.2 ms for encoder.
# With the encoder last, a late native return can leave a complete validated
# network for a future grant without retaining partial sessions.
_MODELS = {
    "decoder": (3955863, "e759e0c04faa31526c34a96927bd8c69574e9b5e83360559b4f924be98f89f0e"),
    "joiner": (1408182, "78f941bcda8d7e3d43b89a8fd805a8e77e99d06bde4c6ceedc9ec423ee4d04bd"),
    "encoder": (131113475, "17bde3c5005f7a9d0614336ea13db7d2c3c1c4efcacfa380e962b36d768b907e"),
}
# Names include the two original export-specific output and state identifiers.
_PORTS = {
    "encoder": (
        (("audio_signal", "float", 3), ("length", "int64", 1)),
        (("outputs", "float", 3), ("encoded_lengths", "int64", 1)),
    ),
    "decoder": (
        (
            ("targets", "int32", 2),
            ("target_length", "int32", 1),
            ("states.1", "float", 3),
            ("onnx::LSTM_3", "float", 3),
        ),
        (
            ("outputs", "float", 3),
            ("prednet_lengths", "int32", 1),
            ("states", "float", 3),
            ("74", "float", 3),
        ),
    ),
    "joiner": (
        (("encoder_outputs", "float", 3), ("decoder_outputs", "float", 3)),
        (("outputs", "float", 4),),
    ),
}


def _vocabulary(data: bytes) -> tuple[str, ...]:
    rows = [row.split(" ") for row in data.decode("utf-8").splitlines()]
    if (
        len(rows) != 1025
        or any(len(row) != 2 or not row[0] or row[1] != str(i) for i, row in enumerate(rows))
        or rows[0][0] != "<unk>"
        or rows[-1][0] != "<blk>"
    ):
        raise ValueError
    return tuple(row[0] for row in rows[:-1])


def _session(ort, name: str, data: bytes, stop: _Stop) -> Any:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2 if name == "encoder" else 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_profiling = opts.enable_cpu_mem_arena = opts.enable_mem_pattern = False
    opts.log_severity_level = 4
    for pool in ("intra", "inter"):
        opts.add_session_config_entry(f"session.{pool}_op.allow_spinning", "0")
    _check(stop)
    session = ort.InferenceSession(data, sess_options=opts, providers=["CPUExecutionProvider"])
    session.disable_fallback()
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError
    for ports, spec in zip((session.get_inputs(), session.get_outputs()), _PORTS[name], strict=True):
        for node, (key, kind, rank) in zip(ports, spec, strict=True):
            if node.name != key or node.type != f"tensor({kind})" or len(node.shape) != rank:
                raise ValueError
    return session


def _open(root: Path, stop: _Stop) -> Network:
    reject_remote_source(str(root))
    if root.anchor != "/" or ".." in root.parts or len(root.parts) < 2:
        raise ValueError
    directory = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW
    _check(stop)
    with ExitStack() as files:
        parent = os.open("/", directory)
        files.callback(os.close, parent)
        for part in root.parts[1:]:
            _check(stop)
            parent = os.open(part, directory, dir_fd=parent)
            files.callback(os.close, parent)
        words = _vocabulary(_verified(parent, "tokens.txt", _TOKENS, stop))
        _check(stop)
        import onnxruntime as ort

        if ort.__version__ != "1.32.0":
            raise ValueError
        ort.disable_telemetry_events()
        sessions = {
            name: _session(ort, name, _verified(parent, f"{name}.int8.onnx", pin, stop), stop)
            for name, pin in _MODELS.items()
        }
    return Network(words=words, **sessions)


@dataclass(frozen=True, slots=True, repr=False)
class Pair:
    """Only these closed codes and the original count can leave the CPU thread."""

    samples: int
    plain: Marks
    lead160: Marks

    def valid(self) -> bool:
        def checked(m: Marks) -> bool:
            return (
                type(m) is Marks
                and all(type(k) is int for k in m)
                and 0 <= m.address <= 2
                and 0 <= m.caution <= 4
                and 0 <= m.target <= 3
                and 0 <= m.action <= 4
                and (m.address != 0 or m == (0, 0, 0, 0))
                and (m.action == 0 or (m.address == 2 and m.caution == 0 and m.target != 0))
            )

        return (
            type(self.samples) is int
            and MIN_SAMPLES <= self.samples <= MAX_SAMPLES
            and checked(self.plain)
            and checked(self.lead160)
        )


class SpanishReader:
    """Owned by one serial review thread. Keep only the verified immutable model."""

    __slots__ = ("_net", "_root")

    def __init__(self, directory: str | Path) -> None:
        self._root = directory if isinstance(directory, str | Path) else ""
        self._net: Network | None = None

    @property
    def ready(self) -> bool:
        return self._net is not None

    def prepare(self, *, stop: _Stop) -> bool:
        """No audio during model load. A late complete model can serve a future request."""
        try:
            _check(stop)
            if self._net is None:
                self._net = _open(Path(self._root), stop)
            _check(stop)
            return self.ready
        except Exception:
            return False

    def compare(self, pcm: np.ndarray, *, stop: _Stop) -> Pair | None:
        """All or nothing. Project each read immediately and discard partial pairs."""
        try:
            _check(stop)
            net = self._net
            if (
                net is None
                or type(pcm) is not np.ndarray
                or pcm.dtype != np.float32
                or pcm.ndim != 1
                or not MIN_SAMPLES <= pcm.size <= MAX_SAMPLES
            ):
                return None
            x = pcm.copy(order="C")
            try:
                if not _canonical(x):
                    return None
                _check(stop)
                # An effectively stuck ADC can produce an artificial edge only
                # because of the inserted zeros. There is no read to compare.
                if x.max() - x.min() <= np.float32(1 / 32768):
                    return None
                x.flags.writeable = False
                plain = marks(net.decode(x, 0, stop))
                _check(stop)
                lead = marks(net.decode(x, _LEAD, stop))
                pair = Pair(x.size, plain, lead)
            finally:
                x.flags.writeable = True
                x.fill(0)
            _check(stop)
            return pair if pair.valid() else None
        except Exception:
            # No native diagnostics, text or partial result on the wire or in logs.
            return None

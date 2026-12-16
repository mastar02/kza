"""TD1. Single-threaded ONNX verifier over the sealed synthetic intervals."""

from __future__ import annotations

import hashlib
import os
import time

import numpy as np

import experiment as exp
import tdt_search
from experiment import require
from hybrid_run import encode, sha

FILES = {
    "config.json": "666903c76b9798caf2c210afd4f6cd60b08a8dbf9800ec8d7a3bc0d2148ac466",
    "decoder_joint-model.onnx": "e978ddf6688527182c10fde2eb4b83068421648985ef23f7a86be732be8706c1",
    "encoder-model.onnx": "98a74b21b4cc0017c1e7030319a4a96f4a9506e50f0708f3a516d02a77c96bb1",
    "encoder-model.onnx.data": "9a22d372c51455c34f13405da2520baefb7125bd16981397561423ed32d24f36",
    "nemo128.onnx": "95afc3b529db4f84e038461d7d02e090c5aa2d28c68bc6c83f4255a9b3562f60",
    "vocab.txt": "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
}
PAD = 5120
VOCAB = 8193
BLANK = 8192
STATE = (2, 1, 640)
META = "26844022db221b6117a5e90b1dbc753da833e05d145ea57bedceee799d05628f"
SIZES = {"ks2": (25, 87, 110), "lq1": (37, 110, 137), "ma1": (129, 302, 390)}


def inventory(data):
    require(
        sha(encode(data.meta)) == META
        and len(data.rows) == 1144
        and len(data.pcm) == len(data.keys) == 2119,
        "td1_inventory",
    )
    selected = {}
    for suite, (cur, h90, count) in SIZES.items():
        seen = set()
        for arm, n in (("cur", cur), ("h90", h90)):
            observed = 0
            for row in data.rows:
                if row["suite"] != suite:
                    continue
                for clip in row[arm]:
                    if clip["kind"] != 5:
                        continue
                    i = clip["index"]
                    require(
                        type(i) is int
                        and 0 <= i < len(data.keys)
                        and type(clip["shadow"]) is str,
                        "td1_row",
                    )
                    require(
                        selected.setdefault(i, clip["shadow"]) == clip["shadow"],
                        "td1_reuse",
                    )
                    observed += 1
                    seen.add(i)
            require(observed == n, "td1_population")
        require(len(seen) == count, "td1_population")
    require(len(selected) == sum(s[2] for s in SIZES.values()), "td1_population")
    for i in selected:
        validate(data.pcm[i], data.keys[i])
    return dict(sorted(selected.items()))


def validate(pcm, pin):
    require(
        type(pcm) is np.ndarray
        and pcm.dtype == np.dtype("<f4")
        and pcm.ndim == 1
        and 48640 <= pcm.size <= 94720
        and pcm.size % 1280 == 0
        and pcm.flags.c_contiguous
        and not pcm.flags.writeable
        and np.isfinite(pcm).all()
        and np.abs(pcm).max() <= 1
        and sha(pcm) == pin,
        "td1_pcm",
    )


def padded(pcm, pin):
    validate(pcm, pin)
    x = np.zeros((1, pcm.size + 2 * PAD), np.float32)
    x[0, PAD:-PAD] = pcm
    return x


def directory(root):
    return root / "assets" / "models" / "stt" / "nemo-parakeet-tdt-0.6b-v3"


def identity(root):
    import onnxruntime as ort

    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and ort.__version__ == "1.32.0"
        and np.__version__ == "2.5.5",
        "td1_runtime",
    )
    folder = directory(root)
    require(
        exp.outside(root) == root and folder == exp.outside(folder) and folder.is_dir(),
        "td1_dir",
    )
    for key, pin in FILES.items():
        file = folder / key
        require(file.is_file() and not file.is_symlink(), "td1_file")
        with file.open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest() == pin, "td1_file"
            )
    return dict(
        ort=ort.__version__,
        numpy=np.__version__,
        provider="CPUExecutionProvider",
        threads=1,
        files=dict(FILES),
    )


def vocabulary(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        text, tag = line.rsplit(" ", 1)
        require(
            tag.isascii() and tag.isdecimal() and int(tag) not in rows, "td1_vocabulary"
        )
        rows[int(tag)] = text.replace("▁", " ")
    require(
        len(rows) == VOCAB
        and set(rows) == set(range(VOCAB))
        and rows[BLANK] == "<blk>",
        "td1_vocabulary",
    )
    return tuple(rows[i] for i in range(VOCAB))


def _session(ort, path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    obj = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    require(obj.get_providers() == ["CPUExecutionProvider"], "td1_provider")
    return obj


def _outputs(data, width, length):
    require(
        type(data) is np.ndarray
        and data.dtype == np.float32
        and data.ndim == 3
        and data.shape[:2] == (1, width)
        and type(length) is np.ndarray
        and length.dtype == np.int64
        and length.shape == (1,)
        and 0 < int(length[0]) <= data.shape[2]
        and np.isfinite(data).all(),
        "td1_encoder",
    )
    return int(length[0])


def _joint(out, s1, s2):
    require(
        type(out) is np.ndarray
        and out.shape == (1, 1, 1, VOCAB + 5)
        and out.dtype == np.float32
        and all(
            type(s) is np.ndarray
            and s.dtype == np.float32
            and s.shape == STATE
            and np.isfinite(s).all()
            for s in (s1, s2)
        ),
        "td1_state",
    )
    row = out[0, 0, 0]
    return row[:VOCAB], row[VOCAB:], (s1, s2)


class Network:
    def __init__(self, root):
        import onnxruntime as ort

        self.origin = identity(root)
        folder = directory(root)
        self.vocab = vocabulary(folder / "vocab.txt")
        self.front = _session(ort, folder / "nemo128.onnx")
        self.encoder = _session(ort, folder / "encoder-model.onnx")
        self.decoder = _session(ort, folder / "decoder_joint-model.onnx")
        require(identity(root) == self.origin, "td1_drift")

    def features(self, pcm, pin):
        wave = padded(pcm, pin)
        t = time.perf_counter_ns()
        x, xlen = self.front.run(
            ["features", "features_lens"],
            {"waveforms": wave, "waveforms_lens": np.array([wave.shape[-1]], np.int64)},
        )
        _outputs(x, 128, xlen)
        h, n = self.encoder.run(
            ["outputs", "encoded_lengths"], {"audio_signal": x, "length": xlen}
        )
        length = _outputs(h, 1024, n)
        matrix = h[0, :, :length].T.copy(order="C")
        return matrix, time.perf_counter_ns() - t

    def recognize(self, matrix, wide):
        start = time.perf_counter_ns()
        require(
            matrix.dtype == np.float32
            and matrix.shape == (len(matrix), 1024)
            and np.isfinite(matrix).all(),
            "td1_encoder",
        )
        length = np.array([1], dtype=np.int32)

        def step(at, last, pair):
            result = self.decoder.run(
                ["outputs", "output_states_1", "output_states_2"],
                {
                    "encoder_outputs": matrix[at].reshape((1, 1024, 1)),
                    "targets": np.array([[last]], np.int32),
                    "target_length": length,
                    "input_states_1": pair[0],
                    "input_states_2": pair[1],
                },
            )
            return _joint(*result)

        path, calls = tdt_search.decode(
            length=len(matrix),
            vocabulary=VOCAB,
            blank=BLANK,
            wide=wide,
            start=tuple(np.zeros(STATE, np.float32) for _ in range(2)),
            step=step,
        )
        text = "".join(self.vocab[i] for i in path.tokens).strip()
        elapsed = time.perf_counter_ns() - start
        return (
            text,
            dict(
                steps_sha256=sha(encode(path.steps)),
                tokens=len(path.tokens),
                calls=calls,
            ),
            elapsed,
        )

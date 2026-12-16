"""SC1: offline CPU reads over the same Spanish NeMo model and waveform."""

from __future__ import annotations

import os
import sys
from importlib import metadata
from pathlib import Path

import experiment as exp
import sherpa_build
import sherpa_models as models
from corpus import FRAME, HZ, digest
from experiment import require

NAME = "ctces"
SIZE = 1024
BANDS = 80
THREADS = 2
PACKAGES = {
    "kaldi-native-fbank": "1.23.3",
    "sherpa-onnx": models.VERSION,
    "onnxruntime": "1.32.0",
    "numpy": "2.5.5",
}


def identity():
    import sherpa_onnx

    binaries = {}
    for name, expected in PACKAGES.items():
        pkg = metadata.distribution(name)
        require(pkg.version == expected, "sc1_version")
        files = [
            f for f in pkg.files or () if f.name.endswith(".so") or ".so." in f.name
        ]
        require(files, "sc1_binaries")
        binaries[name] = {str(f): digest(Path(pkg.locate_file(f))) for f in files}
    return dict(
        versions=PACKAGES,
        binaries=binaries,
        threads=THREADS,
        provider="CPUExecutionProvider",
        sherpa=sherpa_build.identify(NAME, sherpa_onnx),
    )


def vocabulary(data):
    """The external tokens file includes a last blank, unlike the DP table."""
    rows = [s.split(" ") for s in data.splitlines()]
    require(
        len(rows) == SIZE + 1
        and all(len(r) == 2 and r[0] and r[1] == str(i) for i, r in enumerate(rows))
        and rows[0][0] == "<unk>"
        and rows[-1][0] == "<blk>",
        "sc1_tokens",
    )
    return tuple(r[0] for r in rows[:-1])


def decode(indices, tokens):
    pieces = []
    previous = SIZE
    for i in indices:
        require(0 <= i <= SIZE, "sc1_class")
        if i != previous and i != SIZE:
            pieces.append(tokens[i])
        previous = i
    return "".join(pieces).replace("▁", " ").strip()


def options(knf):
    opts = knf.FbankOptions()
    frame = opts.frame_opts
    frame.samp_freq = HZ
    frame.frame_length_ms = 25
    frame.frame_shift_ms = 10
    frame.dither = 0
    frame.preemph_coeff = 0.97
    frame.snip_edges = frame.remove_dc_offset = False
    frame.round_to_power_of_two = True
    frame.window_type = "hann"
    mel = opts.mel_opts
    mel.num_bins = BANDS
    mel.low_freq = mel.high_freq = 0
    mel.is_librosa = True
    opts.use_log_floor = False
    opts.eps = 2**-24
    return opts


def normalize(f):
    """Population variance per frequency, adding the guard after the square root."""
    import numpy as np

    require(
        f.ndim == 2
        and f.shape[1] == BANDS
        and f.shape[0]
        and f.dtype == np.float32
        and np.isfinite(f).all(),
        "sc1_features",
    )
    x = f - f.mean(axis=0)
    scale = np.reciprocal(np.sqrt(np.mean(x * x, axis=0)) + np.float32(1e-5))
    return np.ascontiguousarray((x * scale).T[None])


def features(knf, opts, pcm):
    import numpy as np

    f = knf.OnlineFbank(opts)
    f.accept_waveform(HZ, pcm)
    f.input_finished()
    n = f.num_frames_ready
    require(n * 160 == len(pcm), "sc1_length")
    return normalize(np.stack([f.get_frame(i) for i in range(n)]))


def samples(raw):
    import numpy as np

    require(
        type(raw) is bytes
        and 0 < len(raw) <= 87 * FRAME * 2
        and len(raw) % (2 * FRAME) == 0,
        "sc1_pcm",
    )
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768)
    pcm.flags.writeable = False
    return pcm


class Spanish:
    def __init__(self, root):
        import kaldi_native_fbank as knf
        import onnxruntime as ort
        import sherpa_onnx as so

        require(
            sys.platform == "linux"
            and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and root == exp.outside(root)
            and so.__version__ == models.VERSION
            and knf.__version__ == PACKAGES["kaldi-native-fbank"]
            and ort.__version__ == PACKAGES["onnxruntime"],
            "sc1_runtime",
        )
        self.location = root / "assets/asr37"
        self.record = models.verify(self.location, NAME)
        base = self.location / NAME
        self.knf, self.opts = knf, options(knf)
        self.tokens = vocabulary((base / "tokens.txt").read_text(encoding="utf-8"))
        cfg = ort.SessionOptions()
        cfg.intra_op_num_threads = THREADS
        cfg.inter_op_num_threads = 1
        self.direct = ort.InferenceSession(
            str(base / "model.int8.onnx"), cfg, providers=["CPUExecutionProvider"]
        )
        info = self.direct.get_modelmeta().custom_metadata_map
        require(
            self.direct.get_providers() == ["CPUExecutionProvider"]
            and info.get("normalize_type") == "per_feature"
            and info.get("subsampling_factor") == "8"
            and info.get("vocab_size") == "1024",
            "sc1_model",
        )
        self.sherpa = models.configure(NAME, self.location, so.OfflineRecognizer)
        self.verify()

    def verify(self):
        require(self.record == models.verify(self.location, NAME), "sc1_model_changed")
        return self.record[0]

    def logprobs(self, pcm):
        import numpy as np

        x = features(self.knf, self.opts, pcm)
        (pred,) = self.direct.run(
            None, {"audio_signal": x, "length": np.array([x.shape[-1]], dtype=np.int64)}
        )
        require(
            pred.shape == (1, len(pcm) // FRAME, SIZE + 1) and pred.dtype == np.float32,
            "sc1_shape",
        )
        return pred[0]

"""KS817. Frozen offline encoders for an isolated 1.28 s synthetic prefix."""

from dataclasses import dataclass
import os
from pathlib import Path
import stat
import time

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import sha
import ssl_window as window

PLAN = "7adb7cfeb3cabf61a7063f1c47816279f5dd4c36413d37b53756f9d83b3b03ab"
FILES = ("model.safetensors", "config.json", "preprocessor_config.json", "README.md")
STEPS, PARTS = 63, 6


@dataclass(frozen=True)
class Spec:
    hub: str
    revision: str
    layers: int
    depth: int
    width: int
    pins: tuple[str, ...]


MODELS = {
    "mh": Spec(
        "utter-project/mHuBERT-147",
        "7ad3fc0bc5106c58c9c13526abccad527150d135",
        12,
        9,
        768,
        (
            "2359b3e9dc6869cb0855119a2866f056aeb400e46252da9cbcc8e9b7aee50c8b",
            "9a67db4e9afb5f02772395bb442a0eb4b0275d5d19e074b98076f4ceada111da",
            "e850c9afcd068b4f7f226000ccee047349368a23e1dc5f5784838f822b2d185c",
            "1dd348533e83dab677082997594fee138fb95568ff97ae1c746c7b195d55ecac",
        ),
    ),
    "dh": Spec(
        "ntu-spml/distilhubert",
        "fa87d96265d6b7af66e112faff6ff44df419cec9",
        2,
        2,
        768,
        (
            "77ad8f985c97750d8d27d6950c917800d80732a141370bf316058bded71a6cbe",
            "0427043d1c4c8d58298d2050420a0c2ce85c8b92ec3865eaecc62c3fc5a97006",
            "7a8f0fc8ee1272ed28a8b468e183c56a19329a92babd3ca8d4d21ae02ba511cd",
            "66d58120d6c4456a3bc9aa82f96187174d5a49e9ad79b4702477059a44c94901",
        ),
    ),
    "wb": Spec(
        "facebook/w2v-bert-2.0",
        "da985ba0987f70aaeb84a80f2851cfac8c697a7b",
        24,
        12,
        1024,
        (
            "eb890c9660ed6e3414b6812e27257b8ce5454365d5490d3ad581ea60b93be043",
            "f5572bd5998b68182e9c328a43127ed21fed687f6910497136b91a4e3b0e3675",
            "8e6281aad64f97e40534135a59dcc5d33571efae376f2a25adf5551951897ab4",
            "478afeacb3b4ce0d86b361f099416d28a7e7673ade31775c0f85f396979b7fc2",
        ),
    ),
}


def _stamp(path):
    st = path.lstat()
    require(
        stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size > 0,
        "ks817_file",
    )
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def inventory(root: Path, arm: str):
    require(type(arm) is str and arm in MODELS, "ks817_arm")
    folder = root / "assets" / "ks817" / arm
    try:
        require(
            folder.is_absolute()
            and folder.resolve(strict=True) == folder
            and folder.is_dir()
            and {p.name for p in folder.iterdir()} == set(FILES)
            and exp.digest(exp.LAB / "SSL_PREFIX.md") == PLAN,
            "ks817_folder",
        )
        paths = [folder / name for name in FILES]
        before = tuple(map(_stamp, paths))
        require(
            tuple(map(exp.digest, paths)) == MODELS[arm].pins
            and tuple(map(_stamp, paths)) == before,
            "ks817_model",
        )
    except (OSError, RuntimeError):
        raise Invalid("ks817_inventory") from None
    return folder, before


def _pool(features, width):
    require(
        type(features) is np.ndarray
        and features.dtype == np.float32
        and features.shape == (1, STEPS, width)
        and np.isfinite(features).all(),
        "ks817_features",
    )
    pieces = np.array_split(features[0], PARTS)
    values = np.stack([part.mean(axis=0, dtype=np.float64) for part in pieces])
    return np.frombuffer(values.astype(np.float32).tobytes(), np.float32).reshape(
        PARTS, width
    )


def _audio(pcm):
    require(
        type(pcm) is np.ndarray
        and pcm.shape == (window.SAMPLES,)
        and pcm.dtype == np.float32
        and pcm.flags.c_contiguous
        and not pcm.flags.writeable,
        "ks817_pcm",
    )
    # No suffix or length information can be reached by the frontend.
    buf = pcm.copy()
    require(
        np.isfinite(buf).all()
        and buf.min() >= -1
        and buf.max() < 1
        and np.array_equal(
            buf, (buf * 32768).astype(np.int16).astype(np.float32) / np.float32(32768)
        ),
        "ks817_range",
    )
    return buf


def _tones():
    for freq in (193, 611):
        samples = np.arange(window.SAMPLES, dtype=np.float64)
        v = np.rint(2063 * np.sin(samples * (2 * np.pi * freq / 16000)))
        v[:2048] = 0
        yield np.frombuffer((v.astype(np.float32) / 32768).tobytes(), np.float32)


def _runtime():
    from nexa_ml import offline

    offline.enforce_offline_env()
    offline.assert_offline_effective()
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "ks817_cpu")
    import torch
    import transformers

    offline.assert_offline_effective()
    require(
        torch.__version__ == "2.15.0+cpu"
        and transformers.__version__ == "5.24.1"
        and np.__version__ == "2.5.5"
        and torch.version.cuda is None,
        "ks817_versions",
    )
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return torch, transformers


class Encoder:
    """One CPU instance. No access to labels, user audio, paths or IDs at scoring."""

    def __init__(self, root: Path, arm: str):
        start = time.perf_counter_ns()
        folder, self._files = inventory(root, arm)
        self.spec = MODELS[arm]
        self._root = root
        self._arm = arm
        torch, hf = _runtime()
        self._torch = torch
        model, frontend = (
            (hf.Wav2Vec2BertModel, hf.SeamlessM4TFeatureExtractor)
            if arm == "wb"
            else (hf.HubertModel, hf.Wav2Vec2FeatureExtractor)
        )
        self._front = frontend.from_pretrained(folder, local_files_only=True)
        self._model, info = model.from_pretrained(
            folder,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="eager",
            output_loading_info=True,
            dtype=torch.float32,
        )
        require(
            not any(info.values())
            and len(self._model.encoder.layers) == self.spec.layers
            and self._model.config.hidden_size == self.spec.width,
            "ks817_weights",
        )
        self._model.eval().requires_grad_(False)
        self.load_ns = time.perf_counter_ns() - start
        begin = time.perf_counter_ns()
        # Keep all weights loaded until both reference tensors have been read.
        inputs = tuple(_tones())
        reference = [self._forward(x, full=True).copy() for x in inputs]
        self._model.encoder.layers = self._model.encoder.layers[: self.spec.depth]
        self._model.eval()
        trimmed = [self._forward(x, full=False) for x in inputs]
        require(
            all(
                a.tobytes() == b.tobytes()
                for a, b in zip(reference, trimmed, strict=True)
            ),
            "ks817_layer",
        )
        self.tones = [sha(a.astype("<f4", copy=False).tobytes()) for a in trimmed]
        self.prepare_ns = time.perf_counter_ns() - begin
        self.check()

    def _forward(self, pcm, *, full):
        with self._torch.inference_mode():
            batch = self._front(_audio(pcm), sampling_rate=16000, return_tensors="pt")
            out = self._model(**batch, output_hidden_states=full)
            z = out.hidden_states[self.spec.depth] if full else out.last_hidden_state
            values = z.detach().numpy()
            require(
                values.dtype == np.float32
                and values.shape == (1, STEPS, self.spec.width)
                and np.isfinite(values).all(),
                "ks817_frame",
            )
            return values

    def extract(self, pcm):
        return _pool(self._forward(pcm, full=False), self.spec.width)

    def check(self):
        from nexa_ml import offline

        offline.assert_offline_effective()
        require(
            inventory(self._root, self._arm)[1] == self._files
            and not self._model.training
            and len(self._model.encoder.layers) == self.spec.depth
            and self._torch.get_num_threads() == 4
            and self._torch.get_num_interop_threads() == 1
            and self._torch.are_deterministic_algorithms_enabled(),
            "ks817_changed",
        )

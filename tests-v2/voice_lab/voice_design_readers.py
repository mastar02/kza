"""VD54-H. Offline CPU readers for one blind mono waveform per call.

Use one open reader per process for the whole schedule. The caller owns
ordering, native diagnostics and the comparison of contexts before/after a
run. Each call makes exactly one inference. Failures propagate without retry.
Sherpa exposes no generated token count or EOS. Q17 counts the final EOS
when present and preserves a capped hypothesis even if the text is empty.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import platform
import sys

import numpy as np

import experiment as exp
from experiment import require
from voice_design_mix import FRAME, HZ, LIMIT

NAMES = ("nano", "cohere", "ctces", "rnnte", "canary", "moon", "omni", "q17")
_Q17 = "q17-archives-hf/qwen3-asr-1.7b-hf"


class _Settings:
    """Record the exact SM1 factory and arguments without opening a model."""

    def __getattr__(self, method):
        return lambda **options: dict(factory=method, options=options)


def _stamps(folder, names):
    files = {name: folder / name for name in names}
    require(
        folder == exp.outside(folder)
        and folder.is_dir()
        and set(folder.iterdir()) == set(files.values())
        and all(
            not f.is_symlink() and f.is_file() and f.stat().st_nlink == 1
            for f in files.values()
        ),
        "vd54h_inventory",
    )
    return exp.stamps(files)


def _prepare(root, name):
    require(type(name) is str and name in NAMES, "vd54h_name")
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and root == exp.outside(root)
        and root.is_dir(),
        "vd54h_root",
    )
    require(
        sys.platform == "linux"
        and platform.machine() == "x86_64"
        and platform.python_version() == "3.13.18"
        and np.__version__ == "2.5.5"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "vd54h_cpu",
    )
    config = dict(
        schema="nexa-vd54-reader-v1",
        name=name,
        python=platform.python_version(),
        machine=platform.machine(),
        system=sys.platform,
        numpy=np.__version__,
        offline=True,
        device="cpu",
        audio_hz=HZ,
        pcm="mono-f32le",
        max_samples=LIMIT * FRAME,
    )
    if name == "q17":
        import q17_cpu as cpu

        folder = root / _Q17
        marks = _stamps(folder, cpu.FILES)
        config.update(backend="q17", settings=cpu.contract(folder), env=cpu.ENV)
    else:
        import sherpa_build as build
        import sherpa_models as models
        import sherpa_onnx as so

        require(so.__version__ == models.VERSION, "vd54h_sherpa")
        runtime = build.identify(name, so)
        assets = root / "assets/asr37"
        folder = assets / name
        model, marks = models.verify(assets, name)
        config.update(
            backend="sherpa-onnx",
            version=so.__version__,
            runtime=runtime,
            model=model,
            settings=models.configure(name, Path("."), _Settings()),
        )
    require(_stamps(folder, marks) == marks, "vd54h_changed")
    # Never expose mutable references to the shared model and package pins.
    return deepcopy(config), folder, marks


def context(root: Path, name: str) -> dict:
    """Verify the local resources and return path-independent JSON metadata."""
    return _prepare(root, name)[0]


def _signal(pcm):
    require(
        type(pcm) is np.ndarray
        and pcm.dtype == np.dtype("<f4")
        and pcm.ndim == 1
        and 0 < pcm.size <= LIMIT * FRAME
        and pcm.flags.c_contiguous
        and not pcm.flags.writeable
        and np.isfinite(pcm).all()
        and pcm.min() >= -1
        and pcm.max() <= 1,
        "vd54h_pcm",
    )
    return sha256(pcm).digest()


def _q17(reader, pcm):
    import q17_cpu as cpu

    ids, text = reader(pcm)
    cap = cpu.GENERATE["max_new_tokens"]
    require(
        type(ids) is list
        and 0 < len(ids) <= cap
        and all(
            type(t) is int and 0 <= t < len(reader.processor.tokenizer) for t in ids
        )
        and not any(t in cpu.EOS for t in ids[:-1])
        and (ids[-1] in cpu.EOS or len(ids) == cap)
        and reader.processor.decode(ids, skip_special_tokens=True) == text,
        "vd54h_tokens",
    )
    return text, len(ids), ids[-1] not in cpu.EOS


def open_reader(root: Path, name: str) -> Callable[[np.ndarray], dict]:
    """Validate before loading. The resulting callable accepts only PCM."""
    _, folder, marks = _prepare(root, name)
    if name == "q17":
        import q17_cpu as cpu

        engine = cpu.Reader(folder)
    else:
        import sherpa_models as models
        import sherpa_onnx as so

        engine = models.configure(name, folder.parent, so.OfflineRecognizer)
    require(_stamps(folder, marks) == marks, "vd54h_changed")

    def read(pcm: np.ndarray) -> dict:
        before = _signal(pcm)
        try:
            if name == "q17":
                text, tokens, truncated = _q17(engine, pcm)
            else:
                text, tokens, truncated = models.stream(engine, pcm), None, False
            require(
                type(text) is str and "\0" not in text and len(text.encode()) <= 4096,
                "vd54h_text",
            )
            status = "truncated" if truncated else "ok" if text.strip() else "empty"
            return dict(text=text, status=status, tokens=tokens)
        finally:
            require(_signal(pcm) == before, "vd54h_signal_changed")

    return read

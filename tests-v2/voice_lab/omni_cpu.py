"""OM54. An isolated CPU-only reader for the 521 frozen GR5 intervals."""

from importlib import metadata
from itertools import groupby
import json
import os
import platform
import sys
from types import SimpleNamespace

import numpy as np

import granite_cpu as assets
import granite_inputs as inputs
import granite_run as paired
import profile_stage as stage
import q17_tape as tape
from experiment import require
from hybrid_run import encode, sha

PLAN = "cf4e43c7fffdbcfc6303943dadfdc9b5283d95ce88585c3a665df929b3c421e2"
ORDER = "d18f13a701bf0d98c3303a5c4f82c29a7bc335ec10ed45ef3e0220d666e87889"
WEIGHTS = {
    "omniASR-CTC-300M.pt": "4d31c6a7725a03e90cf26080c67361928755a9f43d322dd574145fbe91c76aec",
    "omniASR_tokenizer.model": "b954cc166b0c9e0271b953fa226fa27ca706a25b7029e84579fe2c60a2b451fe",
}
LOCK = "3615cdab85e9ec826b95a32c8bb6ae250549479ee2e42eaf6f2c812529d9341b"
PACKAGES = {
    "torch": "2.8.0+cpu",
    "torchaudio": "2.8.0+cpu",
    "fairseq2": "0.6",
    "fairseq2n": "0.6+cpu",
    "omnilingual-asr": "0.2.0",
    "numpy": "1.26.4",
    "soundfile": "0.14.0",
}


def environment(root):
    home = root / "omni54-home"
    bindir = root / "omni54-cpu" / "bin"
    return dict(
        LANG="C.UTF-8",
        PATH=f"{bindir}:/usr/bin:/bin",
        HOME=str(home),
        TMPDIR=str(home / "tmp"),
        OPENBLAS_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        NUMBA_CACHE_DIR=str(home / "numba"),
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
        CUDA_VISIBLE_DEVICES="",
        TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
        FAIRSEQ2_ASSET_DIR=str(home / "cards"),
        FAIRSEQ2_CACHE_DIR=str(home / "cache"),
        HF_HOME=str(home / "hf"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    )


def contract(root):
    stage.private(root, folder=True)
    home = root / "omni54-home"
    for folder in (home, home / "cards", home / "tmp", root / "assets"):
        stage.private(folder, folder=True)
    stage.locked(root / "omni54-cpu2.lock", LOCK)
    weights = root / "assets" / "omni30054"
    card = f"""name: nexa_lab_om54_lex
tokenizer_family: char_tokenizer
tokenizer: {weights.as_uri()}/omniASR_tokenizer.model
---
name: nexa_lab_om54
model_family: wav2vec2_asr
model_arch: 300m
checkpoint: {weights.as_uri()}/omniASR-CTC-300M.pt
tokenizer_ref: nexa_lab_om54_lex
""".encode()
    cards = assets.files(home / "cards", {"local.yaml": sha(card)})
    return dict(
        model="facebook/omniASR-CTC-300M",
        revision="8e35f0cc28fa6099e0c14d56db85ce0423baa691",
        assets=assets.files(weights, WEIGHTS),
        weights=WEIGHTS,
        cards=cards,
        lock=LOCK,
        packages=PACKAGES,
        device="cpu",
        precision="float32",
        threads=4,
        interop=1,
        batch=1,
        sample_rate=16000,
        deterministic=True,
        decoder="ctc_greedy",
    )


def frames(n):
    require(type(n) is int and 0 < n <= 250 * 1280 and n % 1280 == 0, "om54_size")
    return n // 320 - 1


def decode(proc, ids, samples):
    require(
        type(ids) is list
        and len(ids) == frames(samples)
        and all(type(i) is int and 0 <= i < 9812 for i in ids),
        "om54_ids",
    )
    # Keep the blank until after the collapse, as in the original pipeline.
    text = proc([i for i, _ in groupby(ids)])
    require(
        type(text) is str and "\x00" not in text and len(text.encode()) <= 4096,
        "om54_text",
    )
    return text


class Reader:
    def __init__(self):
        import torch
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        require(not torch.cuda.is_available(), "om54_device")
        self.torch = torch
        self.pipe = ASRInferencePipeline(
            model_card="nexa_lab_om54", device="cpu", dtype=torch.float32
        )
        require(
            type(self.pipe.model).__name__ == "Wav2Vec2AsrModel"
            and not self.pipe.model.training,
            "om54_arch",
        )
        # Exercise the actual tokenizer from these pinned weights. The
        # separator must split repeats even when it renders no character.
        symbol = self.processor([5])
        require(
            len(symbol) == 1
            and decode(self.processor, [5, 5, 5], 1280) == symbol
            and decode(self.processor, [0, 0, 0], 1280) == ""
            and decode(self.processor, [5, 0, 5], 1280) == symbol * 2,
            "om54_collapse",
        )

    def processor(self, ids):
        return self.pipe.token_decoder(self.torch.tensor(ids, dtype=self.torch.int64))

    def __call__(self, signal):
        torch = self.torch
        n = frames(len(signal))
        observations = []

        def audit(module, args, result):
            logits, layout = result
            require(
                logits.shape == (1, n, 9812)
                and logits.dtype == torch.float32
                and logits.device.type == "cpu"
                and list(layout.seq_lens) == [n]
                and bool(torch.isfinite(logits).all()),
                "om54_logits",
            )
            observations.append(logits[0].argmax(dim=-1).tolist())

        handle = self.pipe.model.register_forward_hook(audit)
        try:
            with torch.inference_mode():
                answer = self.pipe.transcribe(
                    [dict(waveform=signal.copy(), sample_rate=16000)],
                    batch_size=1,
                )
        finally:
            handle.remove()
        require(len(observations) == 1, "om54_forwards")
        ids = observations[0]
        text = decode(self.processor, ids, len(signal))
        require(answer == [text], "om54_parity")
        return ids, text


def signals(stream):
    # The pipe never supplies paths, manifests of user audio, or labels.
    header = stream.readline(1 << 17)
    require(sha(header) == ORDER, "om54_order")
    keys, pcm = [], []
    for key, n in json.loads(header):
        frames(n)
        raw = stream.read(n * 4)
        require(len(raw) == n * 4 and sha(raw) == key, "om54_pcm")
        wave = np.frombuffer(raw, dtype="<f4")
        require(np.isfinite(wave).all() and np.abs(wave).max() <= 1.0, "om54_value")
        keys.append(key)
        pcm.append(wave)
    require(len(set(keys)) == len(pcm) == inputs.COUNT, "om54_count")
    return SimpleNamespace(keys=keys, pcm=pcm)


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise RuntimeError("network disabled")


def worker(root, verify, stream):
    sys.addaudithook(offline)
    require(
        sys.flags.isolated
        and platform.python_version() == "3.12.3"
        and all(os.environ.get(k) == v for k, v in environment(root).items())
        and all(metadata.version(k) == v for k, v in PACKAGES.items()),
        "om54_environment",
    )
    before = contract(root)
    bank = signals(stream)
    raw = stream.read(stage.LIMIT + 1)
    require(len(raw) <= stage.LIMIT and bool(raw) == verify, "om54_mode")
    tick = tape.start()
    reader = Reader()
    if verify:
        data = stage.record(raw, "om54_data")
        require(encode(data) == raw, "om54_encoding")
    else:
        data = dict(load=tape.elapsed(tick), records=tape.collect(bank, reader))
        raw = encode(data)
    paired.validate(bank, data, reader.processor, sys.modules[__name__])
    require(contract(root) == before and len(raw) <= stage.LIMIT, "om54_changed")
    return raw

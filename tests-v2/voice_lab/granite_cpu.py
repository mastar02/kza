"""GR5. One fixed, offline, CPU-only CTC reader, without vocabulary hints."""

from importlib import metadata
from itertools import groupby
import os
from pathlib import Path
import platform

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from profile_stage import private

MODEL = "ibm-granite/granite-speech-5.0-470m-turboctc"
REVISION = "b8e0718e5b6d70b2e079add8a07c7689c95b89f1"
VOCAB = 16384
BLANK = 0
STEP = 1280  # BA15 delivers an integer number of 80 ms frames.
PACKAGES = {
    "torch": "2.11.0+cpu",
    "torchaudio": "2.11.0+cpu",
    "transformers": "5.24.1",
    "numpy": "2.5.5",
    "safetensors": "0.8.0",
    "tokenizers": "0.23.3",
}
ENV = dict(
    CUDA_VISIBLE_DEVICES="",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    TOKENIZERS_PARALLELISM="false",
    OMP_NUM_THREADS="4",
    MKL_NUM_THREADS="4",
    OPENBLAS_NUM_THREADS="1",
)
WEIGHTS = {
    "config.json": "aabd64a2da736a1a1c21237c896b71628f6dd7364f1f5ec8a77f5e04b3ef1011",
    "generation_config.json": "ad32e8b87734e621ede4a52e64072a90b42b1599973a7c008efc1268541ea034",
    "processor_config.json": "3d7c14d3ed7a5218b2fd6797eaa5b3aa615c681938bd1734a510d7a6f8c1b9fb",
    "tokenizer.json": "a1c3ca763ce0690faf0df3456365358547acfdf766122c9e4a69be8e8708042e",
    "tokenizer_config.json": "2f61ece3468bf7ca7a1b6dd3fd5b809814315bea9c298feea035fda4931b9f02",
    "model.safetensors": "5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc",
}
FRONTEND = {
    "granite_speech5/feature_extraction_granite_speech5.py": "0fa9692a325ffcf516050688ffaf4ea5519b26b1700e5091f2120fc15bcc8209",
    "granite_speech5/modeling_granite_speech5.py": "a19f5867c22795dd1a67e9992841c83980919a31cb27d31a17948f4ba00ed5bf",
    "granite_speech5/processing_granite_speech5.py": "f3aeaac53a57a3fe16a2942d28643219b3eb2e649e619c73f83f0adf8fa5a12a",
    "parakeet/tokenization_parakeet.py": "f170422f744bfddd63a994d861a67f90aa0ee7df9d874c2ac8e1fbf0641cecf7",
}


def _identity(path, *, folder=False):
    state = private(path, folder=folder)
    # A first read on a relatime mount can update st_atime. Check identity,
    # permissions and both change clocks, including their nanoseconds.
    return (
        state.st_dev,
        state.st_ino,
        state.st_mode,
        state.st_nlink,
        state.st_uid,
        state.st_gid,
        state.st_size,
        state.st_mtime_ns,
        state.st_ctime_ns,
    )


def files(path, weights=None):
    weights = WEIGHTS if weights is None else weights
    before = _identity(path, folder=True)
    require({p.name for p in path.iterdir()} == set(weights), "gr5_assets")
    for name, pin in weights.items():
        asset = path / name
        first = _identity(asset)
        require(
            exp.digest(asset) == pin and first == _identity(asset),
            "gr5_asset_changed",
        )
    require(
        {p.name for p in path.iterdir()} == set(weights)
        and before == _identity(path, folder=True),
        "gr5_folder_changed",
    )
    return sha(encode(weights))


def check_environment(frontend):
    require(
        platform.system() == "Linux"
        and platform.machine() == "x86_64"
        and platform.python_version() == "3.13.18"
        and all(os.environ.get(k) == v for k, v in ENV.items())
        and all(metadata.version(k) == v for k, v in PACKAGES.items())
        and np.__version__ == PACKAGES["numpy"],
        "gr5_environment",
    )
    wheel = metadata.distribution("transformers")
    for name, pin in frontend.items():
        source = Path(wheel.locate_file("transformers/models/" + name))
        require(
            source.is_file() and not source.is_symlink() and exp.digest(source) == pin,
            "gr5_frontend",
        )


def contract(path):
    check_environment(FRONTEND)
    return dict(
        model=MODEL,
        revision=REVISION,
        assets=files(path),
        frontend=sha(encode(FRONTEND)),
        versions=PACKAGES,
        env=ENV,
        cpu_threads=4,
        interop_threads=1,
        precision="bfloat16",
        device="cpu",
        batch=1,
        beam=1,
        sample_rate=16000,
        blank=BLANK,
        prefix=False,
    )


def processor(path):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    require(
        type(proc).__name__ == "GraniteSpeech5Processor"
        and proc.feature_extractor.sampling_rate == 16000
        and proc.tokenizer.pad_token_id == BLANK
        and len(proc.tokenizer) == VOCAB,
        "gr5_processor",
    )
    return proc


def decode(proc, ids, samples):
    require(
        type(ids) is list
        and type(samples) is int
        and 0 < len(ids) <= 250
        and len(ids) * STEP == samples
        and all(type(t) is int and 0 <= t < VOCAB for t in ids),
        "gr5_ids",
    )
    text = proc.batch_decode([ids], skip_special_tokens=True)
    # CTC merges adjacent repeats before removing the blank. Check the
    # convenience path, which might otherwise silently change this order.
    reduced = [t for t, _ in groupby(ids) if t != BLANK]
    explicit = proc.tokenizer.decode(
        reduced, skip_special_tokens=True, group_tokens=False
    )
    require(
        text == [explicit]
        and type(explicit) is str
        and "\x00" not in explicit
        and len(explicit.encode()) <= 4096,
        "gr5_decode",
    )
    return explicit


class Reader:
    def __init__(self, folder):
        import torch
        import torchaudio
        from transformers import AutoModelForCTC

        require(
            torch.__version__ == PACKAGES["torch"]
            and torchaudio.__version__ == PACKAGES["torchaudio"]
            and not torch.cuda.is_available(),
            "gr5_cpu",
        )
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        self.torch = torch
        self.processor = processor(folder)
        self.model = AutoModelForCTC.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
        ).eval()
        require(
            type(self.model).__name__ == "GraniteSpeech5ForCTC"
            and self.model.config.pad_token_id == BLANK
            and self.model.config.vocab_size == VOCAB
            and self.model.device.type == "cpu"
            and self.model.dtype == torch.bfloat16
            and torch.get_num_threads() == 4
            and torch.get_num_interop_threads() == 1,
            "gr5_model",
        )

    def __call__(self, pcm):
        torch = self.torch
        require(
            pcm.ndim == 1
            and pcm.dtype == np.dtype("<f4")
            and len(pcm)
            and not len(pcm) % STEP
            and np.isfinite(pcm).all()
            and np.max(np.abs(pcm)) <= 1,
            "gr5_pcm",
        )
        with torch.inference_mode():
            inputs = self.processor(
                [pcm], sampling_rate=16000, device=self.model.device
            )
            inputs.to(self.model.device, dtype=self.model.dtype)
            result = self.model.generate(**inputs, return_dict_in_generate=True)
            require(
                result.logits.shape == (1, len(pcm) // STEP, VOCAB)
                and torch.isfinite(result.logits).all()
                and result.sequences.shape == (1, len(pcm) // STEP)
                # A single, frame-aligned clip has no right-hand padding.
                # Verify all emitted choices before decoding the CTC path.
                and torch.equal(result.sequences, result.logits.argmax(dim=-1)),
                "gr5_output",
            )
            ids = result.sequences[0].tolist()
            return ids, decode(self.processor, ids, len(pcm))

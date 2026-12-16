"""Native, CPU-only Q17. The reader receives a single anonymous signal."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import sys
from pathlib import Path

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import sha

HUB = "Qwen/Qwen3-ASR-1.7B-hf"
REVISION = "bcd2b5b7f32b480ab5790554cfa8347f246a14f3"
WEIGHTS = "d51f398c031e13b74712b640ff19243e2f32ac761bb5a8ff6bbda7cba4f644fc"
PACKAGES = {
    "numpy": "2.5.5",
    "safetensors": "0.8.0",
    "torch": "2.15.0+cpu",
    "transformers": "5.24.1",
    "tokenizers": "0.23.3",
    "huggingface-hub": "2.7.0",
    "scipy": "1.18.1",
}
ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
}
FILES = {
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "generation_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "tokenizer.json",
}
EOS = (151643, 151645)
GENERATE = {"num_beams": 1, "do_sample": False, "max_new_tokens": 64}
LANG = "Spanish"
THREADS = 4


def external(path: Path) -> bool:
    """Do not follow aliases or treat a dangling repository marker as absence."""
    if not path.is_absolute() or exp.outside(path) != path:
        return False
    for parent in (path, *path.parents):
        try:
            (parent / ".git").lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        return False
    return True


def check_model(path: Path) -> str:
    require(
        external(path) and path.is_dir() and {f.name for f in path.iterdir()} == FILES,
        "q17_files",
    )
    lines = []
    for name in FILES:
        p = path / name
        require(
            not p.is_symlink()
            and p.is_file()
            and p.stat().st_nlink == 1
            and 0
            < p.stat().st_size
            <= (4_220_320_824 if name.endswith(".safetensors") else 32 << 20),
            "q17_file",
        )
        lines.append(f"{exp.digest(p)}  {name}\n")
    digest = sha("".join(sorted(lines)).encode())
    require(digest == WEIGHTS, "q17_weights")
    return digest


def contract(path: Path) -> dict:
    require(
        sys.platform == "linux"
        and platform.machine() == "x86_64"
        and platform.python_version() == "3.13.18"
        and all(os.environ.get(k) == v for k, v in ENV.items())
        and all(importlib.metadata.version(k) == v for k, v in PACKAGES.items()),
        "q17_environment",
    )
    return dict(
        hub=HUB,
        revision=REVISION,
        model_manifest_sha256=check_model(path),
        packages=PACKAGES,
        platform="linux-x86_64",
        python=platform.python_version(),
        device="cpu",
        dtype="bfloat16",
        threads=THREADS,
        interop_threads=1,
        batch=1,
        language=LANG,
        prompt=None,
        generation=GENERATE,
        audio_hz=16000,
        eos=list(EOS),
        attention="sdpa",
        parameters=2038052480,
        offline=True,
        trust_remote_code=False,
        safetensors=True,
    )


def processor(path):
    from transformers import Qwen3ASRProcessor

    return Qwen3ASRProcessor.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )


class Reader:
    """One independent, greedy decode. Never carry hidden states across reads."""

    def __init__(self, path):
        import torch
        from transformers import Qwen3ASRForConditionalGeneration

        torch.set_num_threads(THREADS)
        torch.set_num_interop_threads(1)
        require(
            not torch.cuda.is_available()
            and torch.get_num_threads() == THREADS
            and torch.get_num_interop_threads() == 1,
            "q17_device",
        )
        self.torch = torch
        self.processor = processor(path)
        self.model, info = Qwen3ASRForConditionalGeneration.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
            output_loading_info=True,
        )
        self.model.eval()
        require(
            set(info)
            == {"error_msgs", "missing_keys", "mismatched_keys", "unexpected_keys"}
            and not any(info.values())
            and not self.model.training
            and self.model.device.type == "cpu"
            and self.model.dtype == torch.bfloat16
            and self.model.config._attn_implementation == "sdpa"
            and self.model.num_parameters() == 2038052480
            and tuple(self.model.generation_config.eos_token_id) == EOS,
            "q17_load",
        )

    def __call__(self, pcm):
        require(
            pcm.dtype == np.dtype("<f4")
            and pcm.ndim == 1
            and not pcm.flags.writeable
            and np.isfinite(pcm).all(),
            "q17_pcm",
        )
        with self.torch.inference_mode():
            features = self.processor.apply_transcription_request(
                audio=pcm.copy(), language=LANG, prompt=None, return_tensors="pt"
            ).to(device="cpu", dtype=self.torch.bfloat16)
            prefix = features["input_ids"]
            result = self.model.generate(**features, **GENERATE)
            n = prefix.shape[-1]
            require(
                result.ndim == 2
                and result.shape[0] == 1
                and n > 0
                and self.torch.equal(result[:, :n], prefix),
                "q17_prefix",
            )
            generated = result[0, n:].tolist()
            return generated, self.processor.decode(generated, skip_special_tokens=True)

"""VX52. Offline, per-publication evaluation of Voxtral Realtime on CPU."""

from importlib import metadata
from pathlib import Path

import numpy as np

import experiment as exp
from experiment import require
import granite_cpu as cpu
from hybrid_run import encode, sha

PLAN = "6859a30b3d431d8661f28cbdb5b03d6db81c943f638adeb20169171a95e40311"
MODEL = "mistralai/Voxtral-Mini-4B-Realtime-2602"
REVISION = "8160ae27f7475eb76809dc4ac296817a05fc60e8"
VOCAB = 131072
FIRST_TEXT = 1000
BOS, EOS, PAD, WAIT, WORD = 1, 2, 11, 32, 33
LEFT, DELAY, RIGHT = 32, 6, 17
PREFIX = [BOS] + [WAIT] * (LEFT + DELAY)
PACKAGES = {"mistral-common": "1.13.1", "tiktoken": "0.14.0", "soxr": "1.2.0"}
WEIGHTS = {
    "config.json": "96582f5809ad179531d47f9f89d76c696058fbdeff608d6611dcb7e076ea7e93",
    "generation_config.json": "1fabdbadf2e0ea9e2c36e2a8460a53caa694c1324136e4158032b0a32ff6beec",
    "processor_config.json": "5fbc4247e0b3b72c1b501b872c4fd6432b1f0fcc1939dcdf1fa5142c6d2ce070",
    "tekken.json": "8434af1d39eba99f0ef46cf1450bf1a63fa941a26933a1ef5dbbf4adf0d00e44",
    "model.safetensors": "e745e4902df6a4c48f29f2f8dc1f6d0fb4cc73c7156bc45923451a5bcdfcd1d6",
}
FRONTEND = {
    "voxtral_realtime/configuration_voxtral_realtime.py": "8e49ffa74a2fbb716313ba2ad82fde8010266a799418c67129b6820d4b608324",
    "voxtral_realtime/feature_extraction_voxtral_realtime.py": "1f061d83a61e66298e7edc1cef15a32e1cfa2d7688f669eccfa71efac46fb160",
    "voxtral_realtime/modeling_voxtral_realtime.py": "d26e2f3761a34623500474cefef2b8220614a69fc7169061fd63fe80157577c4",
    "voxtral_realtime/processing_voxtral_realtime.py": "04020587e42242bad545d79f61ffc23d71e65d0c3c7a20e27fbf6e0480d4943a",
}
TOKENIZER = {
    "transformers/tokenization_mistral_common.py": "f132c6dbcce84654bb7f35d13c7f1b6b3de01270d3d6d027fc5d4124431da6e3",
    "mistral_common/tokens/tokenizers/audio.py": "db2d710f276a1cfc64efe500b7e18fbbf961f8c5d822cc14e43a13b63d8dc23b",
    "mistral_common/tokens/tokenizers/tekken.py": "533dce2af58b6be0487ef1deb9261452ff5b17ca29ea5baaad36383f799cfd3a",
    "mistral_common/tokens/tokenizers/mistral.py": "204a22ffc532a725cee7d554e8c91e669f89124241f58766dd97f99e83575fe0",
}


def contract(path):
    cpu.check_environment(FRONTEND)
    require(all(metadata.version(k) == v for k, v in PACKAGES.items()), "vx_packages")
    for file, pin in TOKENIZER.items():
        wheel = metadata.distribution(file.split("/")[0].replace("_", "-"))
        source = Path(wheel.locate_file(file))
        require(
            source.is_file() and not source.is_symlink() and exp.digest(source) == pin,
            "vx_tokenizer",
        )
    return dict(
        model=MODEL,
        revision=REVISION,
        assets=cpu.files(path, WEIGHTS),
        frontend=sha(encode(FRONTEND | TOKENIZER)),
        versions=cpu.PACKAGES | PACKAGES,
        env=cpu.ENV,
        device="cpu",
        cpu_threads=4,
        interop_threads=1,
        precision="bfloat16",
        batch=1,
        beam=1,
        sample_rate=16000,
        do_sample=False,
        language=None,
        prompt=None,
        streaming=False,
        delay_ms=480,
        step=cpu.STEP,
        prefix=PREFIX,
        right_pad_tokens=RIGHT,
    )


def processor(path):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    tok = proc.tokenizer
    fe = proc.feature_extractor
    require(
        type(proc).__name__ == "VoxtralRealtimeProcessor"
        and type(tok).__name__ == "MistralCommonBackend"
        and (tok.vocab_size, tok.bos_token_id, tok.eos_token_id, tok.pad_token_id)
        == (VOCAB, BOS, EOS, PAD)
        and (fe.feature_size, fe.n_fft, fe.hop_length, fe.sampling_rate)
        == (128, 400, 160, 16000)
        and (
            proc.num_delay_tokens,
            proc.num_right_pad_tokens,
            proc.audio_length_per_tok,
        )
        == (DELAY, RIGHT, 8)
        and proc.mistral_common_audio_config.transcription_delay_ms == 480,
        "vx_processor",
    )
    return proc


def _steps(samples):
    require(
        type(samples) is int
        and cpu.STEP <= samples <= 250 * cpu.STEP
        and not samples % cpu.STEP,
        "vx_interval",
    )
    return samples // cpu.STEP + LEFT + RIGHT


def _valid(ids, steps):
    # Unlike a text generator, the hard cap here is a feature-clock limit.
    # A complete sequence may exhaust that clock without emitting EOS.
    return (
        type(ids) is list
        and 1 <= len(ids) <= steps - len(PREFIX)
        and all(type(n) is int for n in ids)
        and (ids[-1] == EOS or len(ids) == steps - len(PREFIX))
        and all(
            n in (WAIT, WORD) or FIRST_TEXT <= n < VOCAB
            for n in (ids[:-1] if ids[-1] == EOS else ids)
        )
    )


def decode(proc, ids, samples):
    require(_valid(ids, _steps(samples)), "vx_ids")
    batch = proc.batch_decode([ids], skip_special_tokens=True)
    text = proc.tokenizer.decode(
        [n for n in ids if n >= FIRST_TEXT], skip_special_tokens=True
    )
    require(
        type(text) is str
        and batch == [text]
        and "\0" not in text
        and "\ufffd" not in text
        and not any(0xD800 <= ord(c) <= 0xDFFF for c in text)
        and len(text.encode()) <= 4096,
        "vx_text",
    )
    return text


def generated(torch, result, prefix, steps):
    out, scores = result.sequences, result.logits
    require(
        prefix.shape == (1, len(PREFIX))
        and prefix.tolist() == [PREFIX]
        and type(scores) is tuple
        and 1 <= len(scores) <= steps - len(PREFIX)
        and out.shape == (1, len(PREFIX) + len(scores))
        and torch.equal(out[:, : len(PREFIX)], prefix),
        "vx_prefix",
    )
    suffix = out[:, len(PREFIX) :]
    for i, logits in enumerate(scores):
        require(
            logits.shape == (1, VOCAB)
            and torch.isfinite(logits).all()
            and torch.equal(logits.argmax(dim=-1), suffix[:, i]),
            "vx_choice",
        )
    ids = suffix[0].tolist()
    require(all(type(n) is int for n in ids), "vx_integer")
    return ids


def _features(torch, batch, steps):
    require(
        set(batch)
        == {"input_ids", "input_features", "attention_mask", "num_delay_tokens"}
        and batch["input_ids"].tolist() == [PREFIX]
        and batch["input_ids"].dtype == torch.long
        and batch["attention_mask"].shape == (1, len(PREFIX))
        and (batch["attention_mask"] == 1).all()
        and batch["input_features"].shape == (1, 128, 8 * steps)
        and torch.isfinite(batch["input_features"]).all()
        and batch["num_delay_tokens"].ndim == 0
        and batch["num_delay_tokens"].item() == DELAY,
        "vx_features",
    )


class Reader:
    def __init__(self, folder):
        import torch
        from transformers import VoxtralRealtimeForConditionalGeneration

        require(
            torch.__version__ == cpu.PACKAGES["torch"]
            and not torch.cuda.is_available(),
            "vx_cpu",
        )
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        self.torch = torch
        self.processor = processor(folder)
        self.model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
        ).eval()
        cfg = self.model.config
        require(
            cfg.text_config.vocab_size == VOCAB
            and cfg.audio_length_per_tok == 8
            and cfg.audio_config.num_mel_bins == 128
            and self.model.generation_config.eos_token_id == EOS
            and self.model.device.type == "cpu"
            and self.model.dtype == torch.bfloat16
            and torch.get_num_threads() == 4
            and torch.get_num_interop_threads() == 1,
            "vx_model",
        )

    def __call__(self, pcm):
        require(
            type(pcm) is np.ndarray
            and pcm.ndim == 1
            and pcm.dtype == np.dtype("<f4")
            and np.isfinite(pcm).all()
            and (np.abs(pcm) <= 1).all(),
            "vx_signal",
        )
        steps = _steps(len(pcm))
        torch = self.torch
        with torch.inference_mode():
            data = self.processor(pcm.copy(), return_tensors="pt", is_streaming=False)
            _features(torch, data, steps)
            data = data.to(self.model.device, dtype=self.model.dtype)
            prefix = data["input_ids"].clone()
            result = self.model.generate(
                **data,
                do_sample=False,
                num_beams=1,
                return_dict_in_generate=True,
                output_logits=True,
            )
            ids = generated(torch, result, prefix, steps)
            if not _valid(ids, steps):
                # An unexpected reserved symbol or early stop is a failed
                # read, not permission to silently crop or retry the result.
                raise ValueError("vx_output")
            text = decode(self.processor, ids, len(pcm))
            return ids, text

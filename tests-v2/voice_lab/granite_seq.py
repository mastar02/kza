"""GB52. Fixed greedy decoder for sealed, synthetic BA15 utterances."""

import numpy as np

import granite_cpu as cpu
from experiment import Invalid, require
from hybrid_run import encode, sha

PLAN = "eeb35eb13c3e6bc461e185b37c38128df76037b56d6362f7315c67e0abd9f406"
MODEL = "ibm-granite/granite-speech-5.0-2b"
REVISION = "cf467f6cc2698739019113bc71739c4663b81d80"
VOCAB = 100353
EOS = 100257
PAD = 100256
AUDIO = 100352
LIMIT = 96
PROMPT = "<|audio|>transcribe the speech with proper punctuation and capitalization."
WEIGHTS = {
    "added_tokens.json": "b4956ad3505e979f2f25cc2e2be2163d8e23730f854b6c5a14ed106f3dd90549",
    "config.json": "14e35a6daa1b4bdd38b3fc0b62eaf519e8993a2fbbbc2b527432c684376d62a3",
    "generation_config.json": "4a5e80bbcf4116a96b385e0af3ff94b03a7393d424a1201cb1f974e9ffc2e1da",
    "preprocessor_config.json": "382a6f26300937721969b01909c96c2e519620b6781f7b45cb8b2e348a932d87",
    "processor_config.json": "13edc723022827cc3620ba2e2b4bcf52287b365d77e60a31227f0a4b7dea5f9c",
    "special_tokens_map.json": "c08676c49fd7969a3130f72be6d4bf34da66aa484a6e21dffe359893a1bd5f2e",
    "tokenizer.json": "43ca88fd0519c64ef93fa0a90cbc4e560fe485b5ba60348a86bc3c624f37918e",
    "tokenizer_config.json": "d73f1764da53505c5f9ef0faad27a48f05957e95c98456cdbb12e9b758c4e3c4",
    "vocab.json": "8af71076de8b0b626eed0f4c984faf0a7c062479164b2a31308a948524d4f69c",
    "merges.txt": "b6fe424e334903f7fb84d3a106d9730455f4744b9fe3c21ee136d97a00e72502",
    "chat_template.jinja": "e3219da52634178f68696475ea4518ade9d1b5c9a71b825f28312b73afc432c0",
    "model.safetensors": "4151269881d2dd825d45ca75d6552b2a20e6e39d0934ed84c4db826af8bf6d88",
}
FRONTEND = {
    "granite_speech/configuration_granite_speech.py": "52d7934e5abac605684b2abefd54112cde00f770e5b1a2a98673eedb313dd4dd",
    "granite_speech/feature_extraction_granite_speech.py": "d939e2bf7ddc32eeced3d0216cedff7a2c3bacfa3fe587efa7319a81bde3c4e4",
    "granite_speech/modeling_granite_speech.py": "572b494d1ec30de27b5e82a9899e567ef00630f17bf2e0f769d144c168e6aed9",
    "granite_speech/processing_granite_speech.py": "882d57631386df3136c28b13eaa7afe6c4778decafb999f2d8d9beec192abda7",
    "granite/modeling_granite.py": "a3a2cf9347e9e73b132309eda39dc03f6819a5f9699b59b8983702ac1f01baf5",
}


def contract(path):
    cpu.check_environment(FRONTEND)
    return dict(
        model=MODEL,
        revision=REVISION,
        assets=cpu.files(path, WEIGHTS),
        frontend=sha(encode(FRONTEND)),
        versions=cpu.PACKAGES,
        env=cpu.ENV,
        cpu_threads=4,
        interop_threads=1,
        precision="bfloat16",
        device="cpu",
        batch=1,
        beam=1,
        sample_rate=16000,
        do_sample=False,
        max_new_tokens=LIMIT,
        eos=EOS,
        prompt=PROMPT,
    )


def processor(path):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    tok = proc.tokenizer
    require(
        type(proc).__name__ == "GraniteSpeechProcessor"
        and proc.audio_processor.sampling_rate == 16000
        and min(tok.all_special_ids) >= PAD
        and len(tok) == VOCAB
        and tok.pad_token_id == PAD
        and tok.eos_token_id == EOS
        and tok.convert_tokens_to_ids("<|audio|>") == AUDIO,
        "gb52_processor",
    )
    return proc


def decode(proc, ids, samples):
    require(
        type(ids) is list
        and 1 <= len(ids) <= LIMIT
        and type(samples) is int
        and cpu.STEP <= samples <= 250 * cpu.STEP
        and not samples % cpu.STEP
        and type(ids[-1]) is int
        and ids[-1] == EOS
        and all(type(t) is int and 0 <= t < PAD for t in ids[:-1]),
        "gb52_ids",
    )
    batch = proc.tokenizer.batch_decode([ids], skip_special_tokens=True)
    plain = proc.tokenizer.decode(ids[:-1], skip_special_tokens=False)
    require(
        type(plain) is str
        and batch == [plain]
        and "\0" not in plain
        and "\ufffd" not in plain
        and not any(0xD800 <= ord(c) <= 0xDFFF for c in plain)
        and len(plain.encode()) <= 4096,
        "gb52_text",
    )
    return plain


def generated(torch, result, prefix):
    scores = result.logits
    out = result.sequences
    require(
        prefix.ndim == 2
        and prefix.shape[0] == 1
        and prefix.shape[1] > 0
        and type(scores) is tuple
        and 1 <= len(scores) <= LIMIT
        and out.shape == (1, prefix.shape[1] + len(scores))
        and torch.equal(out[:, : prefix.shape[1]], prefix),
        "gb52_prefix",
    )
    suffix = out[:, prefix.shape[1] :]
    for i, logits in enumerate(scores):
        require(
            logits.shape == (1, VOCAB)
            and torch.isfinite(logits).all()
            and torch.equal(logits.argmax(dim=-1), suffix[:, i]),
            "gb52_choice",
        )
    ids = suffix[0].tolist()
    require(all(type(t) is int for t in ids), "gb52_integers")
    return ids


class Reader:
    def __init__(self, folder):
        import torch
        import torchaudio
        from transformers import AutoModelForSpeechSeq2Seq

        require(
            torch.__version__ == cpu.PACKAGES["torch"]
            and torchaudio.__version__ == cpu.PACKAGES["torchaudio"]
            and not torch.cuda.is_available(),
            "gb52_cpu",
        )
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        self.torch = torch
        self.processor = processor(folder)
        self.prompt = self.processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": PROMPT}],
            tokenize=False,
            add_generation_prompt=True,
        )
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
        ).eval()
        require(
            type(self.model).__name__ == "GraniteSpeechForConditionalGeneration"
            and self.model.config.text_config.vocab_size == VOCAB
            and self.model.config.audio_token_index == AUDIO
            and self.model.generation_config.eos_token_id == EOS
            and self.model.device.type == "cpu"
            and self.model.dtype == torch.bfloat16
            and torch.get_num_threads() == 4
            and torch.get_num_interop_threads() == 1,
            "gb52_model",
        )

    def __call__(self, pcm):
        torch = self.torch
        require(
            pcm.ndim == 1
            and pcm.dtype == np.dtype("<f4")
            and 0 < len(pcm) <= 250 * cpu.STEP
            and not len(pcm) % cpu.STEP
            and np.isfinite(pcm).all()
            and np.max(np.abs(pcm)) <= 1,
            "gb52_audio",
        )
        with torch.inference_mode():
            wav = torch.from_numpy(pcm.copy()).unsqueeze(0)
            data = self.processor(
                self.prompt, wav, device=self.model.device, return_tensors="pt"
            ).to(self.model.device)
            prefix = data["input_ids"].clone()
            require((prefix == AUDIO).any(), "gb52_audio_token")
            output = self.model.generate(
                **data,
                max_new_tokens=LIMIT,
                do_sample=False,
                num_beams=1,
                output_logits=True,
                return_dict_in_generate=True,
            )
            ids = generated(torch, output, prefix)
            try:
                return ids, decode(self.processor, ids, len(pcm))
            except Invalid:
                # A truncated response is counted against the recognizer.
                # Structural violations above instead invalidate the run.
                raise ValueError("gb52_bad_completion") from None

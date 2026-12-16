"""FA1. Compare fixed teacher-forced prefixes on the sealed synthetic OFF bank."""

import argparse
import hashlib
import json
import math
import os
import time
from importlib.metadata import version
from pathlib import Path

import contrast_names
import experiment as exp
import off_contrast
import off_contrast_bank as bank
import recognize
from experiment import require

MANIFEST = "250839f564e748241f0655209e1288554f8635b686b966a776091eaee0147a36"
FREEZE = "ffbd0d68d0ac50db9b2caa1c8fef60f2a6ec3871d1736999a54338a1fbaed173"
WEIGHTS = "7a2d0810311d16a0a3ccb06a42f2f034bbb6afe64d6aae2ec8aafe19a28044cf"
MODEL = exp.WHISPER["turbo"]
BATCH = 4
FLOOR = 1e-30
PREFIXES = (
    " Nexa, apaga",
    " Nexa, apagá",
    " Nexa, apágame",
    " Nexa, apagar",
    " Nexa, paga",
    " Nexa, pagá",
    " Nexa, págame",
    " Nexa, a pagar",
    " Nexa, para",
    " Nexa, apagada",
    " Nexa, no apagues",
    " Nexa, no la apagues",
    " Nexa, prende",
    " Nexa, enciende",
    " Nexa, la luz",
    " Nexa, a parar",
    " Nexa, papá",
    " Nexa, aprende",
    " Alexa, apaga",
    " Nexa, ella dijo",
)


def encoded(value):
    return (
        json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def likelihood(tokens, results):
    require(len(results) == len(tokens) == BATCH, "wrong_count")
    scores = []
    for candidate, result in zip(tokens, results, strict=True):
        probs = result.text_token_probs
        require(len(probs) == len(candidate) > 0, "wrong_alignment")
        require(
            all(type(p) is float and 0.0 <= p <= 1.0 for p in probs), "bad_probability"
        )
        scores.append(math.fsum(math.log(max(FLOOR, p)) for p in probs))
    return scores


def artifacts(assets):
    root = exp.outside(assets)
    opts = contrast_names.decoder_options(root, "plain")
    files = exp.artifact_files(opts, {})
    require(all(p == exp.outside(p) for p in files.values()), "invalid_link")
    fingerprint = exp.fingerprint(files)
    require(fingerprint == {MODEL: {"files": 5, "sha256": WEIGHTS}}, "changed_turbo")
    return exp.stamps(files)


def decoder(assets):
    import ctranslate2 as ct
    import numpy as np
    from faster_whisper import WhisperModel
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer

    model = WhisperModel(
        str(assets / "models" / MODEL),
        device="cuda",
        device_index=0,
        compute_type="float16",
        cpu_threads=2,
        local_files_only=True,
    )
    engine = model.model
    require(
        engine.device == "cuda"
        and engine.compute_type == "float16"
        and engine.is_multilingual,
        "wrong_runtime",
    )
    tokenizer = Tokenizer(model.hf_tokenizer, True, language="es", task="transcribe")
    candidates = [tokenizer.encode(text) for text in PREFIXES]
    require(
        len(set(map(tuple, candidates))) == len(PREFIXES) == 20
        and all(
            tokenizer.decode(t) == s for t, s in zip(candidates, PREFIXES, strict=True)
        ),
        "bad_vocabulary",
    )

    def compute(pcm):
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        require(0 < len(audio) <= 12 * 16000 and len(audio) % 160 == 0, "bad_duration")
        frames = len(audio) // 160
        features = pad_or_trim(model.feature_extractor(audio))
        require(features.shape == (128, 3000), "bad_features")
        memory = np.asarray(model.encode(features).to_device(ct.Device.cpu))
        require(
            memory.shape == (1, 1500, 1280)
            and memory.dtype == np.float16
            and np.isfinite(memory).all(),
            "bad_encoding",
        )
        batch = ct.StorageView.from_array(np.repeat(memory, BATCH, axis=0))
        result = []
        for i in range(0, len(candidates), BATCH):
            group = candidates[i : i + BATCH]
            values = engine.align(
                batch, tokenizer.sot_sequence, group, [frames] * BATCH
            )
            result.extend(likelihood(group, values))
        return result

    return compute, candidates


def inputs(root):
    require(exp.digest(root / "run.json") == FREEZE, "wrong_source")
    return bank.load(root, MANIFEST)


def capture(root, waves, compute, stats):
    import psutil

    process = psutil.Process()
    cache = {}
    rows = []
    elapsed, cpu = [], []
    for index, case in enumerate(bank.grid()):
        pcm = bank.read(root, case, waves)
        key = waves[case.key]
        if key not in cache:
            if index == 0:
                trial = compute(pcm)
            start = time.perf_counter_ns()
            process_start = time.process_time_ns()
            scores = compute(pcm)
            cpu.append(time.process_time_ns() - process_start)
            elapsed.append(time.perf_counter_ns() - start)
            if index == 0:
                require(encoded(trial) == encoded(scores), "unstable_warmup")
            require(
                len(scores) == 20
                and all(type(x) is float and -10000 <= x <= 0 for x in scores),
                "invalid_scores",
            )
            cache[key] = scores
            if len(cache) % 20 == 0:
                gpu = recognize.gpu_mib()
                if gpu is not None:
                    stats["gpu_sample_max_mib"] = max(
                        stats["gpu_sample_max_mib"] or 0, gpu
                    )
                stats["rss_sample_max_mib"] = max(
                    stats["rss_sample_max_mib"], process.memory_info().rss // 2**20
                )
        rows.append(dict(id=case.key, wave=key, logp=cache[key]))
        bank.progress("align", index + 1)
    require(len(rows) == 960 and len(cache) == 940, "broken_grid")
    stats.update(unique=len(cache), rows=len(rows), wall_ns=elapsed, process_ns=cpu)
    return b"".join(map(encoded, rows))


def provenance():
    source = off_contrast.source()
    source["runners"].update(
        {
            "tests-v2/voice_lab/" + n: exp.digest(exp.LAB / n)
            for n in ("forced_prefix.py", "FORCED_PREFIX.md")
        }
    )
    return source


def run(root, assets, out):
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
        and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID",
        "wrong_gpu",
    )
    root, assets, out = map(exp.outside, (root, assets, out))
    require(
        not out.exists()
        and not out.is_relative_to(root)
        and not out.is_relative_to(assets),
        "output_in_use",
    )
    source = provenance()
    waves = inputs(root)
    stamps = artifacts(assets)
    out.mkdir(mode=0o700)
    stats = dict(
        schema="nexa-synthetic-forced-prefix-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=source,
        manifest_sha256=MANIFEST,
        freeze_sha256=FREEZE,
        weights_sha256=WEIGHTS,
        options=dict(
            batch=BATCH,
            floor=FLOOR,
            language="es",
            mode="transcribe",
            device="cuda:0",
            precision="float16",
            threads=2,
            mel_frames=3000,
        ),
        packages={
            k: version(k)
            for k in ("ctranslate2", "numpy", "faster-whisper", "tokenizers", "psutil")
        },
        gpu_sample_max_mib=None,
        rss_sample_max_mib=0,
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    t = time.perf_counter_ns()
    compute, tokens = decoder(assets)
    stats.update(load_ns=time.perf_counter_ns() - t, tokens=tokens)
    raw = capture(root, waves, compute, stats)
    require(
        waves == inputs(root)
        and stamps == artifacts(assets)
        and source == provenance(),
        "input_drift",
    )
    stats.update(
        rows_sha256=hashlib.sha256(raw).hexdigest(),
        status="complete",
        ended_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    with (out / "scores.jsonl").open("xb") as stream:
        stream.write(raw)
    with (out / "run.json").open("xb") as stream:
        stream.write(encoded(stats))
    print(stats["unique"], stats["rows"], stats["rows_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "assets", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    os.umask(0o077)
    run(a.bank, a.assets, a.out)

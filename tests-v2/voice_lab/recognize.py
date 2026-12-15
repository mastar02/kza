"""Run one ASR candidate against frozen artificial signals or exact native crops.

Results with no comparable model confidence are for ASR analysis only. Never
substitute a made-up confidence to admit a simulated or a live household action.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from array import array
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from corpus import HZ, digest

HINTS = "Nexa, luz, luces, amarilla, amarillo, cálida, prendé, apagá, poné, escritorio, living, cocina, hall"
ENGINES = ["turbo", "large", "nemotron", "qwen3", "whisper.cpp", "vosk", "vosk-grammar"]
ID = re.compile(
    r"(?:tune|holdout|guard)-[0-9]+-[0-9]{3}-[0-9]+|blind-[01]-[0-9]{3}-[0-3]"
)


def indexed(path: Path) -> dict[str, dict]:
    """Do not silently deduplicate samples, including failures."""
    result = {}
    with path.open(encoding="utf8") as handle:
        for line in handle:
            row = json.loads(line)
            key = row["id"]
            if not ID.fullmatch(key) or key in result:
                raise ValueError("invalid or duplicate synthetic case")
            result[key] = row
    if not result:
        raise ValueError("empty input")
    return result


def pcm_digest(samples):
    """Hash exactly the mono float32 little-endian crop delivered to a decoder."""
    pcm = array("f", samples)
    if sys.byteorder != "little":
        pcm.byteswap()
    return hashlib.sha256(pcm).hexdigest()


def bank(bank_dir: Path, capture: Path | None = None):
    """Check provenance, completeness, checksums and frame counts before use."""
    import soundfile as sf

    rows = indexed(bank_dir / "manifest.jsonl")
    clips = indexed(capture) if capture else {}
    if capture and rows.keys() != clips.keys():
        raise ValueError("incomplete or mispaired capture")
    for key, row in rows.items():
        path = bank_dir / (key + ".wav")
        if row["schema"] != "nexa-synthetic-v1" or row["sha256"] != digest(path):
            raise ValueError(f"unexpected data for {key}")
        pcm, hz = sf.read(path, dtype="float32")
        if hz != HZ or pcm.ndim != 1 or len(pcm) != row["samples"]:
            raise ValueError(f"wrong waveform format for {key}")
        if capture:
            if clips[key]["sha256"] != row["sha256"]:
                raise ValueError(f"changed signal for {key}")
            views = clips[key]["clips"]
        else:
            # Known boundaries are an ASR ceiling, not a detector or a live path.
            views = [{"start": row["onset"] - 320 * 16, "end": row["end"] + 320 * 16}]
        for i, view in enumerate(views):
            start, end = view["start"], view["end"]
            if not 0 <= start < end <= len(pcm):
                raise ValueError(f"invalid crop for {key}")
            yield row, i, view, pcm[start:end]


def load_whisper(args):
    """Use exactly the production worker's decoder and segment aggregation."""
    from faster_whisper import WhisperModel
    from nexa_ml.whisper_slot import TranscribeOptions, transcribe_blocking

    name = "whisper-v3-turbo" if args.engine == "turbo" else "whisper-large-v3"
    model = WhisperModel(
        str(args.assets / "models" / name),
        device=args.device,
        device_index=0,
        compute_type=args.precision,
        cpu_threads=args.cpu_threads,
        local_files_only=True,
    )
    opts = TranscribeOptions(
        language="es",
        beam_size=args.beam,
        vad_filter=args.vad,
        initial_prompt=args.prompt,
        hotwords=HINTS if args.hints else args.vocabulary,
    )
    return lambda pcm: asdict(transcribe_blocking(model, pcm, opts, name))


def load_nemotron(args):
    """Stream in 80 ms increments, including an explicit end-of-input."""
    import numpy as np
    import sherpa_onnx as sherpa

    path = (
        args.assets
        / "candidates"
        / f"sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-{args.chunk}ms-int8-2026-06-11"
    )
    recognizer = sherpa.OnlineRecognizer.from_transducer(
        tokens=str(path / "tokens.txt"),
        encoder=str(path / "encoder.int8.onnx"),
        decoder=str(path / "decoder.int8.onnx"),
        joiner=str(path / "joiner.int8.onnx"),
        feature_dim=128,
        model_type="nemo_transducer",
        num_threads=2,
    )

    def read(pcm):
        stream = recognizer.create_stream()
        stream.set_option("language", "es-ES")
        first = None
        for offset in range(0, len(pcm), 1280):
            part = pcm[offset : offset + 1280]
            stream.accept_waveform(HZ, part)
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
            if first is None and recognizer.get_result(stream).strip():
                first = (offset + len(part)) // 16
        # Flush the transducer's final right context, not part of the measured input.
        stream.accept_waveform(HZ, np.zeros(16 * args.chunk, dtype="float32"))
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return {
            "text": recognizer.get_result(stream).strip(),
            "first_partial_audio_ms": first,
        }

    return read


def load_qwen3(args):
    """Greedy multilingual offline decoder, without house-specific prompts."""
    import sherpa_onnx as sherpa

    path = args.assets / "candidates" / "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
    recognizer = sherpa.OfflineRecognizer.from_qwen3_asr(
        conv_frontend=str(path / "conv_frontend.onnx"),
        encoder=str(path / "encoder.int8.onnx"),
        decoder=str(path / "decoder.int8.onnx"),
        tokenizer=str(path / "tokenizer"),
        num_threads=args.cpu_threads,
        max_new_tokens=64,
        seed=42,
    )

    def read(pcm):
        stream = recognizer.create_stream()
        stream.accept_waveform(HZ, pcm)
        recognizer.decode_stream(stream)
        return {"text": stream.result.text.strip(), "model_id": path.name}

    return read


def load_cpp(args):
    """Time a resident whisper.cpp CPU model, including result copying."""
    import ctypes as c
    import weakref

    import numpy as np

    path = args.assets / "candidates" / "ggml-large-v3-turbo-q5_0.bin"
    api = c.CDLL(str(args.bridge.resolve(strict=True)))
    api.lab_open.argtypes = [c.c_char_p]
    api.lab_open.restype = c.c_void_p
    api.lab_decode.argtypes = [
        c.c_void_p,
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),
        c.c_int,
        c.c_int,
        c.c_char_p,
        c.c_size_t,
    ]
    api.lab_decode.restype = c.c_int
    api.lab_free.argtypes = [c.c_void_p]
    api.lab_free.restype = None
    ctx = api.lab_open(os.fsencode(path))
    if not ctx:
        raise ValueError("unable to load whisper.cpp weights")

    def read(pcm):
        result = c.create_string_buffer(8192)
        if api.lab_decode(ctx, pcm, len(pcm), args.cpu_threads, result, len(result)):
            raise ValueError("whisper.cpp decoding failed")
        return {"text": result.value.decode().strip(), "model_id": path.stem}

    weakref.finalize(read, api.lab_free, ctx)
    return read


def load_vosk(args):
    """Compare open speech against an explicit grammar including unknown words."""
    import numpy as np
    import vosk

    vosk.SetLogLevel(-1)
    model = vosk.Model(str(args.assets / "candidates" / "vosk-model-small-es-0.42"))
    vocab = [
        "[unk]",
        "nexa",
        "prende",
        "apaga",
        "enciende",
        "pone",
        "luz",
        "luces",
        "escritorio",
        "cocina",
        "living",
        "amarilla",
        "hora",
        "el",
        "la",
        "de",
        "del",
        "cómo",
        "qué",
        "es",
        "no",
        "está",
        "aire",
        "escena",
        "por",
        "ciento",
    ]
    extra = (
        [json.dumps(vocab, ensure_ascii=False)] if args.engine == "vosk-grammar" else []
    )

    def read(pcm):
        decoder = vosk.KaldiRecognizer(model, HZ, *extra)
        text = []
        for offset in range(0, len(pcm), 1280):
            part = pcm[offset : offset + 1280]
            if decoder.AcceptWaveform(
                (np.clip(part, -1, 0.99996) * 32768).astype("<i2").tobytes()
            ):
                text.append(json.loads(decoder.Result())["text"])
        text.append(json.loads(decoder.FinalResult())["text"])
        return {"text": " ".join(text).strip()}

    return read


def gpu_mib() -> int | None:
    """Read only this process' allocation. Idle device memory includes other services."""
    try:
        data = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            timeout=3,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return sum(
            int(m)
            for line in data.splitlines()
            for pid, m in [line.split(",")]
            if int(pid) == os.getpid()
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def run(args) -> None:
    """Emit ASR results, exact model options and resource measurements."""
    import numpy as np
    import psutil

    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("keep experimental results outside Git")
    whisper = args.engine in ("turbo", "large")
    gpu = whisper and args.device == "cuda"
    if not whisper and any(
        [
            args.vad,
            args.prompt,
            args.hints,
            args.vocabulary,
            args.reread,
            args.beam != 5,
        ]
    ):
        raise ValueError("these arguments only apply to Whisper")
    if args.reread and (args.pad or args.vad or not args.capture):
        raise ValueError(
            "live reread requires native crops without VAD or symmetric padding"
        )
    if args.frozen and (not args.capture or args.pad or args.reread or args.vad):
        raise ValueError("frozen comparison requires one unmodified native crop")
    if gpu and os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("limit this process to GPU 0 explicitly")
    proc = psutil.Process()
    sources = ["numpy", "soundfile", "psutil"]
    if whisper:
        sources += ["faster-whisper", "ctranslate2"]
    elif args.engine in ("nemotron", "qwen3"):
        sources.append("sherpa-onnx")
    elif args.engine.startswith("vosk"):
        sources.append("vosk")
    metadata = {
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "runner": digest(Path(__file__)),
        "manifest": digest(args.bank / "manifest.jsonl"),
        "capture": digest(args.capture) if args.capture else None,
        "packages": {s: version(s) for s in sources},
        "options": {
            k: v
            for k, v in vars(args).items()
            if not isinstance(v, Path) and v is not None
        },
        "mode": "frozen"
        if args.frozen
        else "native"
        if args.capture
        else "known_boundaries",
        "device": args.device if whisper else "cpu",
    }
    if not whisper:
        for key in ("beam", "device", "precision", "vad", "hints"):
            metadata["options"].pop(key, None)
    if args.engine not in ("whisper.cpp", "qwen3", "turbo", "large"):
        metadata["options"].pop("cpu_threads")
    if args.engine != "nemotron":
        metadata["options"].pop("chunk")
    if args.engine == "whisper.cpp":
        if not args.bridge:
            raise ValueError("--bridge must point to a local build of whisper_bridge.c")
        metadata["bridge_sha256"] = digest(args.bridge)
        metadata["model_sha256"] = digest(
            args.assets / "candidates" / "ggml-large-v3-turbo-q5_0.bin"
        )
    started = time.perf_counter()
    decoder = {
        "turbo": load_whisper,
        "large": load_whisper,
        "nemotron": load_nemotron,
        "qwen3": load_qwen3,
        "whisper.cpp": load_cpp,
        "vosk": load_vosk,
        "vosk-grammar": load_vosk,
    }[args.engine](args)
    metadata["load_ms"] = round(1000 * (time.perf_counter() - started))
    peak = 0
    peak_gpu = None
    count = 0
    with args.output.open("x", encoding="utf-8") as out:
        for row, index, view, pcm in bank(args.bank, args.capture):
            if args.pad:
                pcm = np.pad(pcm, 16 * args.pad)
            # Frozen ASR evidence carries crop coordinates instead of wake scores.
            details = (
                dict(
                    start=view["start"],
                    end=view["end"],
                    pcm_f32le_sha256=pcm_digest(pcm),
                )
                if args.frozen
                else {k: v for k, v in view.items() if k not in ("start", "end")}
            )
            before = time.perf_counter()
            cpu = time.process_time()
            read = decoder(pcm)
            cpu_ms = round((time.process_time() - cpu) * 1000, 2)
            elapsed = round((time.perf_counter() - before) * 1000, 2)
            peak = max(peak, proc.memory_info().rss)
            if gpu and count % 10 == 0:
                allocated = gpu_mib()
                if allocated is not None:
                    peak_gpu = max(peak_gpu or 0, allocated)
            result = {
                "schema": row["schema"],
                "id": row["id"],
                "clip": index,
                "sha256": row["sha256"],
                "samples": view["end"] - view["start"],
                "latency_ms": elapsed,
                "cpu_ms": cpu_ms,
                "reads": [read],
                **details,
            }
            if args.reread:
                # The brain requests this only on specific queries. Never
                # substitute the first hypothesis or an oracle on disagreement.
                started = time.perf_counter()
                reread = decoder(np.pad(pcm, (16 * args.reread, 0)))
                result["reread_ms"] = round(1000 * (time.perf_counter() - started), 2)
                result["reads"].append(reread)
                result["reread_padding_ms"] = args.reread
                peak = max(peak, proc.memory_info().rss)
            out.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()
            count += 1
    metadata.update(
        rows=count,
        rss_sample_max_mib=round(peak / 1048576),
        gpu_sample_max_mib=peak_gpu,
    )
    with args.output.with_suffix(".meta.json").open("x", encoding="utf8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2, sort_keys=True)
    sys.stdout.write(json.dumps(metadata) + "\n")


def main() -> None:
    """Benchmark a single fixed configuration in a fresh process."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--engine", required=True, choices=ENGINES)
    p.add_argument("--bridge", type=Path)
    p.add_argument("--capture", type=Path)
    p.add_argument("--frozen", action="store_true", default=None)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument(
        "--precision",
        default="float16",
        choices=["float16", "float32", "int8_float16", "int8"],
    )
    p.add_argument("--beam", type=int, choices=[1, 3, 5], default=5)
    p.add_argument("--chunk", type=int, choices=[80, 160, 560, 1120], default=160)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--hints", action="store_true")
    group.add_argument("--vocabulary")
    p.add_argument("--cpu-threads", type=int, choices=[1, 2, 4], default=2)
    p.add_argument("--reread", type=int, choices=[160, 320])
    p.add_argument("--prompt")
    p.add_argument("--pad", type=int, choices=[0, 160, 250, 320], default=0)
    p.add_argument("--vad", action="store_true")
    os.umask(0o077)
    run(p.parse_args())


if __name__ == "__main__":
    main()

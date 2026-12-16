"""Freeze the DT1 inventory and isolate the only changed keyword in the worker."""

import hashlib
import inspect
import math
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import contrast_names as plain
import experiment as exp
import nbest
import phase_repeat as phase
import phase_repeat_inputs as inventory
import rate_views as rate
from experiment import require
from nbest import fingerprint

REGISTRATION = "e259d74200a62143ddb1e8b8a6595211cdb976a1"
PLAN = "babdbb03b167d30f05cc3adea03a5e9ae3e6b34c3d8b3fae3f646289647cefa5"
READERS = "c90aa5999e4e5c74874e9c872b523e0b58a205ace408f725866d6fa005a9846b"
BLOCKS = {"tune": ("tune",), "validation": ("guard", "holdout", "controls")}
ARMS = ("A", "B")
WORKER = dict(
    language="es",
    beam_size=5,
    best_of=1,
    temperature=0.0,
    compression_ratio_threshold=2.0,
    log_prob_threshold=-3.0,
    repetition_penalty=1.05,
    no_repeat_ngram_size=4,
    initial_prompt=None,
    condition_on_previous_text=False,
    vad_filter=False,
)


def repeats(split: str) -> list[int]:
    """Select indices independent of arrival time, text, labels and model output."""
    n = inventory.COUNTS[split]

    def rank(i):
        return hashlib.sha256(f"DT1/{split}/{i}".encode("ascii")).digest(), i

    return sorted(
        i
        for parity in range(2)
        for i in sorted(range(parity, n, 2), key=rank)[: math.ceil(n / 10)]
    )


def order(i: int, repeated: list[int]) -> list[str]:
    primary = list(reversed(ARMS)) if i % 2 else list(ARMS)
    return primary + ([k + "2" for k in reversed(primary)] if i in repeated else [])


def source() -> dict:
    src = inventory.source()
    runners = src["runners"]
    for name in ("word_gap_score.py", "word_gap_signal.py"):
        runners["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    inherited = {k: v for k, v in runners.items() if k.endswith(".py")}
    require(fingerprint(inherited) == READERS, "readers_changed")
    for name in (
        "DECODER_TIME.md",
        "decoder_time.py",
        "decoder_time_inputs.py",
        "decoder_time_rows.py",
        "decoder_time_score.py",
    ):
        runners["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    plan = (
        (exp.LAB / "DECODER_TIME.md")
        .read_bytes()
        .partition("\n## Ejecución reproducible".encode())[0]
    )
    require(hashlib.sha256(plan).hexdigest() == PLAN, "protocol_changed")
    return src


def names(split: str) -> tuple[str, str]:
    require(split in inventory.COUNTS, "unknown_bank")
    return (
        ("ctc-controls", "rc24cn-plain")
        if split == "controls"
        else (split, "h90-native-" + split)
    )


def paths(root: Path, output: Path) -> tuple[Path, Path]:
    """Only inspect the requested block later. Never place a result inside a bank."""
    require(not root.is_symlink() and not output.is_symlink(), "symlink")
    root, output = exp.outside(root), exp.outside(output)
    protected = {"assets", "blind", *(n for s in inventory.COUNTS for n in names(s))}
    require(
        root.is_dir()
        and not root.is_relative_to(output)
        and not any(output.is_relative_to(root / p) for p in protected),
        "overlap",
    )
    return root, output


def catalog(root: Path, block: str, progress: dict) -> tuple:
    """Resolve only registered relative paths. Validate the block before loading ASR."""
    progress["stage"] = "sources"
    src = source()
    require(block in BLOCKS and not (root / "assets").is_symlink(), "bad_block")
    opts = plain.decoder_options(exp.outside(root / "assets"), "plain")
    settings = {k: v for k, v in vars(opts).items() if k != "assets"}
    packages = {
        k: rate.version(k) for k in (*nbest.PINS, "numpy", "psutil", "soundfile")
    }
    require(all(packages[k] == v for k, v in nbest.PINS.items()), "package_mismatch")
    refs = {}
    for split in BLOCKS[block]:
        progress["stage"] = "reference_" + split
        bank, directory = (root / n for n in names(split))
        require(not directory.is_symlink(), "unexpected_archive")
        params = (bank, directory / "run.json", inventory.PINS[split])
        ref = inventory.reference(split, params, src, settings)
        require(
            len(ref[1]) == inventory.COUNTS[split] == ref[2]["rows"]
            and fingerprint(ref[1]) == ref[2]["inputs_sha256"],
            "mispaired_reference",
        )
        refs[split] = ref
    progress["stage"] = "weights"
    files = exp.artifact_files(opts, {})
    for path in files.values():
        require(exp.outside(path).is_file(), "missing_weights")
    stamps = exp.stamps(files)
    weights = exp.fingerprint(files)
    require(
        all(weights == {nbest.MODEL: r[2]["model"]} for r in refs.values())
        and stamps == exp.stamps(files),
        "wrong_weights",
    )
    shared = dict(
        registration=REGISTRATION,
        plan_sha256=PLAN,
        source=src,
        run_sha256=inventory.PINS,
        model=weights,
        settings=settings,
        worker_kwargs=WORKER,
        effective_without_timestamps={"A": False, "B": True},
        warmup_zeros=phase.WARMUP,
        hz=16000,
        runtime=dict(
            python=platform.python_version(),
            system=platform.system(),
            arch=platform.machine(),
            packages=packages,
        ),
    )
    protocol = dict(
        shared=shared,
        block=block,
        order=list(refs),
        references={s: r[2] for s, r in refs.items()},
        repeats={s: repeats(s) for s in refs},
    )
    return refs, opts, protocol, stamps


def decoders(model, slot) -> dict:
    """One ordinary worker call per read. No mutation of the worker or ASR instance."""
    parameter = inspect.signature(model.transcribe).parameters["without_timestamps"]
    require(
        parameter.default is False
        and model.model.device == "cuda"
        and model.model.compute_type == "float16"
        and model.model.is_multilingual,
        "unexpected_runtime",
    )
    options = slot.TranscribeOptions(
        language="es", beam_size=5, vad_filter=False, initial_prompt=None, hotwords=None
    )

    def condition(without):
        def decode(pcm):
            called = False

            def transcribe(audio, **kwargs):
                nonlocal called
                require(
                    not called
                    and audio is pcm
                    and fingerprint(kwargs) == fingerprint(WORKER),
                    "worker_options",
                )
                called = True
                if without:
                    kwargs["without_timestamps"] = True
                segments, info = model.transcribe(audio, **kwargs)
                require(
                    info.language == "es"
                    and info.transcription_options.without_timestamps is without,
                    "decoder_options",
                )
                return segments, info

            proxy = SimpleNamespace(transcribe=transcribe)
            result = slot.transcribe_blocking(proxy, pcm, options, nbest.MODEL)
            require(called, "missing_transcription")
            return asdict(result)

        return decode

    return {"A": condition(False), "B": condition(True)}


def load(opts) -> dict:
    from faster_whisper import WhisperModel

    sys.path.insert(0, str(exp.ROOT / "workers/nexa-ml/src"))
    try:
        from nexa_ml import whisper_slot
    finally:
        sys.path.pop(0)
    require(Path(whisper_slot.__file__).resolve() == exp.ROOT / nbest.WORKER, "worker")
    model = WhisperModel(
        str(opts.assets / "models" / nbest.MODEL),
        device=opts.device,
        device_index=0,
        compute_type=opts.precision,
        cpu_threads=opts.cpu_threads,
        local_files_only=True,
    )
    return decoders(model, whisper_slot)

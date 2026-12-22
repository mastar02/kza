"""CR195-C. Offline CPU reads of unique synthetic CR192 cuts.

The caller seals the model files, package versions and input inventory.
CUDA_VISIBLE_DEVICES must be empty. The WT102 row contains the slot's three
scores, text and clocks, with no claim about EOS or authorization.
"""

from dataclasses import asdict
import inspect
import os
from pathlib import Path
import time
from types import SimpleNamespace

import ct2_reads as reads
import experiment as exp
from experiment import Invalid, require
import factor_reads as factor
import nbest


def _cpu(compute):
    require(
        type(compute) is str and compute in ("int8_float32", "float32"),
        "cr195_compute",
    )
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "cr195_device")


def _context(*, loading):
    # _worker resolves nexa_ml from this checkout without loading a model.
    slot = factor._worker()
    from nexa_ml import offline

    require(
        Path(offline.__file__).resolve()
        == (exp.ROOT / nbest.WORKER).with_name("offline.py"),
        "cr195_worker",
    )
    if loading:
        offline.enforce_offline_env()
    offline.assert_offline_effective()
    return offline, slot


def _engine(model, compute, offline):
    _cpu(compute)
    offline.assert_offline_effective()
    engine = model.model
    index = engine.device_index
    require(
        engine.device == "cpu"
        and engine.compute_type == compute
        and engine.is_multilingual is True
        and type(index) is list
        and index == [0]
        and type(index[0]) is int,
        "cr195_engine",
    )
    return engine


def _directory(directory):
    require(
        isinstance(directory, Path)
        and directory.is_absolute()
        and directory.resolve(strict=True) == directory
        and directory.is_dir(),
        "cr195_path",
    )
    info = directory.stat()
    return info.st_dev, info.st_ino


def open_model(directory: Path, compute: str, *, threads: int = 1):
    """Force KZA offline settings before importing the optional model package."""
    _cpu(compute)
    require(type(threads) is int and threads in (1, 2, 4, 8), "cr195_threads")
    try:
        identity = _directory(directory)
        offline, _ = _context(loading=True)
        offline.reject_remote_source(str(directory))
        import faster_whisper as fw

        offline.assert_offline_effective()
        require(
            exp.digest(Path(fw.__file__).parent / "assets/silero_vad_v6.onnx")
            == factor.VAD,
            "cr195_vad",
        )
        _cpu(compute)
        offline.assert_offline_effective()
        model = fw.WhisperModel(
            str(directory),
            device="cpu",
            device_index=0,
            compute_type=compute,
            cpu_threads=threads,
            num_workers=1,
            local_files_only=True,
        )
        _engine(model, compute, offline)
        require(_directory(directory) == identity, "cr195_directory_changed")
        return model
    except Exception:
        pass
    # Leave the handler before raising so the backend error is not retained.
    raise Invalid("cr195_open") from None


def _decoder(model, slot):
    # DT1 decoders() requires CUDA FP16. Keep its A checks against the real
    # CPU engine and pinned kwargs without changing DT1 or faking the device.
    method = model.transcribe
    require(
        inspect.ismethod(method)
        and method.__self__ is model
        and nbest.fingerprint(reads.dt.WORKER) == reads._WORKER
        and inspect.signature(method).parameters["without_timestamps"].default is False,
        "cr195_recipe",
    )
    opts = factor._options(slot, "000")

    def bound():
        current = model.transcribe
        return (
            inspect.ismethod(current)
            and current.__self__ is model
            and current.__func__ is method.__func__
        )

    def decode(x):
        attempts = 0
        complete = False
        has_text = False

        def checked_segments(segments):
            # The backend decodes lazily. Even if the worker recovers from
            # malformed output, only a valid, exhausted stream counts.
            nonlocal complete, has_text
            for segment in segments:
                slot._segment_scores(segment)
                stripped = segment.text.strip()
                require(isinstance(stripped, str), "cr195_segment")
                has_text |= bool(stripped)
                yield segment
            complete = True

        def transcribe(audio, **kwargs):
            require(
                bound() and audio is x and nbest.fingerprint(kwargs) == reads._WORKER,
                "cr195_options",
            )
            segments, info = method(audio, **kwargs)
            require(
                info.language == "es"
                and info.transcription_options.without_timestamps is False,
                "cr195_result",
            )
            return checked_segments(segments), info

        def counted(*args, **kwargs):
            # Count before argument binding, including attempts that fail.
            nonlocal attempts
            attempts += 1
            require(attempts == 1, "cr195_call")
            return transcribe(*args, **kwargs)

        proxy = SimpleNamespace(transcribe=counted)
        start = time.perf_counter_ns()
        cpu = time.process_time_ns()
        result = slot.transcribe_blocking(proxy, x, opts, nbest.MODEL)
        used = time.process_time_ns() - cpu
        wall = time.perf_counter_ns() - start
        require(
            attempts == 1
            and complete
            and bool(result.text) == has_text
            and result.model_id == nbest.MODEL
            and bound(),
            "cr195_call",
        )
        return dict(
            text=result.text,
            **reads._scores(asdict(result)),
            worker_ms=result.latency_ms,
            wall_ns=wall,
            cpu_ns=used,
        )

    return decode


def read(model, pcm, order, compute):
    """One ordinary command call per planned key, or no result on failure."""
    _cpu(compute)
    plan = reads._plan(pcm, order)
    try:
        offline, slot = _context(loading=False)
        engine = _engine(model, compute, offline)
        decode = _decoder(model, slot)

        def unchanged(key, x):
            require(
                pcm.get(key) is x and _engine(model, compute, offline) is engine,
                "cr195_changed",
            )
            reads._signal(key, x)

        rows = []
        for key, x in plan:
            unchanged(key, x)
            row = dict(key=key, samples=x.size, **decode(x))
            unchanged(key, x)
            reads._check(row, key, x)
            rows.append(row)
        require(all(pcm.get(k) is x for k, x in plan), "cr195_changed")
        return reads.validate(rows, pcm, order)
    except Exception:
        pass
    # A lazy backend may even throw Invalid with arbitrary payload.
    raise Invalid("cr195_read") from None

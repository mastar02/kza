"""HP1035. One synthetic Parakeet batch, with WE4's exact CPU input geometry.

The caller binds each position to its source and profile. The native timer covers
transcription only. Keep empty replies and all positive timings, including late ones.
"""

import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

import endpoint_reads as ep
import experiment as exp
from experiment import Invalid, require
from fresh_bank import to_wave
from hybrid_run import encode, sha
import profile_stage as stage
import tdt_engine as tdt
import transfer_router as runner
from wake_quiet_reads import VERIFIER

_JOB = re.compile(r"(tune|guard|holdout)-hp([0-9]{4})-[012]")
_PAD = 5120
_TEST = "synthetic_parakeet"


def _wave(pcm):
    require(
        type(pcm) is np.ndarray
        and pcm.dtype == np.dtype("<f4")
        and pcm.ndim == 1
        and pcm.flags.c_contiguous
        and not pcm.flags.writeable
        and 1 <= pcm.size <= 112000
        and pcm.size % 1280 == 0
        and np.isfinite(pcm).all()
        and pcm.min() >= -1
        and pcm.max() < 1,
        "hp1035_pcm",
    )
    padded = np.pad(pcm, _PAD)
    units = (padded * 32768).astype("<i2")
    # Match hound's S16 -> f32 exactly, including the sign bit of zero.
    decoded = units.astype("<f4") / 32768
    require(decoded.tobytes() == padded.tobytes(), "hp1035_s16")
    return to_wave(units.tobytes()), len(decoded), sha(decoded)


def _inputs(jobs, publish=None):
    """Build both hashes in memory. Only the optional scratch holds all WAVs."""
    require(type(jobs) is tuple and 1 <= len(jobs) <= 936, "hp1035_batch")
    manifest, bounds, expected = [], [], {}
    for job in jobs:
        require(type(job) is tuple and len(job) == 2, "hp1035_job")
        key, pcm = job
        match = _JOB.fullmatch(key) if type(key) is str else None
        require(match and int(match[2]) <= 1203 and key not in expected, "hp1035_id")
        wav, n, digest = _wave(pcm)
        identity = dict(id=key, sha256=sha(wav))
        case = dict(**identity, schema="nexa-synthetic-v1", samples=n)
        clip = dict(start=0, end=n)
        expected[key] = dict(**case, **clip, clip=0, pcm_f32le_sha256=digest)
        if publish is not None:
            publish(key + ".wav", wav)
            manifest.append(encode(dict(**case, split=match[1])))
            bounds.append(encode(dict(**identity, clips=[clip])))
    if publish is not None:
        publish("manifest.jsonl", b"".join(manifest))
        publish("bounds.jsonl", b"".join(bounds))
    return expected


def _read(raw, expected):
    require(
        type(raw) is bytes
        and len(raw) <= stage.LIMIT
        and raw.endswith(b"\n")
        and b"\r" not in raw
        and raw.count(b"\n") == len(expected),
        "hp1035_jsonl",
    )
    result = {}
    for key, line in zip(expected, raw[:-1].split(b"\n"), strict=True):
        row = stage.record(line, "hp1035_jsonl")
        delay = row.pop("latency_ms", None)
        reads = row.pop("reads", None)
        require(
            row.keys() == expected[key].keys()
            and all(
                type(row[k]) is type(v) and row[k] == v
                for k, v in expected[key].items()
            )
            and type(delay) in (int, float)
            and 0 < delay <= sys.float_info.max
            and type(reads) is list
            and len(reads) == 1
            and type(reads[0]) is dict
            and set(reads[0]) == {"text"}
            and type(reads[0]["text"]) is str,
            "hp1035_row",
        )
        text = reads[0]["text"]
        try:
            text.encode("utf-8")
        except UnicodeError:
            raise Invalid("hp1035_text") from None
        result[key] = text, delay
    return result


def verify(raw: bytes, jobs: tuple) -> dict:
    """Check the native batch shape and order. This does not attest its acquisition."""
    return _read(raw, _inputs(jobs))


def _assets(root, binary, *, launching=False):
    pins = {
        binary: VERIFIER,
        root / "assets/lib/libonnxruntime.so": ep.ORT,
        **{tdt.directory(root) / k: v for k, v in tdt.FILES.items()},
    }
    paths = {p: p for p in pins}
    try:
        require(
            len(pins) == 2 + len(tdt.FILES)
            and all(
                p.is_absolute() and ".." not in p.parts and not p.is_symlink()
                for p in pins
            )
            and all(p.resolve(strict=True) == p and p.is_file() for p in pins),
            "hp1035_paths",
        )
        runner._stamp(binary)
        stamps = exp.stamps(paths)
        # The two native components must still match immediately before use.
        # Hash all assets both before staging and before accepting a result.
        check = (binary, root / "assets/lib/libonnxruntime.so") if launching else pins
        require(
            all(exp.digest(p) == pins[p] for p in check)
            and exp.stamps(paths) == stamps,
            "hp1035_assets",
        )
        return stamps
    except (FileNotFoundError, NotADirectoryError):
        reason = "hp1035_assets_missing"
    except (OSError, RuntimeError):
        reason = "hp1035_assets_io"
    raise Invalid(reason)


def _invoke(root, binary, folder, out):
    proc = subprocess.run(
        [str(binary), "--exact", "--ignored", _TEST, "--test-threads=1"],
        cwd=folder,
        env={
            "NEXA_LAB_ASR": str(out),
            "NEXA_LAB_CAPTURE": str(folder / "bounds.jsonl"),
            "NEXA_LAB_BANK": str(folder),
            "NEXA_LAB_MODELS": str(root / "assets/models"),
            "ORT_DYLIB_PATH": str(root / "assets/lib/libonnxruntime.so"),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "",
        },
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=2600,
        umask=0o077,
        start_new_session=True,
    )
    summaries = [s for s in proc.stdout.splitlines() if s.startswith(b"test result:")]
    require(
        proc.returncode == 0
        and len(summaries) == 1
        and runner._SUMMARY.fullmatch(summaries[0]),
        "hp1035_process",
    )


def _batch(root, binary, jobs, expected, assets, base, scratch):
    folder, node = scratch
    files = {}
    out = folder / "reading.jsonl"

    def publish(name, body):
        path = folder / name
        files[path] = sha(body)
        stage.publish(path, body)

    def check(done):
        require(
            os.path.samestat(base, stage.private(root, folder=True))
            and os.path.samestat(node, stage.private(folder, folder=True))
            and set(folder.iterdir()) == set(files) | ({out} if done else set()),
            "hp1035_changed",
        )
        for path, pin in files.items():
            stage.locked(path, pin)
        return exp.stamps({p: p for p in files})

    reason = "hp1035_stage"
    try:
        require(_inputs(jobs, publish) == expected, "hp1035_changed")
        before = check(False)
        require(_assets(root, binary, launching=True) == assets, "hp1035_changed")
        reason = "hp1035_launch"
        _invoke(root, binary, folder, out)
        reason = "hp1035_read"
        require(
            check(True) == before and _assets(root, binary) == assets,
            "hp1035_changed",
        )
        raw = stage.locked(out)
        _read(raw, expected)
        require(_inputs(jobs) == expected, "hp1035_changed")
        return raw
    except subprocess.TimeoutExpired:
        reason = "hp1035_timeout"
    except (OSError, RuntimeError, subprocess.SubprocessError):
        pass
    raise Invalid(reason)


def run(root: Path, binary: Path, jobs: tuple) -> bytes:
    """Validate the whole batch before staging. A cleanup error vetoes any result."""
    require(isinstance(root, Path) and isinstance(binary, Path), "hp1035_paths")
    reason = "hp1035_root"
    stop = None
    try:
        base = stage.private(root, folder=True)
        expected = _inputs(jobs)
        assets = _assets(root, binary)
        reason = "hp1035_scratch"
        with stage.ks._directory(root) as parent:
            require(os.path.samestat(base, os.fstat(parent)), "hp1035_root")
            with stage._scratch(root, parent) as scratch:
                # _batch translates its own I/O failures before unwinding.
                reason = "hp1035_cleanup"
                try:
                    return _batch(root, binary, jobs, expected, assets, base, scratch)
                except (KeyboardInterrupt, SystemExit) as interrupted:
                    # I/O during teardown must not turn a stop into a retriable job.
                    stop = interrupted
                    raise
    except (OSError, RuntimeError):
        pass
    if stop is not None:
        stop.add_note("hp1035_cleanup")
        raise stop from None
    raise Invalid(reason)

"""Comparar Large y Turbo con Parakeet o verificar en CPU un informe fijado."""

import json
import math
import os
import resource
import signal
import sys
import tempfile
from argparse import Namespace
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import contrast_names as plain
import experiment as exp
import large_pair_inputs as inputs
import large_pair_score as score
import phase_repeat as phase
import phase_repeat_inputs as inventory
import recognize
import signal_views
import word_gap
from experiment import require
from nbest import fingerprint
from word_gap_signal import timed

SCHEMA = "nexa-synthetic-large-pair-v1"
HEADER = dict(
    schema=SCHEMA,
    scope="synthetic_recognition_only",
    actions_measured=False,
    production_authorized_by_report=False,
)


def _positive(x: object) -> bool:
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _read(read: dict) -> None:
    scores = ("avg_logprob", "compression_ratio", "no_speech_prob")
    require(
        read.keys() == {*scores, "text", "model_id", "latency_ms"}
        and isinstance(read["text"], str)
        and read["model_id"] == inputs.MODEL
        and type(read["latency_ms"]) is int
        and read["latency_ms"] >= 0
        and all(
            type(read[k]) in (int, float)
            and math.isfinite(read[k])
            and abs(read[k]) <= 3.4028235e38
            for k in scores
        )
        and 0 <= read["no_speech_prob"] <= 1,
        "invalid_candidate",
    )


def _infer(decode: Callable, pcm) -> dict:
    digest = recognize.pcm_digest(pcm)
    read, latency, cpu = timed(decode, pcm)
    require(recognize.pcm_digest(pcm) == digest, "decoder_changed_pcm")
    _read(read)
    return dict(read=read, latency_ms=latency, cpu_ms=cpu)


def _load(options: Namespace) -> tuple:
    import numpy as np

    decode, load_ms, _ = timed(plain.decoder, options)
    warmup = [_infer(decode, np.zeros(n, dtype=np.float32)) for n in phase.WARMUP]
    return decode, load_ms, sum(r["latency_ms"] for r in warmup)


def _entries(reference: tuple, native: list):
    entries, expected, _, cases = reference
    for i, ((item, pcm), ref, shadow) in enumerate(
        zip(entries(), expected, native, strict=True)
    ):
        signal_views.pcm_units(pcm)
        require(
            fingerprint(item) == fingerprint(ref)
            and item["samples"] == len(pcm)
            and item["pcm_f32le_sha256"] == recognize.pcm_digest(pcm)
            and (cases is None) == (shadow is None),
            "changed_input",
        )
        label = cases[item["id"]]["expected"] if cases is not None else None
        yield i, item, shadow, label, pcm


def _row(split: str, pin: str, entry: tuple, large: dict, gpu: int | None) -> dict:
    i, item, shadow, label, _ = entry
    _read(large["read"])
    require(
        large.keys() == {"latency_ms", "cpu_ms", "read"}
        and all(_positive(large[k]) for k in ("latency_ms", "cpu_ms"))
        and (gpu is None or type(gpu) is int and gpu >= 0 and i % 10 == 0),
        "invalid_timing",
    )
    row = dict(
        schema=SCHEMA,
        split=split,
        index=i,
        protocol_sha256=pin,
        input={k: v for k, v in item.items() if k != "neutral"},
        native=shadow,
        expected=label,
        gpu_sample_mib=gpu,
        views=dict(turbo=item["neutral"], large=large),
    )
    row["contrast"] = score.contrast(row)
    row["row_sha256"] = fingerprint(row)
    return row


def _write(path: Path, pin: str, ref: tuple, native: list, decode: Callable) -> str:
    with path.open("x", encoding="utf8") as out:
        for entry in _entries(ref, native):
            i = entry[0]
            candidate = _infer(decode, entry[-1])
            gpu = recognize.gpu_mib() if i % 10 == 0 else None
            row = _row(path.stem, pin, entry, candidate, gpu)
            out.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(path.stem, i + 1, len(native), flush=True)
    return exp.digest(path)


def replay(path: Path, digest: str, pin: str, ref: tuple, native: list) -> dict:
    """Reconstruct all fields except measurements from the original pinned inputs."""
    require(
        not path.is_symlink()
        and exp.outside(path).is_file()
        and exp.digest(path) == digest,
        "wrong_results",
    )
    rows = []
    samples = []
    with path.open(encoding="utf8") as stream:
        for line, entry in zip(stream, _entries(ref, native), strict=True):
            saved = inventory.parse(line)
            gpu = saved["gpu_sample_mib"]
            row = _row(path.stem, pin, entry, saved["views"]["large"], gpu)
            require(fingerprint(row) == fingerprint(saved), "changed_row")
            if gpu is not None:
                samples.append(gpu)
            rows.append(row)
    require(
        len(rows) == inventory.COUNTS[path.stem] and exp.digest(path) == digest,
        "wrong_split",
    )
    return dict(
        views_sha256=digest,
        gpu_sample_max_mib=max(samples, default=None),
        **score.summarize(rows, ref[3]),
    )


def execute(args: Namespace, work: Path, progress: dict, saved: dict | None) -> dict:
    """Run the serial candidate or recheck an existing result with no decoder."""
    refs, native, options, protocol, stamps = inputs.catalog(args, progress)
    pin = fingerprint(protocol)
    if saved is None:
        progress["stage"] = "large"
        decode, load_ms, warmup_ms = _load(options)
    else:
        require(
            pin == saved["protocol_sha256"] == fingerprint(saved["protocol"]),
            "wrong_protocol",
        )
    splits = {}
    for s, ref in refs.items():
        progress["stage"] = s
        path = work / (s + ".jsonl")
        digest = (
            _write(path, pin, ref, native[s], decode)
            if saved is None
            else saved["splits"][s]["views_sha256"]
        )
        splits[s] = replay(path, digest, pin, ref, native[s])
    _, _, _, final, final_stamps = inputs.catalog(args, progress)
    progress["stage"] = "verification"
    require(
        stamps == final_stamps
        and pin == fingerprint(final) == fingerprint(protocol)
        and all(
            exp.digest(work / (s + ".jsonl")) == r["views_sha256"]
            for s, r in splits.items()
        ),
        "changed_during_run",
    )
    status = score.eligibility(splits)
    if saved is not None:
        require(
            fingerprint(splits) == fingerprint(saved["splits"])
            and fingerprint(status) == fingerprint(saved["eligibility"])
            and all(
                _positive(saved[k]) for k in ("load_ms", "warmup_ms", "peak_rss_mib")
            )
            and exp.digest(work / "run.json") == args.verify,
            "changed_report",
        )
        return dict(
            state="verified",
            rows=sum(s["rows"] for s in splits.values()),
            eligibility=status,
            **HEADER,
        )
    return dict(
        protocol=protocol,
        protocol_sha256=pin,
        load_ms=load_ms,
        warmup_ms=warmup_ms,
        peak_rss_mib=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            2,
        ),
        splits=splits,
        eligibility=status,
    )


def _verify(args: Namespace, progress: dict) -> dict:
    require(not args.output.is_symlink(), "symlink")
    work = exp.outside(args.output)
    saved = inventory.checked(work / "run.json", args.verify)
    require(
        all(saved[k] == v and type(saved[k]) is type(v) for k, v in HEADER.items())
        and saved["state"] == "complete"
        and saved["stage"] == "done"
        and saved["splits"].keys() == inventory.COUNTS.keys(),
        "wrong_report",
    )
    return execute(args, work, progress, saved)


def _produce(args: Namespace, progress: dict) -> None:
    out = inputs.archive.prepare(args)
    reservation = out.lstat()
    start = dict(started_utc=datetime.now(UTC).isoformat(), **HEADER)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".large-pair-") as tmp:
        work = Path(tmp) / "results"
        work.mkdir(mode=0o700)
        try:
            result = execute(args, work, progress, None)
            progress["stage"] = "publication"
            phase.publish(
                work,
                out,
                reservation,
                start
                | result
                | dict(
                    state="complete",
                    stage="done",
                    finished_utc=datetime.now(UTC).isoformat(),
                ),
            )
        except (Exception, KeyboardInterrupt):
            failure = Path(tmp) / "failure"
            failure.mkdir(mode=0o700)
            phase.publish(
                failure, out, reservation, start | progress | dict(state="error")
            )
            raise


def main(argv: list[str] | None = None) -> int:
    """Use GPU 0 only for the measured run. A supplied SHA always implies CPU verification."""
    parser = word_gap.arguments(__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", metavar="RUN_SHA256")
    args = parser.parse_args(argv)
    original, mask = os.environ.copy(), os.umask(0o077)
    progress = {"stage": "environment"}
    try:
        env = exp.environment()
        if args.verify is None:
            require(original.get("CUDA_VISIBLE_DEVICES") == "0", "gpu_0_required")
            env["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ.clear()
        os.environ.update(env)
        if args.verify is None:
            _produce(args, progress)
            print("complete", exp.digest(args.output / "run.json"))
        else:
            print(json.dumps(_verify(args, progress), sort_keys=True))
        return 0
    except (Exception, KeyboardInterrupt):
        print("error", progress["stage"], file=sys.stderr)
        return 2
    finally:
        os.environ.clear()
        os.environ.update(original)
        os.umask(mask)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())

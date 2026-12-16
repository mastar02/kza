"""Medir o verificar el veto CTC en los primeros recortes sintéticos de H90."""

import hashlib
import json
import math
import os
import resource
import signal
import sys
import tempfile
from argparse import Namespace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import experiment as exp
import initial_ctc as ctc
import phase_repeat as phase
import phase_repeat_inputs as inventory
import recognize
import rival_ctc_inputs as inputs
import rival_ctc_paths as paths
import rival_ctc_score as score
import rival_ctc_text as text
from experiment import require
from nbest import fingerprint
from word_gap_signal import timed

SCHEMA = "nexa-synthetic-rival-ctc-v1"
HEADER = dict(
    schema=SCHEMA,
    scope="synthetic_veto_only",
    actions_measured=False,
    production_authorized_by_report=False,
)
TIMES = ("infer_ms", "infer_cpu_ms", "score_ms", "score_cpu_ms")


def _duration(x: object) -> bool:
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _matrix(stream, cache: dict, pcm: np.ndarray, digest: str, engine) -> tuple:
    reused = digest in cache
    elapsed = cpu = None
    if not reused:
        shape = (ctc.steps(len(pcm)), paths.WIDTH)
        if engine is not None:
            matrix, elapsed, cpu = timed(paths.infer, engine, pcm)
            require(recognize.pcm_digest(pcm) == digest, "changed_pcm")
            stream.write(matrix.tobytes())
        else:
            raw = stream.read(shape[0] * shape[1] * 4)
            matrix = np.frombuffer(raw, dtype="<f4").reshape(shape)
        cache[digest] = matrix
    return cache[digest], reused, elapsed, cpu


def _one_split(
    work: Path, split: str, pin: str, reference: tuple, engine, expected: dict | None
) -> dict:
    first, info, cases = reference
    output = work / (split + ".jsonl")
    weights = work / (split + ".f32le")
    checking = expected is not None
    require(checking == (engine is None), "wrong_mode")
    require(not output.is_symlink() and not weights.is_symlink(), "link")
    if checking:
        require(
            exp.digest(output) == expected["rows_sha256"]
            and exp.digest(weights) == expected["logits_sha256"],
            "changed_evidence",
        )
    rows, cache, seen = [], {}, {}
    with (
        weights.open("rb" if checking else "xb") as binary,
        output.open("r" if checking else "x", encoding="utf8") as records,
    ):
        for i, (item, pcm) in enumerate(first()):
            entry = item["input"]
            digest = entry["pcm_f32le_sha256"]
            matrix, reused, ms, cpu = _matrix(binary, cache, pcm, digest, engine)
            turbo = entry["neutral"]["read"]["text"]
            shadow = item["native"]["shadow"] if item["native"] is not None else None
            result, elapsed, cost = timed(text.evaluate, matrix, turbo, shadow)
            same = fingerprint((digest, turbo, shadow))
            observed = fingerprint(result)
            require(
                seen.setdefault(same, observed) == observed, "different_identical_input"
            )
            timing = dict(zip(TIMES, (ms, cpu, elapsed, cost), strict=True))
            if checking:
                saved = inventory.parse(records.readline())
                timing = saved["timing"]
                require(
                    timing.keys() == set(TIMES)
                    and all(
                        value is None
                        if reused and key.startswith("infer")
                        else _duration(value)
                        for key, value in timing.items()
                    ),
                    "wrong_timing",
                )
            row = dict(
                schema=SCHEMA,
                split=split,
                index=i,
                split_sha256=pin,
                **item,
                reused=reused,
                logits_sha256=hashlib.sha256(matrix.tobytes()).hexdigest(),
                timing=timing,
                observation=result,
            )
            row["row_sha256"] = fingerprint(row)
            if checking:
                require(fingerprint(row) == fingerprint(saved), "wrong_row")
            else:
                records.write(
                    json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n"
                )
                if (i + 1) % 50 == 0:
                    print(split, i + 1, flush=True)
            rows.append(row)
        if checking:
            require(not records.read(1) and not binary.read(1), "trailing_bytes")
    require(
        len(rows) == len({r["input"]["id"] for r in rows})
        and len(rows) == info["first_rows"],
        "incomplete_first",
    )
    report = dict(
        split_sha256=pin,
        reference=info,
        rows_sha256=exp.digest(output),
        logits_sha256=exp.digest(weights),
        **score.summarize(rows, cases, info["rows"]),
    )
    if checking:
        require(fingerprint(expected) == fingerprint(report), "wrong_metrics")
    return report


def _seal(path: Path, protocol: str, result: dict, saved: dict | None) -> str:
    frozen = dict(
        schema=SCHEMA, protocol_sha256=protocol, tune_sha256=fingerprint(result)
    )
    if saved is None:
        with path.open("x", encoding="utf8") as stream:
            json.dump(frozen, stream, sort_keys=True, allow_nan=False)
    else:
        prior = inventory.checked(path, saved["freeze_sha256"])
        require(fingerprint(frozen) == fingerprint(prior), "wrong_freeze")
    return exp.digest(path)


def execute(args: Namespace, work: Path, progress: dict, saved: dict | None) -> dict:
    """Close the tuning evidence before reading any validation examples."""
    progress["stage"] = "protocol"
    recipe, files, stamps = inputs.protocol(args)
    pin = fingerprint(recipe)
    engine = None
    if saved is None:
        progress["stage"] = "load_char"
        runtime = {}
        engine, load_ms, _ = timed(ctc.Engine, "char", files, inputs.THREADS, runtime)
        require(runtime["runtime"] == recipe["cpu"], "wrong_runtime")
    else:
        require(
            pin == saved["protocol_sha256"] == fingerprint(saved["protocol"]),
            "wrong_protocol",
        )
    splits, freeze = {}, None
    for split in inputs.ORDER:
        progress["stage"] = split
        require((freeze is None) == (split == "tune"), "missing_seal")
        ref = inputs.reference(args, split, recipe)
        split_pin = fingerprint(
            dict(protocol=pin, bank=split, reference=ref[1], seal=freeze)
        )
        expected = saved["splits"][split] if saved is not None else None
        splits[split] = _one_split(work, split, split_pin, ref, engine, expected)
        if split == "tune":
            freeze = _seal(work / "freeze.json", pin, splits[split], saved)
    progress["stage"] = "verification"
    status = score.eligibility(splits)
    after, _, final = inputs.protocol(args)
    require(
        fingerprint(after) == pin == fingerprint(recipe)
        and stamps == final
        and freeze == exp.digest(work / "freeze.json"),
        "changed_protocol",
    )
    for split, report in splits.items():
        require(
            exp.digest(work / (split + ".jsonl")) == report["rows_sha256"]
            and exp.digest(work / (split + ".f32le")) == report["logits_sha256"]
            and fingerprint(inputs.reference(args, split, recipe)[1])
            == fingerprint(report["reference"]),
            "changed_split",
        )
    if saved is not None:
        require(
            fingerprint(status) == fingerprint(saved["eligibility"])
            and all(_duration(saved[k]) for k in ("load_ms", "peak_rss_mib"))
            and exp.digest(work / "run.json") == args.verify,
            "wrong_report",
        )
        return dict(
            **HEADER,
            state="verified",
            eligibility=status,
            rows=sum(r["measured"] for r in splits.values()),
        )
    return dict(
        protocol=recipe,
        protocol_sha256=pin,
        freeze_sha256=freeze,
        splits=splits,
        eligibility=status,
        load_ms=load_ms,
        peak_rss_mib=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            2,
        ),
    )


def _produce(args: Namespace, progress: dict) -> None:
    output = inventory.prepare(args)
    reservation = output.lstat()
    start = dict(started_utc=datetime.now(UTC).isoformat(), **HEADER)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".rival-ctc-") as tmp:
        work = Path(tmp) / "results"
        work.mkdir(mode=0o700)
        try:
            result = execute(args, work, progress, None)
            progress["stage"] = "publication"
            phase.publish(
                work,
                output,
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
                failure, output, reservation, start | progress | dict(state="error")
            )
            raise


def main(argv: list[str] | None = None) -> int:
    """The verification path never loads an ASR or ONNX session."""
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    for s in inputs.ORDER:
        parser.add_argument(
            "--" + s, nargs=3, required=True, metavar=("BANK", "RUN", "SHA256")
        )
    parser.add_argument("--verify", metavar="RUN_SHA256")
    args = parser.parse_args(argv)
    original, mask = os.environ.copy(), os.umask(0o077)
    progress = {"stage": "input"}
    try:
        env = exp.environment()
        os.environ.clear()
        os.environ.update(env)
        if args.verify is None:
            _produce(args, progress)
            print("complete", exp.digest(args.output / "run.json"))
        else:
            require(not args.output.is_symlink(), "symlink")
            work = exp.outside(args.output)
            saved = inventory.checked(work / "run.json", args.verify)
            require(
                all(
                    saved[k] == v and type(saved[k]) is type(v)
                    for k, v in HEADER.items()
                )
                and saved["state"] == "complete"
                and saved["stage"] == "done"
                and saved["splits"].keys() == inventory.COUNTS.keys(),
                "bad_report",
            )
            print(json.dumps(execute(args, work, progress, saved), sort_keys=True))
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

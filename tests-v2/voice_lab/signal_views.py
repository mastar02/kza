"""Nivel y pasaaltos fijos sobre recortes sintéticos verificados de Turbo."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import platform
import resource
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import contrast_names as plain
import experiment as exp
import measure
import name_controls as controls
import nbest
import rate_views as rate
import recognize
from experiment import Invalid, require

SCHEMA = "nexa-synthetic-signal-views-v1"
PROFILES = ("peak", "hp100")
VIEWS = ("neutral", *PROFILES)
TARGET = 24576
MAX_GAIN = 4.0
CUTOFF = 100
K = math.tan(math.pi * CUTOFF / 16000)
B, A = 1.0 / (1.0 + K), (1.0 - K) / (1.0 + K)


def source():
    current = rate.source()
    for name in ("signal_views.py", "SIGNAL_VIEWS.md"):
        current["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return current


def pcm_units(pcm):
    """Invert the lab's PCM16/32768 conversion exactly, never sanitizing input."""
    import numpy as np

    require(
        isinstance(pcm, np.ndarray)
        and pcm.ndim == 1
        and pcm.size > 0
        and pcm.dtype == np.float32
        and np.isfinite(pcm).all()
        and pcm.min() >= -1
        and pcm.max() < 1,
        "invalid_input_pcm",
    )
    x = pcm.astype(np.float64) * 32768
    require(np.array_equal(x, np.rint(x)), "not_pcm16")
    return x


def transform(pcm, profile):
    """Full-length causal filter, clip-wide gain, one ties-to-even quantization."""
    import numpy as np

    require(profile in PROFILES, "unknown_profile")
    z = pcm_units(pcm)
    if profile == "hp100":
        previous = state = 0.0
        for i, sample in enumerate(z):
            current = float(sample)
            state = B * (current - previous) + A * state
            z[i] = state
            previous = current
    peak = float(np.max(np.abs(z)))
    gain = min(MAX_GAIN, TARGET / peak) if peak else 1.0
    rounded = np.rint(z * gain)
    require(np.max(np.abs(rounded)) <= TARGET, "output_overflow")
    return rounded.astype(np.int16).astype(np.float32) / 32768, gain


def levels(pcm, gain):
    import numpy as np

    x = pcm_units(pcm)
    return {
        "samples": len(pcm),
        "pcm_f32le_sha256": recognize.pcm_digest(pcm),
        "pcm16le_sha256": hashlib.sha256(x.astype("<i2")).hexdigest(),
        "gain": gain,
        "peak_pcm16": int(np.max(np.abs(x))),
        "rms_pcm16": float(np.sqrt(np.mean(x * x))),
        "rail_samples": int(np.count_nonzero((x == -32768) | (x == 32767))),
    }


def infer(pcm, profile, decode):
    start, cpu = time.perf_counter(), time.process_time()
    changed, gain = transform(pcm, profile)
    elapsed = time.perf_counter() - start
    cost = time.process_time() - cpu
    stats = levels(changed, gain)
    require(
        len(changed) == len(pcm)
        and stats["peak_pcm16"] <= TARGET
        and not stats["rail_samples"]
        and 0 < gain <= MAX_GAIN,
        "invalid_transform",
    )
    start, cpu = time.perf_counter(), time.process_time()
    read = decode(changed)
    decode_time = time.perf_counter() - start
    cost += time.process_time() - cpu
    require(
        recognize.pcm_digest(changed) == stats["pcm_f32le_sha256"],
        "decoder_changed_pcm",
    )
    data = {
        "read": read,
        "filter_ms": round(1000 * elapsed, 3),
        "decode_ms": round(1000 * decode_time, 3),
        "latency_ms": round(1000 * (elapsed + decode_time), 3),
        "cpu_ms": round(1000 * cost, 3),
    }
    rate.check_read(data)
    return data, stats


# The lexical scorer has positional keys for its two alternatives. Map them
# locally, without changing its globals, options or audio processing.
SLOTS = dict(zip(rate.VIEWS, VIEWS, strict=True))


def slots(views):
    mapped = {key: views[profile] for key, profile in SLOTS.items()}
    if "two_of_three" in views:
        mapped["two_of_three"] = views["two_of_three"]
    return mapped


def labels(data):
    if isinstance(data, dict):
        return {SLOTS.get(k, k): labels(v) for k, v in data.items()}
    return data


def evaluate(data, pcm, decode, protocol, i):
    baseline = levels(pcm, 1.0)
    require(
        baseline["pcm_f32le_sha256"] == data["pcm_f32le_sha256"]
        and len(pcm) == data["samples"]
        and data.get("end", len(pcm)) - data.get("start", 0) == len(pcm),
        "input_changed",
    )
    order = list(reversed(PROFILES) if i % 2 else PROFILES)
    readings = {"neutral": data["neutral"]}
    signals = {"neutral": baseline}
    for profile in order:
        readings[profile], signals[profile] = infer(pcm, profile, decode)
    require(recognize.pcm_digest(pcm) == baseline["pcm_f32le_sha256"], "input_changed")
    return {
        "schema": SCHEMA,
        "protocol_sha256": protocol,
        "input": {k: v for k, v in data.items() if k != "neutral"},
        "order": order,
        "signals": signals,
        "views": readings,
        "ballot": labels(rate.ballot(data["reference"], slots(readings))),
    }


def run_views(output, entries, expected, decode, run):
    """Keep row digests in memory, then score only the verified on-disk rows."""
    gpu, checks = [], []
    path = output / "views.jsonl"
    with path.open("x", encoding="utf8") as out:
        for i, ((data, pcm), ref) in enumerate(zip(entries(), expected, strict=True)):
            require(data == ref, "input_changed")
            row = evaluate(data, pcm, decode, run["protocol_sha256"], i)
            row["row_sha256"] = nbest.fingerprint(row)
            checks.append(row["row_sha256"])
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if i % 10 == 0 and (sample := recognize.gpu_mib()) is not None:
                gpu.append(sample)
    run.update(
        stage="verify",
        gpu_sample_max_mib=max(gpu, default=None),
        rows=len(checks),
        views_sha256=exp.digest(path),
    )
    rows = []
    with path.open(encoding="utf8") as saved:
        for line, ref, sha in zip(saved, expected, checks, strict=True):
            row = json.loads(line)
            require(
                row.pop("row_sha256") == sha == nbest.fingerprint(row)
                and row["input"] | {"neutral": row["views"]["neutral"]} == ref
                and row["protocol_sha256"] == run["protocol_sha256"],
                "unpaired_output",
            )
            rows.append(row)
    return rows


def paired(rows):
    """WER on complete targets only. Preserve both directions of every change."""
    refs = [measure.words(r["input"]["reference"]["text"]) for r in rows]
    total = sum(map(len, refs))
    errors = {
        k: [
            measure.edits(ref, measure.words(row["views"][k]["read"]["text"]))
            for ref, row in zip(refs, rows, strict=True)
        ]
        for k in VIEWS
    }
    flags = [r["ballot"]["flags"] for r in rows]
    keys = sorted({key for f in flags for key in f["neutral"]})
    result = {
        "cases": len(rows),
        "reference_words": total,
        "word_errors": {k: sum(e) for k, e in errors.items()},
        "wer_pct": {
            k: round(100 * sum(e) / total, 2) if total else None
            for k, e in errors.items()
        },
    }
    for a, b in itertools.combinations(VIEWS, 2):
        delta = [y - x for x, y in zip(errors[a], errors[b], strict=True)]
        changes = result[f"{b}_vs_{a}"] = {
            "fewer_errors": sum(d < 0 for d in delta),
            "more_errors": sum(d > 0 for d in delta),
            "equal_errors": delta.count(0),
            "delta_errors": sum(delta),
        }
        for key in keys:
            votes = [(f[a][key], f[b][key]) for f in flags if key in f[a]]
            changes[key] = {
                "n": len(votes),
                "both": votes.count((True, True)),
                "gained": votes.count((False, True)),
                "lost": votes.count((True, False)),
                "neither": votes.count((False, False)),
            }
    return result


def score(rows, cases):
    adapted = [
        {
            **r["input"],
            "views": slots(r["views"]),
            "ballot": r["ballot"] | {"flags": slots(r["ballot"]["flags"])},
        }
        for r in rows
    ]
    first = [r for r in rows if r["input"]["clip"] == 0]
    if cases is None:
        result = labels(rate.control_metrics(adapted))
        intact = [r for r in first if r["input"]["reference"]["text"] is not None]
        groups = {
            "intact": intact,
            "intact_noninitial": [
                r for r in intact if not r["input"]["reference"]["named"]
            ],
        }
    else:
        result = labels(rate.native_metrics(adapted, cases))
        groups = {"requests": [], "named_nonorders": [], "unnamed": []}
        for row in first:
            ref = row["input"]["reference"]
            group = "named_nonorders" if ref["named"] else "unnamed"
            if ref["request"]:
                group = "requests"
            groups[group].append(row)
    result["paired"] = {name: paired(group) for name, group in groups.items()}
    return result


def diagnostics(rows):
    extra = [sum(r["views"][k]["latency_ms"] for k in PROFILES) for r in rows]
    timing = {
        "additional_serial_ms": measure.percentiles(extra),
        "estimated_serial_with_archive_ms": measure.percentiles(
            [
                t + r["views"]["neutral"]["latency_ms"]
                for t, r in zip(extra, rows, strict=True)
            ]
        ),
    }
    signal_stats = {}
    for k in VIEWS:
        values = [r["signals"][k] for r in rows]
        signal_stats[k] = {
            "samples": sum(v["samples"] for v in values),
            "rail_samples": sum(v["rail_samples"] for v in values),
            "clips_at_rail": sum(v["rail_samples"] > 0 for v in values),
            **{
                field: measure.percentiles([v[field] for v in values])
                for field in ("gain", "peak_pcm16", "rms_pcm16")
            },
        }
        fields = ["latency_ms", "cpu_ms"]
        if k != "neutral":
            fields.extend(("filter_ms", "decode_ms"))
        timing[k] = {
            field: measure.percentiles([r["views"][k][field] for r in rows])
            for field in fields
        }
    for a, b in itertools.combinations(VIEWS, 2):
        timing[f"{b}_vs_{a}"] = {
            field: measure.percentiles(
                [r["views"][b][field] - r["views"][a][field] for r in rows],
                signed=True,
            )
            for field in ("latency_ms", "cpu_ms")
        }
        signal_stats[f"{b}_vs_{a}"] = {
            field: measure.percentiles(
                [r["signals"][b][field] - r["signals"][a][field] for r in rows],
                signed=True,
            )
            for field in ("peak_pcm16", "rms_pcm16", "rail_samples")
        }
    return {"timing": timing, "signals": signal_stats}


def execute(args, run):
    run["stage"] = "reference"
    src = source()
    opts = plain.decoder_options(exp.outside(args.assets), "plain")
    settings = {k: v for k, v in vars(opts).items() if k != "assets"}
    versions = {name: rate.version(name) for name in (*nbest.PINS, "numpy", "psutil")}
    require(all(versions[k] == v for k, v in nbest.PINS.items()), "package_mismatch")
    entries, expected, info, cases = rate.reference(args, src, settings)
    run["stage"] = "weights"
    files = exp.artifact_files(opts, {})
    for path in files.values():
        exp.outside(path)
    stamps = exp.stamps(files)
    require(exp.fingerprint(files) == {nbest.MODEL: info["model"]}, "model_mismatch")
    run["protocol"] = {
        "source": src,
        "reference": info,
        "options": settings,
        "runtime": {
            "python": platform.python_version(),
            "arch": platform.machine(),
            "packages": versions,
        },
        "neutral": "archived_unpadded_first_read",
        "signal": {
            "profiles": list(PROFILES),
            "hz": 16000,
            "target_pcm16": TARGET,
            "max_gain": MAX_GAIN,
            "rounding": "nearest_even",
            "hp100": {"hz": CUTOFF, "b": B, "a": A, "initial_state": 0},
        },
    }
    run.update(stage="load", protocol_sha256=nbest.fingerprint(run["protocol"]))
    started = time.perf_counter()
    decode = plain.decoder(opts) if expected else None
    run.update(
        stage="decode",
        load_ms=round(1000 * (time.perf_counter() - started), 2) if expected else None,
    )
    rows = run_views(args.output, entries, expected, decode, run)
    require(
        src == source()
        and rate.reference(args, src, settings)[2] == info
        and exp.stamps(exp.artifact_files(opts, {})) == stamps
        and exp.digest(args.output / "views.jsonl") == run["views_sha256"],
        "changed_during_run",
    )
    run.update(
        state="complete",
        stage="done",
        result=score(rows, cases),
        **diagnostics(rows),
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("bank", "assets", "output"):
        parser.add_argument(name, type=Path)
    prior = parser.add_mutually_exclusive_group(required=True)
    for mode in ("native", "plain"):
        prior.add_argument("--" + mode, nargs=2, metavar=("RUN_JSON", "SHA256"))
    args = parser.parse_args(argv)
    old, env = os.umask(0o077), os.environ.copy()
    try:
        try:
            require(not args.output.is_symlink(), "existing_output")
            args.output = exp.outside(args.output)
            reference_root = Path((args.native or args.plain)[0]).parent
            for root in (args.bank, args.assets, reference_root):
                require(
                    not args.output.is_relative_to(root.resolve()),
                    "output_overlaps_input",
                )
            args.output.mkdir(mode=0o700)
        except (Invalid, OSError):
            print(
                "Se requiere una carpeta nueva fuera de Git y de las entradas.",
                file=sys.stderr,
            )
            return 2
        run = {
            "schema": SCHEMA,
            "state": "error",
            "stage": "environment",
            "scope": "synthetic_recognition_only",
            "production_authorized_by_report": False,
            "started_utc": datetime.now(UTC).isoformat(),
        }
        try:
            require(env.get("CUDA_VISIBLE_DEVICES") == "0", "gpu_0_required")
            clean = exp.environment()
            os.environ.clear()
            os.environ.update(clean, CUDA_VISIBLE_DEVICES="0")
            execute(args, run)
        except (Exception, KeyboardInterrupt) as error:
            run["error"] = (
                error.args[0]
                if isinstance(error, Invalid)
                else "invalid_or_missing_evidence"
            )
            where = error.__traceback__
            while where:
                if where.tb_frame.f_code.co_filename == __file__:
                    run["line"] = where.tb_lineno
                where = where.tb_next
        run.update(
            finished_utc=datetime.now(UTC).isoformat(),
            peak_rss_mib=round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1024**2 if sys.platform == "darwin" else 1024),
                2,
            ),
        )
        controls.dump(args.output / "run.json", run)
        print(run["state"], run["stage"], run.get("error", run.get("rows", "")))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.environ.clear()
        os.environ.update(env)
        os.umask(old)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())

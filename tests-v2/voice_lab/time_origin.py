"""Dos prefijos exactos de silencio para Turbo en recortes sintéticos verificados."""

import hashlib
import json
import math
import os
import platform
import re
import resource
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import contrast_names as plain
import experiment as exp
import measure
import name_controls
import nbest
import rate_views as rate
import recognize
import signal_views
import time_origin_score as score
from experiment import Invalid, require

SCHEMA = "nexa-synthetic-time-origin-v1"
REGISTRATION = "b591c3ab01db70b7877cb53552caf6e48726f02c"
HZ = 16_000
MAX_SAMPLES = HZ * 30 - max(score.PADS.values())
RECIPE = dict(
    hz=HZ,
    prefix_samples=score.PADS,
    max_input_samples=MAX_SAMPLES,
    suffix="unaltered_f32le",
    neutral="archived_unpadded_first_read",
    preregistration=REGISTRATION,
)


def source():
    src = rate.source()
    for name in (
        "signal_views.py",
        "time_origin.py",
        "time_origin_score.py",
        "time_origin_compare.py",
        "TIME_ORIGIN.md",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return src


def transform(pcm, profile):
    """One prefix and exactly the same suffix. No rounding or slicing the source."""
    import numpy as np

    require(profile in score.PADS, "unknown_prefix")
    require(
        isinstance(pcm, np.ndarray) and 0 < pcm.size <= MAX_SAMPLES, "invalid_length"
    )
    signal_views.pcm_units(pcm)
    n = score.PADS[profile]
    shifted = np.zeros(n + len(pcm), dtype=np.float32)
    shifted[n:] = pcm
    return shifted


def evidence(pcm, shifted, profile):
    import numpy as np

    n = score.PADS[profile]
    require(
        shifted.shape == (len(pcm) + n,)
        and shifted.dtype == np.float32
        and not np.shares_memory(pcm, shifted)
        and not shifted[:n].view(np.uint32).any()
        and np.array_equal(shifted[n:].view(np.uint32), pcm.view(np.uint32)),
        "changed_content",
    )
    # Independent SHA of the exact serialization, including all leading zeros.
    suffix = pcm.astype("<f4", copy=False).tobytes()
    full_sha = hashlib.sha256(bytes(n * 4) + suffix).hexdigest()
    require(full_sha == recognize.pcm_digest(shifted), "changed_prefix")
    return dict(
        prefix_samples=n,
        samples=len(shifted),
        pcm_f32le_sha256=full_sha,
        suffix_f32le_sha256=hashlib.sha256(suffix).hexdigest(),
    )


def infer(pcm, profile, decode):
    start, cpu = time.perf_counter(), time.process_time()
    shifted = transform(pcm, profile)
    prep = time.perf_counter() - start
    cost = time.process_time() - cpu
    signal_info = evidence(pcm, shifted, profile)
    start, cpu = time.perf_counter(), time.process_time()
    read = decode(shifted)
    elapsed = time.perf_counter() - start
    cost += time.process_time() - cpu
    require(
        recognize.pcm_digest(shifted) == signal_info["pcm_f32le_sha256"],
        "decoder_changed_pcm",
    )
    result = dict(
        read=read,
        **signal_info,
        prepare_ms=round(1000 * prep, 3),
        decode_ms=round(1000 * elapsed, 3),
        latency_ms=round(1000 * (prep + elapsed), 3),
        cpu_ms=round(1000 * cost, 3),
    )
    rate.check_read(result)
    return result


def order(i):
    return list(reversed(score.PADS) if i % 2 else score.PADS)


def evaluate(data, pcm, decode, protocol, i):
    require(
        recognize.pcm_digest(pcm) == data["pcm_f32le_sha256"]
        and len(pcm) == data["samples"]
        and data.get("end", len(pcm)) - data.get("start", 0) == len(pcm),
        "input_changed",
    )
    views = {"neutral": data["neutral"]}
    for profile in order(i):
        views[profile] = infer(pcm, profile, decode)
    require(recognize.pcm_digest(pcm) == data["pcm_f32le_sha256"], "input_changed")
    return dict(
        schema=SCHEMA,
        protocol_sha256=protocol,
        order=order(i),
        input={k: v for k, v in data.items() if k != "neutral"},
        views=views,
        ballot=score.ballot(data["reference"], views),
    )


def verify_row(row, protocol, i):
    base, views = row["input"], row["views"]
    require(
        row["schema"] == SCHEMA
        and row["protocol_sha256"] == protocol
        and row["order"] == order(i)
        and set(views) == set(score.VIEWS)
        and type(base["clip"]) is int
        and base["clip"] >= 0
        and type(base["samples"]) is int
        and 0 < base["samples"] <= MAX_SAMPLES
        and base.get("end", base["samples"]) - base.get("start", 0) == base["samples"]
        and "neutral" not in base
        and nbest.fingerprint(row["ballot"])
        == nbest.fingerprint(score.ballot(base["reference"], views)),
        "unpaired_output",
    )
    rate.check_read(views["neutral"])
    for name, prefix in score.PADS.items():
        item = views[name]
        rate.check_read(item)
        require(
            item["prefix_samples"] == prefix
            and item["samples"] == base["samples"] + prefix
            and item["suffix_f32le_sha256"] == base["pcm_f32le_sha256"]
            and all(
                type(item[k]) in (int, float)
                and math.isfinite(item[k])
                and item[k] >= 0
                for k in ("prepare_ms", "decode_ms")
            ),
            "unpaired_signal",
        )
    hashes = [
        base["pcm_f32le_sha256"],
        *(views[k]["pcm_f32le_sha256"] for k in score.PADS),
    ]
    require(
        len(set(hashes)) == 3 and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes),
        "invalid_signal_hash",
    )


def load_rows(path, run, checks=None):
    require(
        not path.is_symlink() and exp.digest(path) == run["views_sha256"],
        "output_changed",
    )
    rows = []
    identities = []
    with path.open(encoding="utf8") as saved:
        for i, line in enumerate(saved):
            row = json.loads(line)
            sha = row.pop("row_sha256")
            require(
                sha == nbest.fingerprint(row) and (checks is None or sha == checks[i]),
                "row_changed",
            )
            verify_row(row, run["protocol_sha256"], i)
            identities.append(row["input"] | {"neutral": row["views"]["neutral"]})
            rows.append(row)
    ref = run["protocol"]["reference"]
    require(
        len(rows)
        == run["rows"]
        == ref["rows"]
        == len({(v["id"], v["clip"]) for v in identities})
        and nbest.fingerprint(identities) == ref["inputs_sha256"]
        and exp.digest(path) == run["views_sha256"],
        "reference_mismatch",
    )
    return rows


def run_views(output, entries, expected, decode, run):
    gpu, checks = [], []
    path = output / "views.jsonl"
    with path.open("x", encoding="utf8") as out:
        for i, ((data, pcm), ref) in enumerate(zip(entries(), expected, strict=True)):
            require(nbest.fingerprint(data) == nbest.fingerprint(ref), "input_changed")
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
    return load_rows(path, run, checks)


def timing(rows):
    def metrics(name, fields):
        return {
            k: measure.percentiles([r["views"][name][k] for r in rows]) for k in fields
        }

    pair = [sum(r["views"][p]["latency_ms"] for p in score.PADS) for r in rows]
    return dict(
        archived_neutral=metrics("neutral", ("latency_ms", "cpu_ms")),
        **{
            p: metrics(p, ("prepare_ms", "decode_ms", "latency_ms", "cpu_ms"))
            for p in score.PADS
        },
        additional_serial_ms=measure.percentiles(pair),
    )


def execute(args, run):
    run["stage"] = "reference"
    src = source()
    opts = plain.decoder_options(exp.outside(args.assets), "plain")
    settings = {k: v for k, v in vars(opts).items() if k != "assets"}
    packages = {k: rate.version(k) for k in (*nbest.PINS, "numpy", "psutil")}
    require(all(packages[k] == v for k, v in nbest.PINS.items()), "package_mismatch")
    entries, expected, info, cases = rate.reference(args, src, settings)
    require(
        expected and all(0 < e["samples"] <= MAX_SAMPLES for e in expected),
        "invalid_grid",
    )
    run["stage"] = "weights"
    files = exp.artifact_files(opts, {})
    for f in files.values():
        exp.outside(f)
    stamps = exp.stamps(files)
    require(exp.fingerprint(files) == {nbest.MODEL: info["model"]}, "model_mismatch")
    run["protocol"] = dict(
        source=src,
        reference=info,
        options=settings,
        recipe=RECIPE,
        runtime=dict(
            python=platform.python_version(), arch=platform.machine(), packages=packages
        ),
    )
    run.update(stage="load", protocol_sha256=nbest.fingerprint(run["protocol"]))
    t = time.perf_counter()
    decode = plain.decoder(opts)
    run.update(stage="decode", load_ms=round(1000 * (time.perf_counter() - t), 2))
    rows = run_views(args.output, entries, expected, decode, run)
    require(
        src == source()
        and rate.reference(args, src, settings)[2] == info
        and exp.stamps(exp.artifact_files(opts, {})) == stamps
        and exp.fingerprint(files) == {nbest.MODEL: info["model"]}
        and exp.digest(args.output / "views.jsonl") == run["views_sha256"],
        "changed_during_run",
    )
    report = score.score(rows, cases)
    run.update(stage="done", state="complete", result=report, timing=timing(rows))


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for k in ("bank", "assets", "output"):
        parser.add_argument(k, type=Path)
    prior = parser.add_mutually_exclusive_group(required=True)
    for mode in ("native", "plain"):
        prior.add_argument("--" + mode, nargs=2, metavar=("RUN_JSON", "SHA256"))
    args = parser.parse_args(argv)
    old, env = os.umask(0o077), os.environ.copy()
    try:
        try:
            require(not args.output.is_symlink(), "existing_output")
            args.output = exp.outside(args.output)
            parent = Path((args.native or args.plain)[0]).parent
            require(
                all(
                    not args.output.is_relative_to(p.resolve())
                    for p in (parent, args.bank, args.assets)
                ),
                "output_overlaps_input",
            )
            args.output.mkdir(mode=0o700)
        except (Invalid, OSError):
            print(
                "Se requiere una carpeta nueva fuera de Git y de las entradas.",
                file=sys.stderr,
            )
            return 2
        run = dict(
            schema=SCHEMA,
            state="error",
            stage="environment",
            scope="synthetic_recognition_only",
            production_authorized_by_report=False,
            actions_measured=False,
            started_utc=datetime.now(UTC).isoformat(),
        )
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
        name_controls.dump(args.output / "run.json", run)
        print(run["state"], run["stage"], run.get("error", run.get("rows", "")))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.environ.clear()
        os.environ.update(env)
        os.umask(old)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())

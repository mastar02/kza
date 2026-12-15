"""Medir la repetibilidad de dos neutros y dos prefijos en un solo proceso Turbo."""

import json
import os
import platform
import resource
import signal
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import contrast_names as plain
import experiment as exp
import measure
import nbest
import phase_repeat_inputs as inputs
import phase_repeat_score as score
import rate_views as rate
import recognize
import signal_views
import time_origin as origin
import time_origin_score as lexical
from experiment import require
from nbest import fingerprint

SCHEMA = "nexa-synthetic-phase-repeat-v1"
REGISTRATION = "fa7b66f80009f77e5140f363a9563b9126cae36c"
WARMUP = (16_000, 48_000)
CYCLE = (
    ("A", "pad5", "B", "pad250"),
    ("pad5", "pad250", "A", "B"),
    ("pad250", "B", "pad5", "A"),
    ("B", "A", "pad250", "pad5"),
)
PREFIX = {"A": 0, "B": 0, **lexical.PADS}


def order(i):
    return list(CYCLE[i % len(CYCLE)])


def neutral(pcm, digest, decode):
    start, cpu = time.perf_counter(), time.process_time()
    signal_views.pcm_units(pcm)
    audio = pcm.copy()
    prep = time.perf_counter() - start
    cost = time.process_time() - cpu
    require(recognize.pcm_digest(audio) == digest, "changed_neutral")
    start, cpu = time.perf_counter(), time.process_time()
    read = decode(audio)
    elapsed = time.perf_counter() - start
    cost += time.process_time() - cpu
    require(recognize.pcm_digest(audio) == digest, "decoder_changed_pcm")
    value = dict(
        prefix_samples=0,
        samples=len(pcm),
        pcm_f32le_sha256=digest,
        suffix_f32le_sha256=digest,
        read=read,
        prepare_ms=round(1000 * prep, 3),
        decode_ms=round(1000 * elapsed, 3),
        latency_ms=round(1000 * (prep + elapsed), 3),
        cpu_ms=round(1000 * cost, 3),
    )
    rate.check_read(value)
    return value


def evaluate(split, i, item, pcm, decode, protocol):
    digest = item["pcm_f32le_sha256"]
    require(
        0 < len(pcm) <= origin.MAX_SAMPLES
        and len(pcm) == item["samples"]
        and recognize.pcm_digest(pcm) == digest,
        "changed_input",
    )
    views = {}
    for key in order(i):
        views[key] = (
            origin.infer(pcm, key, decode)
            if key in lexical.PADS
            else neutral(pcm, digest, decode)
        )
    require(recognize.pcm_digest(pcm) == digest, "changed_input")
    row = dict(
        schema=SCHEMA,
        split=split,
        index=i,
        order=order(i),
        protocol_sha256=protocol,
        input={k: v for k, v in item.items() if k != "neutral"},
        archive=item["neutral"],
        views=views,
    )
    row["vetoes"] = score.row_vetoes(row)
    return row


def verify(row, split, i, ref, protocol):
    base, views = row["input"], row["views"]
    require(
        row["schema"] == SCHEMA
        and row["split"] == split
        and type(row["index"]) is int
        and row["index"] == i
        and row["protocol_sha256"] == protocol
        and row["order"] == list(views) == order(i)
        and "neutral" not in base
        and fingerprint(base | {"neutral": row["archive"]}) == fingerprint(ref),
        "mispaired_result",
    )
    require(row["vetoes"] == score.row_vetoes(row), "changed_vetoes")
    rate.check_read(row["archive"])
    raw = base["pcm_f32le_sha256"]
    for key, n in PREFIX.items():
        v = views[key]
        rate.check_read(v)
        require(
            type(v["prefix_samples"]) is int
            and v["prefix_samples"] == n
            and type(v["samples"]) is int
            and v["samples"] == base["samples"] + n
            and v["suffix_f32le_sha256"] == raw
            and (v["pcm_f32le_sha256"] == raw) is (n == 0)
            and all(
                type(v[k]) in (int, float) and v[k] >= 0
                for k in ("prepare_ms", "decode_ms")
            ),
            "unpaired_signal",
        )
    require(len({v["pcm_f32le_sha256"] for v in views.values()}) == 3, "signal_hashes")


def timing(rows):
    return {
        key: {
            k: measure.percentiles([r["views"][key][k] for r in rows])
            for k in ("prepare_ms", "decode_ms", "cpu_ms", "latency_ms")
        }
        for key in PREFIX
    }


def measure_split(path, split, reference, decode, protocol):
    entries, expected, _, cases = reference
    hashes, gpu = [], []
    with path.open("x", encoding="utf8") as out:
        for i, ((item, pcm), ref) in enumerate(zip(entries(), expected, strict=True)):
            require(fingerprint(item) == fingerprint(ref), "input_changed")
            row = evaluate(split, i, item, pcm, decode, protocol)
            hashes.append(fingerprint(row))
            row["row_sha256"] = hashes[-1]
            out.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
            if i % 10 == 0 and (sample := recognize.gpu_mib()) is not None:
                gpu.append(sample)
            if (i + 1) % 50 == 0:
                print(split, i + 1, len(expected), flush=True)
    digest = exp.digest(path)
    rows = []
    with path.open(encoding="utf8") as f:
        for i, (line, ref, sha) in enumerate(zip(f, expected, hashes, strict=True)):
            row = inputs.parse(line)
            require(row.pop("row_sha256") == sha == fingerprint(row), "row_changed")
            verify(row, split, i, ref, protocol)
            rows.append(row)
    require(
        len(rows) == inputs.COUNTS[split]
        and not path.is_symlink()
        and exp.digest(path) == digest,
        "incomplete_grid",
    )
    print(split, len(rows), len(expected), flush=True)
    return dict(
        rows=len(rows),
        views_sha256=digest,
        timing=timing(rows),
        gpu_sample_max_mib=max(gpu, default=None),
        **score.summarize(rows, cases),
    )


def warmup(decode):
    import numpy as np

    for n in WARMUP:
        pcm = np.zeros(n, dtype=np.float32)
        result = neutral(pcm, recognize.pcm_digest(pcm), decode)
        fingerprint(result)


def execute(args, work, run):
    run["stage"] = "reference"
    src = inputs.source()
    opts = plain.decoder_options(exp.outside(args.assets), "plain")
    settings = {k: v for k, v in vars(opts).items() if k != "assets"}
    packages = {
        k: rate.version(k) for k in (*nbest.PINS, "numpy", "psutil", "soundfile")
    }
    require(all(packages[k] == v for k, v in nbest.PINS.items()), "package_mismatch")
    references = {}
    for split in inputs.COUNTS:
        run["stage"] = "reference_" + split
        references[split] = inputs.reference(split, getattr(args, split), src, settings)
    info = {k: r[2] for k, r in references.items()}
    run["stage"] = "weights"
    files = exp.artifact_files(opts, {})
    for path in files.values():
        exp.outside(path)
    stamps = exp.stamps(files)
    weights = exp.fingerprint(files)
    require(
        all(weights == {nbest.MODEL: r["model"]} for r in info.values()),
        "model_mismatch",
    )
    recipe = dict(
        hz=origin.HZ,
        prefix_samples=PREFIX,
        cycle=CYCLE,
        warmup_zeros=WARMUP,
        max_input_samples=origin.MAX_SAMPLES,
        archive="first_unpadded_read",
        preregistration=REGISTRATION,
        splits=list(inputs.COUNTS),
        run_sha256=inputs.PINS,
    )
    protocol = dict(
        source=src,
        references=info,
        options=settings,
        recipe=recipe,
        runtime=dict(
            python=platform.python_version(), arch=platform.machine(), packages=packages
        ),
    )
    pin = fingerprint(protocol)
    run["stage"] = "load"
    t = time.perf_counter()
    decode = plain.decoder(opts)
    load_ms = round(1000 * (time.perf_counter() - t), 3)
    run["stage"] = "warmup"
    t = time.perf_counter()
    warmup(decode)
    warmup_ms = round(1000 * (time.perf_counter() - t), 3)
    splits = {}
    for s, ref in references.items():
        run["stage"] = s
        splits[s] = measure_split(work / (s + ".jsonl"), s, ref, decode, pin)
    for s, r in splits.items():
        run["stage"] = "verify_" + s
        path = work / (s + ".jsonl")
        require(
            not path.is_symlink()
            and exp.digest(path) == r["views_sha256"]
            and fingerprint(inputs.reference(s, getattr(args, s), src, settings)[2])
            == fingerprint(info[s]),
            "changed_reference",
        )
    run["stage"] = "verification"
    require(
        src == inputs.source()
        and pin == fingerprint(protocol)
        and exp.stamps(exp.artifact_files(opts, {})) == stamps
        and exp.fingerprint(files) == weights
        and {p.name for p in work.iterdir()} == {s + ".jsonl" for s in splits},
        "changed_during_run",
    )
    evidence = {
        s: {k: v["criterion"] for k, v in r["against"].items()}
        for s, r in splits.items()
    }
    return dict(
        protocol=protocol,
        protocol_sha256=pin,
        load_ms=load_ms,
        warmup_ms=warmup_ms,
        splits=splits,
        eligibility=score.eligibility(evidence),
        peak_rss_mib=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            2,
        ),
    )


def publish(work, output, reservation, report):
    with (work / "run.json").open("x", encoding="utf8") as handle:
        json.dump(report, handle, allow_nan=False, sort_keys=True, indent=2)
    if not os.path.samestat(reservation, output.lstat()):
        raise OSError("lost output reservation")
    work.rename(output)


def produce(args, output, staging):
    reservation = output.lstat()
    run = dict(
        schema=SCHEMA,
        scope="synthetic_recognition_only",
        production_authorized_by_report=False,
        actions_measured=False,
        stage="environment",
        started_utc=datetime.now(UTC).isoformat(),
    )
    try:
        work = staging / "results"
        work.mkdir(mode=0o700)
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "gpu_0_required")
        clean = exp.environment()
        os.environ.clear()
        os.environ.update(clean, CUDA_VISIBLE_DEVICES="0")
        result = execute(args, work, run)
        run["stage"] = "publication"
        publish(
            work,
            output,
            reservation,
            run
            | result
            | dict(
                state="complete",
                stage="done",
                finished_utc=datetime.now(UTC).isoformat(),
            ),
        )
        return 0
    except (Exception, KeyboardInterrupt):
        failure = staging / "failure"
        failure.mkdir(mode=0o700)
        publish(failure, output, reservation, run | dict(state="error"))
        return 2


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    for key in inputs.COUNTS:
        parser.add_argument(
            "--" + key, required=True, nargs=3, metavar=("BANK", "RUN_JSON", "SHA256")
        )
    args = parser.parse_args(argv)
    env, mask = os.environ.copy(), os.umask(0o077)
    try:
        out = inputs.prepare(args)
        with tempfile.TemporaryDirectory(dir=out.parent, prefix=".phase-") as tmp:
            code = produce(args, out, Path(tmp))
        print("error" if code else "complete")
        return code
    except (exp.Invalid, ValueError, TypeError, OSError):
        print(
            "Se requieren los pines fijados y un destino nuevo fuera de Git.",
            file=sys.stderr,
        )
        return 2
    finally:
        os.environ.clear()
        os.environ.update(env)
        os.umask(mask)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())

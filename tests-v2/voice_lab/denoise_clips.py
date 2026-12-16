"""DN1. Un único supresor de ruido sobre los 977 recortes sintéticos fijados."""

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
import denoise_clips_dsp as dsp
import denoise_clips_rows as rows
import denoise_clips_score as score
import experiment as exp
import nbest
import phase_repeat as repeat
import phase_repeat_inputs as inputs
import rate_views as rate
import time_origin as origin
from experiment import require
from nbest import fingerprint

REGISTRATION = "08961f50b3f86319ddab1f522075f038a727ebdb"
SCOPE = dict(
    schema=rows.SCHEMA,
    scope="synthetic_recognition_only",
    production_authorized_by_report=False,
    actions_measured=False,
)
NAMES = {s + ".jsonl" for s in inputs.PINS}


def source():
    src = inputs.source()
    for name in (
        "denoise_clips.py",
        "denoise_clips_rows.py",
        "denoise_clips_score.py",
        "denoise_clips_dsp.py",
        "DENOISE_CLIPS.md",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return src


def inventory(args, status):
    status["stage"] = "environment"
    src = source()
    opts = plain.decoder_options(exp.outside(args.assets), "plain")
    settings = {k: v for k, v in vars(opts).items() if k != "assets"}
    packages = {
        k: rate.version(k) for k in (*nbest.PINS, "numpy", "psutil", "soundfile")
    }
    require(all(packages[k] == v for k, v in nbest.PINS.items()), "package_mismatch")
    refs = {}
    for split in inputs.COUNTS:
        status["stage"] = "reference_" + split
        refs[split] = inputs.reference(split, getattr(args, split), src, settings)
    status["stage"] = "weights"
    files = exp.artifact_files(opts, {})
    for path in files.values():
        exp.outside(path)
    stamps = exp.stamps(files)
    weights = exp.fingerprint(files)
    require(
        all(weights == {nbest.MODEL: ref[2]["model"]} for ref in refs.values()),
        "model_mismatch",
    )
    protocol = dict(
        source=src,
        references={s: ref[2] for s, ref in refs.items()},
        options=settings,
        recipe=dict(
            preregistration=REGISTRATION,
            splits=list(inputs.COUNTS),
            run_sha256=inputs.PINS,
            archive="first_unpadded_read",
            hz=origin.HZ,
            max_samples=origin.MAX_SAMPLES,
            cycle=[rows.order(0), rows.order(1)],
            gpu_sample_stride=rows.STRIDE,
            warmup_zeros=repeat.WARMUP,
            dn1=dsp.RECIPE,
        ),
        runtime=dict(
            python=platform.python_version(), arch=platform.machine(), packages=packages
        ),
    )
    return protocol, refs, opts, stamps


def generate(folder, refs, opts, pin, status):
    status["stage"] = "load"
    start = time.perf_counter()
    decode = plain.decoder(opts)
    load_ms = round(1000 * (time.perf_counter() - start), 3)
    status["stage"] = "warmup"
    start = time.perf_counter()
    repeat.warmup(decode)
    warmup_ms = round(1000 * (time.perf_counter() - start), 3)
    hashes = {}
    for split, ref in refs.items():
        status["stage"] = split
        hashes[split] = rows.generate(
            folder / (split + ".jsonl"), split, ref, pin, decode
        )
        print(split, inputs.COUNTS[split], "ready", flush=True)
    return hashes, dict(load_ms=load_ms, warmup_ms=warmup_ms)


def check_files(folder, hashes, pin):
    expected = NAMES | ({"run.json"} if pin else set())
    require(
        not folder.is_symlink()
        and {p.name for p in folder.iterdir()} == expected
        and all(not p.is_symlink() and p.is_file() for p in folder.iterdir()),
        "unexpected_files",
    )
    require(
        all(exp.digest(folder / (s + ".jsonl")) == hashes[s] for s in inputs.COUNTS),
        "changed_grid",
    )
    if pin:
        require(exp.digest(folder / "run.json") == pin, "changed_report")


def replay(folder, refs, pin, hashes, status):
    splits = {}
    for name, ref in refs.items():
        status["stage"] = "verify_" + name
        splits[name] = rows.replay(
            folder / (name + ".jsonl"), name, ref, pin, hashes[name]
        )
    return dict(splits=splits, criterion=score.criterion(splits))


def execute(args, folder, status, prior=None):
    protocol, refs, opts, stamps = inventory(args, status)
    pin = fingerprint(protocol)
    if prior is None:
        hashes, costs = generate(folder, refs, opts, pin, status)
    else:
        require(
            pin == prior["protocol_sha256"] == fingerprint(prior["protocol"]),
            "changed_protocol",
        )
        hashes = {s: prior["splits"][s]["views_sha256"] for s in refs}
        costs = {k: prior[k] for k in ("load_ms", "warmup_ms", "peak_rss_mib")}
        require(all(rows.timed(v) for v in costs.values()), "invalid_cost")
    check_files(folder, hashes, args.verify)
    result = replay(folder, refs, pin, hashes, status)
    # Reopen the pinned manifests and model files after every decoder and
    # CPU reconstruction. An early inventory cannot certify a later change.
    after, _, _, stamps_after = inventory(args, status)
    status["stage"] = "verification"
    require(
        fingerprint(after) == pin == fingerprint(protocol)
        and stamps == stamps_after
        and source() == protocol["source"],
        "changed_during_run",
    )
    check_files(folder, hashes, args.verify)
    if prior is None:
        costs["peak_rss_mib"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            2,
        )
    return result | costs | dict(protocol=protocol, protocol_sha256=pin)


def verify(args):
    folder = exp.outside(args.output)
    require(not args.output.is_symlink() and folder.is_dir(), "missing_output")
    prior = inputs.checked(folder / "run.json", args.verify)
    began, ended = (prior[k] for k in ("started_utc", "finished_utc"))
    start, finish = datetime.fromisoformat(began), datetime.fromisoformat(ended)
    require(start.tzinfo == finish.tzinfo == UTC and start <= finish, "bad_time")
    result = execute(args, folder, {}, prior)
    expected = (
        SCOPE
        | result
        | dict(state="complete", stage="done", started_utc=began, finished_utc=ended)
    )
    require(fingerprint(prior) == fingerprint(expected), "changed_summary")


def produce(args, output, staging):
    reservation = output.lstat()
    status = SCOPE | dict(
        stage="environment", started_utc=datetime.now(UTC).isoformat()
    )
    try:
        work = staging / "results"
        work.mkdir(mode=0o700)
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "gpu_0_required")
        result = execute(args, work, status)
        status["stage"] = "publication"
        complete = (
            status
            | result
            | dict(
                state="complete",
                stage="done",
                finished_utc=datetime.now(UTC).isoformat(),
            )
        )
        repeat.publish(work, output, reservation, complete)
    except (Exception, KeyboardInterrupt):
        failure = staging / "failure"
        failure.mkdir(mode=0o700)
        repeat.publish(failure, output, reservation, status | dict(state="error"))
        return 2
    return 0


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--verify", metavar="SHA256_RUN")
    for key in inputs.COUNTS:
        parser.add_argument(
            "--" + key, required=True, nargs=3, metavar=("BANK", "RUN_JSON", "SHA256")
        )
    args = parser.parse_args(argv)
    env, mask = os.environ.copy(), os.umask(0o077)
    try:
        clean = exp.environment()
        if args.verify is None:
            clean["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "")
        os.environ.clear()
        os.environ.update(clean)
        if args.verify is not None:
            verify(args)
            print("verified")
            return 0
        out = inputs.prepare(args)
        with tempfile.TemporaryDirectory(dir=out.parent, prefix=".dn1-") as tmp:
            code = produce(args, out, Path(tmp))
        print("error" if code else "complete")
        return code
    except (Exception, KeyboardInterrupt):
        print("No se pudo validar el ensayo DN1.", file=sys.stderr)
        return 2
    finally:
        os.environ.clear()
        os.environ.update(env)
        os.umask(mask)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())

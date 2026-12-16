"""VP1. Synthetic, offline encoder study. No production inputs, actions or model export."""

import os
import resource
import signal
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import experiment as exp
import phase_repeat as phase
import phase_repeat_inputs as inv
import polarity_encoder as enc
import polarity_fit as fit
import polarity_inputs as inputs
import recognize
from experiment import require
from nbest import fingerprint

HEADER = dict(
    schema="nexa-synthetic-polarity-v1",
    scope="synthetic_encoder_only",
    production_authorized_by_report=False,
    actions_measured=False,
)
MATRIX = "vectors.f32le"


def timestamp():
    return datetime.now(UTC).isoformat()


def preflight(args, progress):
    root, training, pin = args.root, args.training, args.bank_sha
    inputs.locations(
        root,
        training,
        args.features,
        *([args.report] if hasattr(args, "report") else []),
    )
    return inputs.inventory(root, training, pin, progress)


def resources():
    return dict(
        peak_rss_mib=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            3,
        )
    )


def extract(args, data, work, progress):
    import numpy as np

    items, _, _, protocol = data
    progress["stage"] = "gpu"
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "vp_gpu")
    start = time.perf_counter()
    encode = enc.load(args.root / "assets")
    load_ms = round(1e3 * (time.perf_counter() - start), 3)
    warm_ms = [
        round(enc.measure(encode, np.zeros(16_000, dtype="<f4"))[1][0] / 1e6, 4)
        for _ in range(2)
    ]
    progress["stage"] = "features"
    matrix, indices, times, gpu = enc.unique(
        items, encode, inputs.COUNT, recognize.gpu_mib
    )
    require(indices == inputs.order(items), "vp_feature_order")
    path = work / MATRIX
    with path.open("xb") as f:
        matrix.tofile(f)
    return dict(
        protocol=protocol,
        unique=len(matrix),
        indices=indices,
        shape=list(matrix.shape),
        features_sha256=exp.digest(path),
        load_ms=load_ms,
        warm_ms=warm_ms,
        cost=enc.cost(times, gpu, len(matrix)),
        timings_ns=times,
        gpu_mib=gpu,
        **resources(),
    )


def sealed(folder, names):
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and set(folder.iterdir()) == {folder / name for name in names}
        and all(
            path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
            for path in folder.iterdir()
        ),
        "vp_file_set",
    )


def anchored(folder, pin, kind):
    sealed(folder, {"run.json", MATRIX} if kind == "extract" else {"run.json"})
    obj = inv.checked(folder / "run.json", pin)
    require(
        fingerprint({k: obj[k] for k in HEADER}) == fingerprint(HEADER)
        and obj["state"] == "complete"
        and obj["stage"] == "done"
        and obj["command"] == kind,
        "vp_wrong_report",
    )
    return obj


def load_matrix(folder, pin, items, protocol):
    import numpy as np

    record = anchored(folder, pin, "extract")
    indices = inputs.order(items)
    count = len(set(indices))
    path = folder / MATRIX
    require(
        fingerprint(record["protocol"]) == fingerprint(protocol)
        and protocol["inventory_sha256"] == fingerprint([sha for sha, _ in items])
        and fingerprint(indices) == fingerprint(record["indices"])
        and type(record["unique"]) is int
        and record["unique"] == count
        and fingerprint(record["shape"]) == fingerprint([count, enc.SIZE])
        and fingerprint(record["cost"])
        == fingerprint(enc.cost(record["timings_ns"], record["gpu_mib"], count))
        and path.stat().st_size == count * enc.SIZE * 4
        and exp.digest(path) == record["features_sha256"],
        "vp_feature_pair",
    )
    matrix = np.fromfile(path, dtype="<f4").reshape(count, enc.SIZE)
    require(
        np.isfinite(matrix).all()
        and exp.digest(path) == record["features_sha256"]
        and exp.digest(folder / "run.json") == pin,
        "vp_changed_features",
    )
    return matrix, indices


def evaluate(args, data, progress):
    import polarity_score

    items, training, refs, protocol = data
    progress["stage"] = "read_matrix"
    matrix, indices = load_matrix(args.features, args.feature_sha, items, protocol)
    progress["stage"] = "fit"
    predictions, evidence = fit.probe(matrix, indices, training, refs)
    progress["stage"] = "metrics"
    report = polarity_score.report(predictions, refs)
    require(report["production_authorized_by_report"] is False, "vp_scope")
    return dict(
        protocol_sha256=fingerprint(protocol),
        extraction_sha256=args.feature_sha,
        evidence=evidence,
        report=report,
    )


def run(args, progress):
    data = preflight(args, progress)
    protocol_sha = fingerprint(data[3])
    target = args.features if args.command == "extract" else args.report
    if args.command == "verify":
        report = anchored(target, args.report_sha, "score")
        checked = evaluate(args, data, progress)
        require(
            fingerprint({k: report[k] for k in checked}) == fingerprint(checked),
            "vp_recomputed",
        )
        del data
        require(
            fingerprint(preflight(args, progress)[3]) == protocol_sha
            and exp.digest(target / "run.json") == args.report_sha
            and exp.digest(args.features / "run.json") == args.feature_sha,
            "vp_drift",
        )
        print("verified", args.feature_sha, args.report_sha)
        return
    if args.command == "check":
        print("ready", protocol_sha)
        return

    progress["stage"] = "output"
    target.mkdir(mode=0o700)
    reserved = target.lstat()
    start = timestamp()
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".vp1-") as tmp:
        try:
            produce(args, data, protocol_sha, start, target, reserved, progress, tmp)
        except (Exception, KeyboardInterrupt):
            fault = Path(tmp) / "error"
            fault.mkdir(mode=0o700)
            phase.publish(
                fault,
                target,
                reserved,
                dict(
                    **HEADER,
                    protocol_sha256=protocol_sha,
                    command=args.command,
                    state="error",
                    stage=progress["stage"],
                    started_utc=start,
                    finished_utc=timestamp(),
                ),
            )
            raise
    print("complete", args.command, exp.digest(target / "run.json"))


def produce(args, data, protocol_sha, start, target, reserved, progress, tmp):
    work = Path(tmp) / "results"
    work.mkdir(mode=0o700)
    if args.command == "extract":
        result = extract(args, data, work, progress)
    else:
        result = evaluate(args, data, progress)
    # Re-read model and corpus manifests independently at the end of the stage.
    require(fingerprint(preflight(args, progress)[3]) == protocol_sha, "vp_drift")
    if args.command == "score":
        anchor = anchored(args.features, args.feature_sha, "extract")
        require(
            exp.digest(args.features / MATRIX) == anchor["features_sha256"],
            "vp_changed_features",
        )
    progress["stage"] = "seal"
    phase.publish(
        work,
        target,
        reserved,
        dict(
            **HEADER,
            **result,
            command=args.command,
            state="complete",
            stage="done",
            started_utc=start,
            finished_utc=timestamp(),
        ),
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    subs = parser.add_subparsers(dest="command", required=True)
    for key in ("check", "extract", "score", "verify"):
        p = subs.add_parser(key, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("training", type=Path)
        p.add_argument("bank_sha")
        p.add_argument("features", type=Path)
        if key in ("score", "verify"):
            p.add_argument("feature_sha")
            p.add_argument("report", type=Path)
        if key == "verify":
            p.add_argument("report_sha")
    args = parser.parse_args(argv)
    progress = {"stage": "startup"}
    previous = os.environ.copy()
    mask = os.umask(0o077)
    try:
        env = exp.environment()
        if args.command == "extract":
            require(previous.get("CUDA_VISIBLE_DEVICES") == "0", "vp_gpu")
            env["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ.clear()
        os.environ.update(env, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        run(args, progress)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print("failed", progress["stage"], type(exc).__name__, file=sys.stderr)
        return 2
    finally:
        os.umask(mask)
        os.environ.clear()
        os.environ.update(previous)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    raise SystemExit(main())

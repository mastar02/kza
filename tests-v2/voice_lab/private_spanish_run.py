"""RT55-U. Compare the negotiated pair on the same 24 synthetic clips via local UDS."""

import asyncio
from importlib.metadata import version
import os
from pathlib import Path
import re
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import private_literal_rpc_inputs as previous
import private_spanish_inputs as bank
import private_spanish_score as score
import profile_stage as store
import voice_design_pass as design

PLAN = "64a5e94dcb056af2e7af708b21babb40661cbbeb7d9d08a244c72b09501d95a9"
SELECTION = "e7dccc485c7d1cf3f991fcdafd00e7fbd87639ae8db9bf0fd860397c42be228d"
PINS = [
    "d52beaa4c0e23f8f4f2389533d00bfc47057679f4b888eaeeff5c1b0651f3073",
    "714f2ab090231ea252f535cc3f1b92b8910cf0ff8476516b0deb42fe4e98da47",
    "1d31e51d300a1840e5b11837e4bfbffd14e56c3894a4d183da544d876f96b583",
    "65ae579290f98187735b0b9b92a4e38b10c188dbbe33347d6998c19b73a90da9",
    "10e76475442e81267274925fcc6d26cc2fafdca1a938c54a875555ae39122b2e",
]
PIN = re.compile("[0-9a-f]{64}")


def _assets(root, spanish):
    groups, stamps = previous._weights(root)
    extra = {f"{name}.int8.onnx": pin for name, pin in spanish._MODELS.items()}
    extra["tokens.txt"] = spanish._TOKENS
    files = {k: root / "assets" / "asr37" / "rnnte" / k for k in extra}
    require(
        all(
            p == exp.outside(p) and p.is_file() and p.stat().st_size == extra[k][0]
            for k, p in files.items()
        ),
        "rt55u_assets",
    )
    before = exp.stamps(files)
    sums = exp.fingerprint(files)
    require(
        sums == {k: dict(files=1, sha256=v[1]) for k, v in extra.items()}
        and before == exp.stamps(files),
        "rt55u_identity",
    )
    return dict(review=groups, spanish=sums), (stamps, before)


def context(root):
    from onnxruntime.capi import onnxruntime_pybind11_state as binding
    import private_spanish_uds as uds
    from nexa_ml import review, review_spanish, runtime, server
    from nexa_ml.pb import ml_pb2, ml_pb2_grpc

    _, native = previous.direct._worker()
    ml = previous.direct.ML
    protocol = exp.LAB / "PRIVATE_SPANISH.md"
    require(
        exp.digest(protocol) == PLAN
        and all(
            Path(m.__file__).resolve().is_relative_to(ml)
            for m in (review, review_spanish, runtime, server, ml_pb2, ml_pb2_grpc)
        )
        and all(
            Path(m.__file__).resolve().parent == exp.LAB
            for m in (previous, design, bank, score, uds)
        )
        and (
            review._REPLAY_MAX_S,
            review._REPLY_MARGIN_S,
            review._SPANISH_MAX_S,
            review._SPANISH_PREPARE_MAX_S,
            review._LITERAL_MAX_S,
            review._PREPARE_MAX_S,
        )
        == (2.0, 0.1, 0.210, 1.0, 0.9, 1.6)
        and review.SpanishReader is review_spanish.SpanishReader
        and ml_pb2.SPANISH_PAIR_RECIPE_ES_RNNT_160_V1 == 1,
        "rt55u_runtime",
    )
    # Pin the measurement, synthesis and runtime sources separately from
    # the input receipts. Adding an unrelated experiment must not make a
    # valid receipt unreadable at the same revision of those sources.
    files = [
        protocol,
        *exp.LAB.glob("private_spanish_*.py"),
        *exp.LAB.glob("private_literal_*.py"),
        *exp.LAB.glob("voice_design_*.py"),
        *(
            exp.LAB / p
            for p in (
                "experiment.py",
                "hybrid_run.py",
                "profile_stage.py",
                "signal_rpc.py",
                "wake_complete_score.py",
            )
        ),
        *ml.glob("*.py"),
        *(ml / "pb").glob("*.py"),
        exp.ROOT / "crates/nexa-proto/proto/nexa/v1/ml.proto",
    ]
    sources = {p.relative_to(exp.ROOT).as_posix(): exp.digest(p) for p in files}
    assets, stamps = _assets(root, review_spanish)
    return dict(
        protocol=PLAN,
        sources_sha256=sha(encode(sources)),
        native=native,
        assets=assets,
        packages={
            k: version(k)
            for k in (
                "grpcio",
                "protobuf",
                "ctranslate2",
                "faster-whisper",
                "tokenizers",
            )
        },
        ort_binding_sha256=exp.digest(Path(binding.__file__)),
    ), stamps


def select(root, paths):
    inv, pcm, views, proof = design._inventory(root, PINS, paths, True)
    samples = bank.select(inv, pcm, views)
    key = sha(encode([(s.slot, s.samples, s.key, s.group, s.request) for s in samples]))
    require(
        key == SELECTION and sum(s.samples for s in samples) == 1320960,
        "rt55u_selection",
    )
    return samples, dict(proof=proof, selection=key)


def _receipt(identity, samples, rows, replica):
    return dict(
        schema="rt55-uds-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        identity=identity,
        replica=replica,
        observations=rows,
        **score.report(samples, rows, replica),
    )


def _path(root, replica):
    require(type(replica) is int and replica in (1, 2), "rt55u_replica")
    return root / f"rt55-uds-{replica}.json"


def verify(root, identity, samples, replica, pin):
    require(type(pin) is str and PIN.fullmatch(pin), "rt55u_pin")
    saved = store.locked(_path(root, replica), pin)
    decoded = store.record(saved, "rt55u_json")
    require(type(decoded) is dict and "observations" in decoded, "rt55u_report")
    value = _receipt(identity, samples, decoded["observations"], replica)
    require(saved == encode(value), "rt55u_reconstruct")
    return value


def run(root, paths, replica=None, pins=(), *, series=None):
    """Select only the receipt directory. Always measure against the original root."""
    folders = {root: store.private(root, folder=True)}
    directory = root
    if series is not None:
        require(
            type(series) is str and re.fullmatch("[a-z][a-z0-9]{0,23}", series),
            "rt55u_series",
        )
        directory = root / f"rt55-uds-{series}"
        folders[directory] = store.private(directory, folder=True)

    def bound():
        require(
            all(
                os.path.samestat(node, store.private(path, folder=True))
                for path, node in folders.items()
            ),
            "rt55u_directory",
        )

    require(
        len(paths) == 4
        and (
            (replica is None and len(pins) == 2)
            or (replica is not None and len(pins) <= 1)
        ),
        "rt55u_arguments",
    )
    if replica is not None:
        out = _path(directory, replica)
        require(pins or not os.path.lexists(out), "rt55u_occupied")
    samples, source = select(root, paths)
    code, stamps = context(root)
    identity = dict(**code, inputs=source)

    def read(i, pin):
        bound()
        result = verify(directory, identity, samples, i, pin)
        bound()
        return result

    if replica is None:
        a, b = (read(i, p) for i, p in enumerate(pins, 1))
        return encode(score.contrast(a, b)).decode().strip()
    if pins:
        read(replica, pins[0])
        return pins[0]
    import private_spanish_uds as uds

    bound()
    rows = asyncio.run(uds.worker(root, samples, replica))
    raw = encode(_receipt(identity, samples, rows, replica))
    require(len(raw) <= store.LIMIT and context(root) == (code, stamps), "rt55u_drift")
    bound()
    store.publish(out, raw)
    pin = sha(raw)
    read(replica, pin)
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--paths", nargs=4, type=Path, required=True)
    parser.add_argument(
        "--series",
        metavar="TOKEN",
        help="Use an existing private root/rt55-uds-TOKEN directory ([a-z][a-z0-9]{0,23})",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--replica", type=int, choices=(1, 2))
    group.add_argument("--compare", nargs=2)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        from nexa_ml import offline

        require(
            not (args.verify is not None and args.compare is not None)
            and os.environ.get("HF_HUB_OFFLINE") == "1"
            and os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and os.environ.get("OMP_NUM_THREADS") == "2"
            and os.environ.get("OPENBLAS_NUM_THREADS") == "1",
            "rt55u_environment",
        )
        offline.enforce_offline_env()
        offline.assert_offline_effective()
        pins = args.compare or (() if args.verify is None else (args.verify,))
        print(run(args.root, args.paths, args.replica, pins, series=args.series))
    except Exception:
        print("rt55u_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

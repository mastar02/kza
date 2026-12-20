"""RT101-U. Measure the private Spanish comparison on FT97 synthetic clips only.

No service, room, microphone, network, transcript or action. The frozen reader
has two CPU threads in the encoder. Its local cost is only one part of an RPC.
Verification authenticates the saved observations against a caller-supplied
seal and rebuilds every aggregate, without retiming or inferring.
"""

import os
from pathlib import Path
import sys
import threading

import duration_compute as compute
import duration_inputs as inputs
import duration_stats as stats
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
from nexa_ml import offline, review, review_spanish as spanish
import onset_evidence as onset
import private_literal_run as runtime
import profile_stage as store
from voice_design_capture import BAD


def _assets(folder):
    expected = {f"{name}.int8.onnx": spec for name, spec in spanish._MODELS.items()}
    expected["tokens.txt"] = spanish._TOKENS
    files = {k: folder / k for k in expected}
    before = onset.bank._snapshot(folder)
    require(
        before[1].keys() == expected.keys()
        and all(p.stat().st_size == expected[k][0] for k, p in files.items()),
        "rt101u_assets",
    )
    hashes = exp.fingerprint(files)
    require(
        hashes == {k: dict(files=1, sha256=v[1]) for k, v in expected.items()}
        and before == onset.bank._snapshot(folder),
        "rt101u_weights",
    )
    return hashes, before


def _context(directory):
    offline.assert_offline_effective()
    _, native = runtime._worker()
    from onnxruntime.capi import onnxruntime_pybind11_state as binding
    from nexa_ml import _spanish_marks, _spanish_net

    modules = (compute, inputs, stats, exp, onset, runtime, store)
    work = (review, spanish, _spanish_marks, _spanish_net)
    recipe = review.ReplayRequest(
        remaining=lambda: None,
        include_literal=True,
        include_rates=True,
        spanish_pair_recipe=1,
        revoked=threading.Event(),
    )
    require(
        all(
            Path(m.__file__).resolve() == exp.LAB / (m.__name__ + ".py")
            for m in modules
        )
        and all(
            Path(m.__file__).resolve()
            == runtime.ML / (m.__name__.split(".")[-1] + ".py")
            for m in work
        )
        and review.SpanishReader is spanish.SpanishReader
        and review._REPLAY_MAX_S == 2.0
        and recipe._spanish_requested(5120)
        and recipe._spanish_requested(64000)
        and not recipe._spanish_requested(5119)
        and not recipe._spanish_requested(64001)
        and os.environ.get("OMP_NUM_THREADS") == "2"
        and os.environ.get("MKL_NUM_THREADS") == "1"
        and os.environ.get("OPENBLAS_NUM_THREADS") == "1",
        "rt101u_runtime",
    )
    assets, stamp = _assets(directory)
    return dict(
        source=exp.source(),
        native=native,
        assets=assets,
        rpc_max_samples=64000,
        ort_binding_sha256=exp.digest(Path(binding.__file__)),
        files={m.__name__: exp.digest(Path(m.__file__)) for m in modules + work},
    ), stamp


def _inventory(root, suite, pin):
    rows, info = inputs.load(root, suite, pin)
    require(
        info["synthetic_only"] is True
        and info["suite"] == suite
        and info["baseline"] == pin
        and info["scheduled"] == onset.COUNTS[suite]
        and info["eligible"] == len(rows) > 0
        and sha(encode(compute._catalog(rows))) == info["inventory_sha256"],
        "rt101u_inventory",
    )
    return rows, info


def _receipt(replica, identity, info, data):
    require(
        data["catalog_sha256"] == info["inventory_sha256"]
        and data["n"] == info["eligible"],
        "rt101u_binding",
    )
    return dict(
        schema="nexa-synthetic-rt101-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        physical_actions_measured=False,
        functional_success_measured=False,
        timings_are_observations=True,
        rpc_measured=False,
        replica=replica,
        identity=identity,
        inventory=info,
        observations=data,
        result=stats.report(info, data),
    )


def run(root: Path, suite, baseline, replica, verify=None):
    """Require the same verified input catalog, weights and source at both ends."""
    require(
        isinstance(root, Path)
        and type(suite) is str
        and suite in onset.SUITES
        and type(replica) is int
        and replica in (1, 2),
        "rt101u_schedule",
    )
    try:
        offline.enforce_offline_env()
        offline.assert_offline_effective()
        state = store.private(root, folder=True)
        pin = onset.bank._pin(baseline)
        out = root / f"rt101-{suite}-{replica}"
        if verify is None:
            require(not os.path.lexists(out), "rt101u_exists")
        else:
            original = onset._sealed(out, onset.bank._pin(verify))
        directory = root / "assets" / "asr37" / "rnnte"
        parent = root / ("ft97-" + suite)
        saved = onset._sealed(parent, pin)
        identity, before = _context(directory)
        rows, info = _inventory(root, suite, pin)
        header = encode((identity, info))
        if verify is None:
            data = compute.compute(directory, rows)
        else:
            data = store.record(original[1], "rt101u_parse")["observations"]
        compute.validate(data, rows)
        del rows
        raw = encode(_receipt(replica, identity, info, data))
        require(len(raw) < store.LIMIT, "rt101u_size")
        seal = sha(raw)
        if verify is not None:
            require(seal == verify and raw == original[1], "rt101u_rebuild")
        renewed, current = _inventory(root, suite, pin)
        compute.validate(data, renewed)
        context, after = _context(directory)
        require(
            header == encode((identity, info)) == encode((context, current))
            and before == after
            and saved == onset._sealed(parent, pin)
            and os.path.samestat(state, store.private(root, folder=True)),
            "rt101u_changed",
        )
        if verify is None:
            store.store_new(root, out, {onset.SUMMARY: raw})
        else:
            require(original == onset._sealed(out, verify), "rt101u_changed")
        require(onset._sealed(out, seal)[1] == raw, "rt101u_saved")
        return seal
    except (OSError, ImportError, *BAD):
        raise Invalid("rt101u_invalid") from None


def main(argv=None):
    mask = os.umask(0o077)
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("suite", choices=sorted(onset.SUITES))
        p.add_argument("baseline")
        p.add_argument("replica", type=int, choices=(1, 2))
        p.add_argument("--verify", action="append")
        args = p.parse_args(argv)
        [check] = args.verify or [None]
        print(run(args.root, args.suite, args.baseline, args.replica, check))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("rt101u_invalid", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())

"""HF402. Offline paired history experiment, exclusively on sealed synthetic inputs."""

from pathlib import Path
import os
import re
import sys

import numpy as np

import continuity_twins as twins
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import quiet_onsets as q
import quiet_follow as f

PLAN = "cb594ab66bc4fcfb3b9428defc2ebace48b2d553ff863f64f3adb30209cb0c69"
CODE = (
    "continuity_twins.py",
    "continuity_score.py",
    "continuity_run.py",
    "quiet_twins.py",
    "quiet_follow.py",
    "CONTINUITY_TWINS.md",
    "profile_stage.py",
    "late_pressure.py",
    "hybrid_run.py",
)
ORDERS = ("forward", "reverse")


def source():
    info = q.source()
    require(
        exp.digest(exp.LAB / CODE[5]) == PLAN
        and f.QD6 == "21b24f7a1d2a79b1ec030c548736695d5b739eb77eaccf1a6e86b40293ec7f61"
        and q.QD5 == "674717ecf7ff4678811a6d40f96467c3603af36a7df882f4350f7dd1f351b01e",
        "hf402_plan",
    )
    for rel in CODE:
        p = exp.LAB / rel
        require(p.resolve(strict=True) == p, "hf402_file")
        info["runners"][p.relative_to(exp.ROOT).as_posix()] = exp.digest(p)
    for name in (
        "tests/room_pipeline/watchdog/twins.rs",
        "src/hw/onnx/wake.rs",
        "src/hw/onnx/mod.rs",
    ):
        p = exp.ROOT / "crates" / "nexa-audiod" / name
        info["runners"][p.relative_to(exp.ROOT).as_posix()] = exp.digest(p)
    return info


def _inputs(root):
    import onnxruntime as ort
    from onnxruntime.capi import onnxruntime_pybind11_state

    ort.disable_telemetry_events()
    binding = Path(onnxruntime_pybind11_state.__file__).resolve(strict=True)
    src = source()
    a = root / "rc38qd5r1.json"
    b = root / "rc38qd6r1.json"
    refs = f.reference(a, b, src)
    require(len(refs) == 421 and len(list(f.witnesses(refs))) == 4, "hf402_qd6")
    rt = q.sealed.parse(q.sealed.pinned(b, f.QD6))["qd5_runtime"]
    assets = root / "assets"
    pins, silero = q.t.models(assets)
    require(
        ort.__version__ == q.t.ORT == rt["onnxruntime"]
        and np.__version__ == rt["numpy"]
        and exp.digest(binding) == rt["binding_sha256"]
        and rt["models"] == {p.name: key for p, key in pins.items()}
        and q.t.GATES
        == {"primary": float(np.float32(0.4)), "probe": float(np.float32(0.9))},
        "hf402_models",
    )
    refs = f.voices(root)
    cases = twins.validate(refs)
    files = {p.name: p for p in (*pins, a, b, binding)}
    files.update(
        {
            v.row["id"]: root / v.row["id"].split("-")[0] / (v.row["id"] + ".wav")
            for v in refs
        }
    )
    digests = {
        str(p.relative_to(root)) if p.is_relative_to(root) else p.name: exp.digest(p)
        for p in files.values()
    }
    identity = dict(
        source=src,
        runtime=rt,
        gates=q.t.GATES,
        qd5=q.QD5,
        qd6=f.QD6,
        plan=PLAN,
        inputs=sha(encode([(k, sha(x)) for k, x in cases.items()])),
        assets=digests,
    )
    return cases, identity, (files, exp.stamps(files), pins, binding, silero)


def _unchanged(root, identity, live):
    files, stamps, pins, binding, _ = live
    require(
        identity["source"] == source()
        and exp.stamps(files) == stamps
        and q.t.models(root / "assets")[0] == pins
        and exp.digest(binding) == identity["runtime"]["binding_sha256"]
        and exp.digest(root / "rc38qd5r1.json") == q.QD5
        and exp.digest(root / "rc38qd6r1.json") == f.QD6,
        "hf402_mutated",
    )


def document(cases, identity, direction, *, workers=None, saved=None):
    import continuity_score

    require(direction in ORDERS, "hf402_order")
    cells, rows = twins.measure(
        cases, direction == "reverse", workers=workers, saved=saved
    )
    report = continuity_score.report(cells)
    require(
        report["n"] == 104 and report["pairs"] == 52 and type(report["veto"]) is list,
        "hf402_population",
    )
    normal = rows if direction == "forward" else rows[::-1]
    digest = sha(encode(normal))
    return dict(
        schema="hf402-continuity-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        identity=identity,
        order=direction,
        normalized_sha256=digest,
        reports=report,
        rows=rows,
    )


def run(root, series, direction, pins):
    require(
        type(series) is str
        and re.fullmatch("[a-z][a-z0-9]{0,22}", series)
        and all(type(p) is str and re.fullmatch("[a-f0-9]{64}", p) for p in pins)
        and (
            (direction is None and len(pins) == 2)
            or (direction in ORDERS and len(pins) <= 1)
        ),
        "hf402_args",
    )
    folder = root / f"hf402-{series}"
    stamps = {p: store.private(p, folder=True) for p in (root, folder)}

    def target(order):
        require(
            all(
                os.path.samestat(store.private(p, folder=True), info)
                for p, info in stamps.items()
            ),
            "hf402_directory",
        )
        return folder / (order + ".json")

    cases, meta, state = _inputs(root)

    def verify(order, pin):
        raw = store.locked(target(order), pin)
        old = store.record(raw, "hf402_json")
        require(type(old) is dict and "rows" in old, "hf402_receipt")
        fresh = document(cases, meta, order, saved=old["rows"])
        require(raw == encode(fresh), "hf402_verify")
        return fresh

    if direction is None:
        first, second = (
            verify(order, p) for order, p in zip(ORDERS, pins, strict=True)
        )
        require(
            first["normalized_sha256"] == second["normalized_sha256"]
            and encode(first["rows"]) == encode(second["rows"][::-1])
            and encode(first["reports"]) == encode(second["reports"]),
            "hf402_repeat",
        )
        result = first["normalized_sha256"]
    elif pins:
        verify(direction, pins[0])
        result = pins[0]
    else:
        require(not os.path.lexists(target(direction)), "hf402_occupied")
        _, stream, heads, *_ = q.t.q.qf.load_models(root / "assets")
        worker = q.t.q.qf.contrast.session(state[-1]), stream, heads
        raw = encode(document(cases, meta, direction, workers=worker))
        require(len(raw) <= store.LIMIT, "hf402_limit")
        _unchanged(root, meta, state)
        store.publish(target(direction), raw)
        result = sha(raw)
        verify(direction, result)
    _unchanged(root, meta, state)
    return result


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--series", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--order", choices=ORDERS)
    mode.add_argument("--compare", nargs=2)
    p.add_argument("--verify", action="append")
    old = os.umask(0o077)
    try:
        opts = p.parse_args(argv)
        require(
            not (opts.compare and opts.verify)
            and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and all(
                os.environ.get(k) == "1"
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            ),
            "hf402_environment",
        )
        print(
            run(opts.root, opts.series, opts.order, opts.compare or opts.verify or [])
        )
        return 0
    except Exception:
        print("HF402 run failed", file=sys.stderr)
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    raise SystemExit(main())

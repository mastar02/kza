"""CV163. Seal a synthetic crop manifest or run one offline CT2 traversal.

The launcher owns the CUDA 0 lease. Verification does not instantiate a model.
Only the previously authenticated LP159-Q data and WT102 exports are accepted.
No media path, user prompt or home service is an input.
"""

import os
from pathlib import Path
import sys

import ct2_run as read
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import leading_inputs as inputs
import leading_score as observer
import onset_evidence as ft97
import profile_stage as store
import voice_design_bank as bank

EXPORTED = "3568e1b9891c79baa7642d98b76c02fa07eb054d5f5fca485c35961ade03be6f"
FLAGS = dict(
    synthetic_only=True,
    independent_validation=False,
    physical_actions_measured=False,
    production_authorized_by_report=False,
    eos_observed=False,
)
SCHEDULE = (
    ("forward", "base"),
    ("forward", "wla1"),
    ("forward", "wla2"),
    ("reverse", "wla2"),
    ("reverse", "wla1"),
    ("reverse", "base"),
)


def _suite(suite):
    # The overlay pins and FT97 pins refer to different artifacts.
    require(
        type(suite) is str
        and suite in inputs.PINS
        and suite in inputs.replay.PINS
        and suite in ("ba1", "vd54", "vd86"),
        "cv163r_suite",
    )
    return suite


def destination(root, suite, order, arm):
    _suite(suite)
    require(
        type(order) is type(arm) is str and (order, arm) in SCHEDULE, "cv163r_schedule"
    )
    return root / f"cv163-{suite}-{order}-{arm}"


def _source():
    lab = inputs.replay.LAB
    require(
        Path(__file__).resolve() == lab / "leading_reads.py"
        and all(
            Path(m.__file__).resolve() == lab / (m.__name__ + ".py")
            for m in (inputs, observer)
        )
        and Path(read.__file__).resolve() == exp.LAB / "ct2_run.py"
        and read.reads is inputs.ct2_reads
        and read.ft97 is inputs.replay.ft97 is ft97
        and observer.sealed_wire is inputs.replay.wire
        and observer.VIEWS == inputs.VIEWS == ("native", "early", "bounded")
        and read.SCHEDULE == SCHEDULE
        and encode(read.FLAGS) == encode(FLAGS),
        "cv163r_source",
    )
    return {
        name: exp.digest(lab / name)
        for name in ("leading_reads.py", "leading_score.py", "leading_report.py")
    }


def _scope(root, suite):
    local, metadata = inputs._scope(root, suite)
    engine, weights = read._scope(root, suite, inputs.replay.PINS[suite], EXPORTED)
    require(
        metadata["synthetic_only"] is True
        and metadata["production_authorized_by_report"] is False
        and metadata["ft97"] == weights["baseline"] == inputs.replay.PINS[suite]
        and weights["suite"] == metadata["suite"] == suite
        and weights["exported"] == EXPORTED
        and weights["source"]["checkout"] == inputs.replay.ANCHOR,
        "cv163r_identity",
    )
    return (local, engine), dict(driver=_source(), capture=metadata, reader=weights)


def _body(suite, identity, columns, data):
    slots, pcm, layout = data
    observer._grid(slots, pcm, layout)
    read.reads._plan(pcm, "forward")
    index = read._columns(suite, slots, pcm, layout, {})
    require(
        index["unique"] == columns["unique"]
        and index["slots"] == columns["slots"]
        and index["layout"] == columns["layout_sha256"]
        and index["order_sha"] == columns["order_sha256"]
        and columns["views"] == list(inputs.VIEWS)
        and type(columns["extra_frames_observed"]) is int
        and columns["extra_frames_observed"] == 0
        and type(columns["score_frames_observed"]) is int
        and columns["score_frames_observed"]
        == sum(
            e["clip"]["end"] // inputs.lead.FRAME
            for e in layout
            if e["clip"] is not None
        ),
        "cv163r_index",
    )
    return encode(
        dict(
            schema="nexa-synthetic-cv163-geometry-v1",
            **FLAGS,
            suite=suite,
            identity=identity,
            positions=index["positions"],
            columns=columns,
        )
    )


def _inventory(root, suite):
    scope = _scope(root, suite)
    (stamp, metadata), columns, data = inputs.inventory(root, suite)
    require(
        stamp == scope[0][0] and encode(metadata) == encode(scope[1]["capture"]),
        "cv163r_capture",
    )
    raw = _body(suite, scope[1], columns, data)
    require(len(raw) < store.LIMIT, "cv163r_size")
    return scope, columns, data, raw


def _stable(root, suite, inventory):
    scope, columns, data, raw = inventory
    require(
        _body(suite, scope[1], columns, data) == raw and _scope(root, suite) == scope,
        "cv163r_drift",
    )


def _manifest(root, suite):
    return root / ("cv163-geometry-" + _suite(suite))


def _publish(root, path, raw, old):
    seal = sha(raw)
    if old is None:
        require(len(raw) < store.LIMIT, "cv163r_size")
        store.store_new(root, path, {ft97.SUMMARY: raw})
    result = ft97._sealed(path, seal)
    require(result[1] == raw and (old is None or result == old), "cv163r_saved")
    return seal


def _prior(path, verify):
    if verify is not None:
        return ft97._sealed(path, bank._pin(verify))
    require(not os.path.lexists(path), "cv163r_exists")
    return None


def preflight(root, suite, verify=None):
    out = _manifest(root, suite)
    store.private(root, folder=True)
    old = _prior(out, verify)
    inventory = _inventory(root, suite)
    raw = inventory[-1]
    _stable(root, suite, inventory)
    return _publish(root, out, raw, old)


def open_input(root, suite, pin):
    path = _manifest(root, suite)
    stamp, raw = ft97._sealed(path, bank._pin(pin))
    inventory = _inventory(root, suite)
    require(raw == inventory[-1], "cv163r_manifest")
    return stamp, inventory


def confirm(root, suite, pin, stamp, inventory):
    _stable(root, suite, inventory)
    require(
        ft97._sealed(_manifest(root, suite), bank._pin(pin)) == (stamp, inventory[-1]),
        "cv163r_changed",
    )


def _tape(inventory, order, arm, rows, telemetry):
    scope, columns, (_, pcm, _), raw = inventory
    read._check(rows, telemetry, pcm, order)
    weights = scope[1]["reader"]
    return encode(
        dict(
            schema="nexa-synthetic-cv163-read-v1",
            **FLAGS,
            suite=weights["suite"],
            geometry=sha(raw),
            unique=columns["unique"],
            order=order,
            arm=arm,
            model=weights["binaries"][arm],
            rows=rows,
            telemetry=telemetry,
        )
    )


def readback(root, suite, inventory, order, arm, pin):
    path = destination(root, suite, order, arm)
    stamp, raw = ft97._sealed(path, bank._pin(pin))
    doc = store.record(raw, "cv163r_tape")
    require(type(doc) is dict and {"rows", "telemetry"} <= doc.keys(), "cv163r_tape")
    rows, telemetry = doc["rows"], doc["telemetry"]
    require(_tape(inventory, order, arm, rows, telemetry) == raw, "cv163r_binding")
    return stamp, rows, telemetry


def run(root: Path, suite, geometry=None, order=None, arm=None, verify=None):
    if geometry is order is arm is None:
        return preflight(root, suite, verify)
    out = destination(root, suite, order, arm)
    store.private(root, folder=True)
    old = _prior(out, verify)
    stamp, inventory = open_input(root, suite, geometry)
    if old is None:
        rows, telemetry = read._acquire(root, inventory[2][1], order, arm)
        raw = _tape(inventory, order, arm, rows, telemetry)
    else:
        seen, _, _ = readback(root, suite, inventory, order, arm, verify)
        require(seen == old[0], "cv163r_replaced")
        raw = old[1]
    confirm(root, suite, geometry, stamp, inventory)
    return _publish(root, out, raw, old)


def main(argv=None):
    mask = os.umask(0o077)
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("suite")
        p.add_argument("traversal", nargs="*", metavar="INPUT_ORDER_ARM")
        p.add_argument("--verify", action="append")
        args = p.parse_args(argv)
        [verify] = args.verify or [None]
        require(len(args.traversal) in (0, 3), "cv163r_options")
        print(run(args.root, args.suite, *args.traversal, verify=verify))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("cv163r_invalid", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())

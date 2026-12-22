"""CV163. Join exactly six sealed CT2 tapes with the inert FT58-I2 proposal router."""

import os
from pathlib import Path
import sys

import ct2_report as comparison
from experiment import require
from hybrid_run import encode, sha
import leading_reads as runs


def _tapes(root, suite, inventory, pins):
    tapes = {order: {} for order in runs.read.ORDERS}
    telemetry = {order: {} for order in runs.read.ORDERS}
    stamps = []
    require(tuple(pins) == runs.SCHEDULE, "cv163u_order")
    for (order, arm), pin in pins.items():
        stamp, rows, gpu = runs.readback(root, suite, inventory, order, arm, pin)
        tapes[order][arm] = rows
        telemetry[order][arm] = gpu
        stamps.append(stamp)
    return stamps, tapes, telemetry


def _totals(panel, columns, costs, suite):
    require(
        panel["slots"] == columns["slots"] == panel["cohorts"]["all"]
        and panel["room_scored"] is (suite == "ba1")
        and panel["functional_success_measured"] is False
        and all(panel[k] is v for k, v in runs.FLAGS.items())
        and costs["n"] == columns["unique"]
        and all(
            panel[o]["by_view"][v][a]["all"]["n"] == panel["slots"]
            and panel[o]["by_view"][v][a]["all"]["target_eligible"]
            == (panel["cohorts"]["request"] if suite == "ba1" else 0)
            for o, a in runs.SCHEDULE
            for v in runs.inputs.VIEWS
        ),
        "cv163u_totals",
    )


def _restore(root, binary, suite, geometry, pins):
    require(
        comparison.read is runs.read
        and Path(comparison.__file__).resolve() == runs.exp.LAB / "ct2_report.py"
        and Path(__file__).resolve() == runs.inputs.replay.LAB / "leading_report.py"
        and comparison.link.route.router._target(binary, comparison.BINARY)[0]
        == runs.inputs.replay.ANCHOR,
        "cv163u_source",
    )
    target = comparison.link.route.router._target(binary, comparison.BINARY)
    require(
        runs.read.export.run(root, verify=runs.EXPORTED) == runs.EXPORTED,
        "cv163u_export",
    )
    stamp, inventory = runs.open_input(root, suite, geometry)
    scope, columns, (slots, pcm, layout), _ = inventory
    require(target[0] == scope[1]["reader"]["source"]["checkout"], "cv163u_target")
    stamps, tapes, telemetry = _tapes(root, suite, inventory, pins)
    proof = comparison._proof(tapes, telemetry, pins)
    receipts = comparison.link.inspect(root, binary, comparison.BINARY, pcm, tapes)
    before = sha(encode(receipts))
    panel = runs.observer.report(suite, slots, pcm, layout, tapes, receipts)
    costs = comparison.costs.report(pcm, tapes)
    _totals(panel, columns, costs, suite)
    require(
        before == sha(encode(receipts))
        and proof == comparison._proof(tapes, telemetry, pins)
        and comparison.link.route.router._target(binary, comparison.BINARY) == target
        and all(
            runs.ft97._sealed(runs.destination(root, suite, o, a), pin)[0] == initial
            for ((o, a), pin), initial in zip(pins.items(), stamps, strict=True)
        ),
        "cv163u_drift",
    )
    runs.confirm(root, suite, geometry, stamp, inventory)
    return dict(
        schema="nexa-synthetic-cv163-report-v1",
        **runs.FLAGS,
        suite=suite,
        geometry=geometry,
        columns=columns,
        identity=scope[1],
        repeats_are_independent=False,
        functional_success_measured=False,
        room_scored=suite == "ba1",
        results_are_proposals=True,
        binary=comparison.BINARY,
        distinct_texts=len(receipts),
        receipts=before,
        inputs=[dict(order=o, arm=a, tape=pin) for (o, a), pin in pins.items()],
        costs=costs,
        telemetry=telemetry,
        paired=panel,
    )


def run(root: Path, binary: Path, suite, geometry, tapes, verify=None):
    pins = comparison._pins(tapes)
    runs.store.private(root, folder=True)
    out = root / ("cv163-comparison-" + runs._suite(suite))
    old = runs._prior(out, verify)
    raw = encode(_restore(root, binary, suite, runs.bank._pin(geometry), pins))
    return runs._publish(root, out, raw, old)


def main(argv=None):
    mask = os.umask(0o077)
    try:
        p = runs.exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("binary", type=Path)
        p.add_argument("suite")
        p.add_argument("geometry")
        p.add_argument("tapes", nargs=6)
        p.add_argument("--verify", action="append")
        args = p.parse_args(argv)
        [args.verify] = args.verify or [None]
        print(run(**vars(args)))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("cv163u_invalid", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())

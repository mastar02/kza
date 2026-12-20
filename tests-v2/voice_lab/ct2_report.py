"""WT102-U. Reproduce a complete paired comparison without CUDA or household I/O."""

import os
from pathlib import Path
import sys

import ct2_cost as costs
import ct2_link as link
import ct2_outcome as observer
import ct2_paired as paired
import ct2_run as read
import experiment as exp
from experiment import require
from fresh_transfer import BINARY
from hybrid_run import encode, sha
import onset_evidence as ft97
import profile_stage as store
import voice_design_bank as bank


def _pins(pins):
    require(type(pins) is list and len(pins) == 6, "wt102u_count")
    ordered = [bank._pin(x) for x in pins]
    require(len(set(ordered)) == 6, "wt102u_duplicate")
    return dict(zip(read.SCHEDULE, ordered, strict=True))


def _tapes(root, metadata, columns, pcm, pins):
    samples = {o: {} for o in read.ORDERS}
    telemetry = {o: {} for o in read.ORDERS}
    stamps = []
    for (order, arm), pin in pins.items():
        stamp, rows, gpu = read.readback(root, metadata, columns, pcm, order, arm, pin)
        stamps.append(stamp)
        samples[order][arm] = rows
        telemetry[order][arm] = gpu
    return stamps, samples, telemetry


def _proof(tapes, telemetry, pins):
    # Bind returned rows and telemetry across scoring, without
    # serializing six tapes into one monolithic buffer.
    return [
        sha(encode([tapes[o][a], telemetry[o][a], pin])) for (o, a), pin in pins.items()
    ]


def _restore(root, binary, suite, baseline, exported, pins):
    require(
        read.FLAGS["synthetic_only"] is True
        and all(
            read.FLAGS[k] is False
            for k in (
                "independent_validation",
                "physical_actions_measured",
                "production_authorized_by_report",
                "eos_observed",
            )
        ),
        "wt102u_scope",
    )
    require(read.export.run(root, verify=exported) == exported, "wt102u_model")
    scope, columns, data = read.inventory(root, suite, baseline, exported)
    slots, pcm, layout, overlap = data
    metadata = scope[1]
    before, tapes, telemetry = _tapes(root, metadata, columns, pcm, pins)
    initial = _proof(tapes, telemetry, pins)
    target = link.route.router._target(binary, BINARY)
    require(target[0] == metadata["source"]["checkout"], "wt102u_target")
    receipts = link.inspect(root, binary, BINARY, pcm, tapes)
    evidence = sha(encode(receipts))
    cells = observer.observe(suite, slots, pcm, layout, tapes, receipts)
    panel = paired.report(suite, slots, cells)
    costs_by_signal = costs.report(pcm, tapes)
    require(
        panel["slots"] == columns["slots"]
        and costs_by_signal["n"] == columns["unique"]
        and observer.FIELDS == paired.FIELDS
        and all(
            panel[o]["by_view"][v][a]["all"]["n"] == len(slots)
            and panel[o]["by_view"][v][a]["all"]["target_eligible"]
            == (panel["cohorts"]["request"] if suite == "ba1" else 0)
            for o in read.ORDERS
            for a in read.ARMS
            for v in observer.VIEWS
        ),
        "wt102u_totals",
    )
    require(
        initial == _proof(tapes, telemetry, pins)
        and evidence == sha(encode(receipts))
        and columns == read._columns(suite, *data)
        and scope == read._scope(root, suite, baseline, exported)
        and target == link.route.router._target(binary, BINARY)
        and all(
            ft97._sealed(read.destination(root, suite, o, a), pin)[0] == stamp
            for ((o, a), pin), stamp in zip(pins.items(), before, strict=True)
        ),
        "wt102u_drift",
    )
    return dict(
        schema="nexa-synthetic-wt102-comparison-v1",
        **read.FLAGS,
        **metadata,
        **columns,
        repeats_are_independent=False,
        functional_success_measured=False,
        room_scored=suite == "ba1",
        results_are_proposals=True,
        binary=BINARY,
        distinct_texts=len(receipts),
        receipts=evidence,
        inputs=[dict(order=o, arm=a, tape=pin) for (o, a), pin in pins.items()],
        training_overlap=overlap,
        costs=costs_by_signal,
        telemetry=telemetry,
        paired=panel,
    )


def run(root: Path, binary: Path, suite, baseline, exported, tapes, verify=None):
    pins = _pins(tapes)
    read.destination(root, suite, *read.SCHEDULE[0])
    store.private(root, folder=True)
    out = root / ("wt102-comparison-" + suite)
    if verify is not None:
        previous = ft97._sealed(out, bank._pin(verify))
    else:
        require(not os.path.lexists(out), "wt102u_exists")
    raw = encode(_restore(root, binary, suite, baseline, exported, pins))
    require(len(raw) < store.LIMIT, "wt102u_size")
    seal = sha(raw)
    if verify is not None:
        require(
            verify == seal and previous == ft97._sealed(out, verify), "wt102u_recheck"
        )
    else:
        store.store_new(root, out, {ft97.SUMMARY: raw})
    require(ft97._sealed(out, seal)[1] == raw, "wt102u_saved")
    return seal


def main(argv=None):
    mask = os.umask(0o077)
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        p.add_argument("binary", type=Path)
        p.add_argument("suite")
        p.add_argument("baseline")
        p.add_argument("exported")
        p.add_argument("tapes", nargs=6)
        p.add_argument("--verify", action="append")
        args = p.parse_args(argv)
        [args.verify] = args.verify or [None]
        print(run(**vars(args)))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("wt102u_invalid", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())

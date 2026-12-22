"""LP284. Four synthetic prefix lengths, two CPU orders and an inert router."""

import os
from pathlib import Path
import sys

import edge_compare as compare
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import soft_capture as capture

PLAN = "e1bc38bc5e57b1005c300ffb30fcb6532e28dd3d985666ade2e5d196e13daf61"
lp = capture.margin.lp
NAMES = ("outer", "inner")
COLUMNS = tuple(f"{o}-{a}" for o, a in lp.reader.SCHEDULE)
sealed = capture.replay.ft97._sealed


def _source(root, binary, compute):
    control, source, margin_files = capture.margin._source(root, binary, compute)
    replay = capture.replay
    modules = (compare, compare.repeat, compare.ladder, capture, sys.modules[__name__])
    plan = replay.LAB / "SOFT_ATTACK.md"
    files = {Path(m.__file__).name: Path(m.__file__) for m in modules}
    files[plan.name] = plan
    require(
        compare.lp is lp
        and compare.ladder.scoring is lp.scoring
        and compare.acquisition is capture.margin
        and capture.bank.selector.ft97 is replay.ft97
        and capture.bank.selector.wire is replay.wire
        and capture.bank.selector.effects is replay.effects
        and source["runner"] == source["replay"]["driver"]
        and lp.reader.SCHEDULE == lp.cpu.SCHEDULE
        and COLUMNS == capture.margin.NAMES
        and len(files) == 6
        and all(
            f == f.resolve(strict=True) == replay.LAB / k for k, f in files.items()
        ),
        "lp284_files",
    )
    stamps = exp.stamps(files)
    fingerprints = {k: exp.digest(f) for k, f in files.items()}
    require(
        fingerprints[plan.name] == PLAN and stamps == exp.stamps(files),
        "lp284_plan",
    )
    identity = dict(
        source,
        protocol=PLAN,
        targets=capture.TARGETS,
        contrasts=capture.identities(),
        modules={**source["modules"], **margin_files, **fingerprints},
    )
    return (control, stamps, capture.snapshot(root)), identity


def _manifest(pair, drift):
    grids = {}
    for name, (groups, pcm, grid) in zip(NAMES, pair, strict=True):
        require(
            encode(capture.bank.fingerprint(groups, pcm)) == encode(grid),
            "lp284_inventory",
        )
        grids[name] = grid
    return dict(**grids, historical_drift=drift)


def inventory(root, binary, compute):
    state = _source(root, binary, compute)
    table = _manifest(*capture.inventory(root))
    require(_source(root, binary, compute) == state, "lp284_inputs")
    return sha(encode(table))


def _pins(raw):
    pins = lp.cpu._field(raw, "seals")
    require(
        type(pins) is dict
        and pins.keys() == set(NAMES)
        and all(
            type(item) is dict and item.keys() == set(COLUMNS) for item in pins.values()
        ),
        "lp284_seals",
    )
    return {k: tuple(lp.reader.bank._pin(pins[k][c]) for c in COLUMNS) for k in NAMES}


def _paths(folder):
    return {k: folder.with_name(f"{folder.name}-{k}") for k in NAMES}


def _acquire(root, header, folder, pair, pins):
    paths = _paths(folder)
    if pins is None:
        for base in paths.values():
            require(
                all(
                    not os.path.lexists(base.with_name(f"{base.name}-{c}"))
                    for c in COLUMNS
                ),
                "lp284_exists",
            )
    columns, seals, metrics = [], {}, {}
    for name, (_, pcm, _) in zip(NAMES, pair, strict=True):
        tapes, loads, peaks, saved = lp.cpu._traverse(
            root,
            dict(header, catalog=name),
            pcm,
            paths[name],
            () if pins is None else pins[name],
        )
        seals[name] = saved
        metrics[name] = dict(
            cost=lp.cpu.cost.report(pcm, tapes, loads),
            process_peak_kib=peaks,
        )
        columns.append((tapes, loads, peaks))
    return columns, seals, metrics


def run(root, binary, compute, inventory_pin, verify=None):
    require(type(compute) is str and compute in lp.cpu.COMPUTE, "lp284_compute")
    folder = root / f"lp284-{compute}"
    pin = lp.reader.bank._pin(inventory_pin)
    if verify is None:
        require(not os.path.lexists(folder), "lp284_exists")
        pins = None
    else:
        previous = sealed(folder, lp.reader.bank._pin(verify))
        pins = _pins(previous[1])
    state, source = _source(root, binary, compute)
    pair, drift = capture.inventory(root)
    table = _manifest(pair, drift)
    require(sha(encode(table)) == pin, "lp284_grid")
    header = dict(
        **lp.FLAGS,
        source=source,
        inventory=table,
        experiment="lp284",
        native_margins=["s0", "s3"],
        simulated_margins=["s1", "s2"],
        repeats_are_independent=False,
    )
    columns, seals, metrics = _acquire(root, header, folder, pair, pins)
    other = lp._evaluate(root, binary, *pair[0][:2], *columns[0])
    result = compare._score(root, binary, *pair, columns[0][0], columns[1][0], other)
    require(
        encode(metrics["outer"]["cost"]) == encode(other["cost"])
        and encode(_manifest(pair, drift)) == encode(table)
        and sha(encode(table)) == pin
        and _source(root, binary, compute) == (state, source),
        "lp284_recheck",
    )
    for name, path in _paths(folder).items():
        lp.cpu._check_files(path, seals[name])
    raw = encode(
        dict(
            schema="nexa-synthetic-lp284-v1",
            **header,
            seals=seals,
            measurements=metrics,
            rss_scope=other["rss_scope"],
            **result,
        )
    )
    receipt = sha(raw)
    if verify is None:
        lp.reader.store.store_new(root, folder, {capture.replay.SUMMARY: raw})
    else:
        require(verify == receipt and previous[1] == raw, "lp284_verify")
    require(sealed(folder, receipt)[1] == raw, "lp284_receipt")
    return receipt


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("compute", choices=lp.cpu.COMPUTE)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--inventory", action="store_true")
    task.add_argument("--grid")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        call = (args.root, args.binary, args.compute)
        if args.inventory:
            require(args.verify is None, "lp284_mode")
            result = inventory(*call)
        else:
            result = run(*call, args.grid, args.verify)
    except Exception as exc:
        allowed = {
            "lp284_scope",
            "lp284_root",
            "lp284_population",
            "lp284_span",
            "lp284_stream",
            "lp284_binary",
            "lp284_comparison",
            "lp284_changed",
            "lp284_files",
            "lp284_plan",
            "lp284_inventory",
            "lp284_inputs",
            "lp284_seals",
            "lp284_exists",
            "lp284_compute",
            "lp284_grid",
            "lp284_recheck",
            "lp284_verify",
            "lp284_receipt",
            "lp284_mode",
        }
        key = exc.args[0] if type(exc) is Invalid and len(exc.args) == 1 else None
        print(
            key if type(key) is str and key in allowed else "lp284_invalid",
            file=sys.stderr,
        )
        return 2
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""AR369. Compare twelve fixed .81 house batches over replicated synthetic signals.

The bank, arrival orders, metadata, and two passes of all three recognizers
are fixed before running any house. No device control, private capture or
network service is involved. Verification needs no runnable house binary.
"""

import os
from pathlib import Path
import sys

import array_admission as evidence
import array_effects as effects
import array_house as house
import array_house_exec as simulator
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from journey_inputs import git
import profile_stage as store
import voice_design_bank as bank

BUILD = "59300e57a7dd1a2b6c92c6b1b93eb52ec5642ff7"
CAPTURE = "3035d4c30e7e8882520a5ed32b4253b50a03b11462b329d68228954f92040723"
GRID = "0da9d4ac4ab34f20bc180f8a9b80deafd601d2430fbbf8922e1b51ea6b27b54d"
HOUSE = "21ff1c65303f8bdaf597965789b687170e93f5d7a456d7c3ff1e7062d3e7b3e0"
LAYOUT = "e034e28bc460af597e175024398bc55ec34e4f942f40f3b857633b1e936413ef"
FILES = tuple(
    f"{o}-{a}-{r}.jsonl"
    for o in ("forward", "reverse")
    for a in ("base", "wla1", "wla2")
    for r in ("winner", "witness")
)
SEQUENCE = FILES[:6] + FILES[6:][::-1]
REPORT = "summary.json"
INDEX = "index.json"
FOLDER = "ar369-house"
STATUS = dict(
    synthetic=True,
    physical_actions=False,
    private_recordings=False,
    measured_wall_clock=False,
    secondary_wake=False,
    mock_audio=True,
    winner_metadata=True,
    independent_recognition=False,
    simulated_delivery=True,
    origin_in_tie=False,
    replay_same_identity=True,
    semantic_query_check=False,
    fallback_on_missing_witness=True,
    release=81,
    cases=174,
    mixes=696,
    arrivals=1392,
    publications=224,
    unique_intervals=263,
)
SIZES = dict(
    all=696,
    actions=132,
    requests=204,
    queries=72,
    controls=492,
    implicit=36,
    explicit=96,
    off_here=12,
    negated=24,
    without_name=468,
    clear=174,
    gain=174,
    impact=174,
    tie=174,
)


def _source():
    source = exp.source()
    current = source["git"]
    paths = {"tests-v2/voice_lab/test_array_house_audit.py"}
    hashes = {}
    for name, mod in (
        ("array_admission", evidence),
        ("array_effects", effects),
        ("array_house", house),
        ("array_house_exec", simulator),
        ("array_admission_run", sys.modules[__name__]),
    ):
        p = exp.LAB / (name + ".py")
        require(Path(mod.__file__) == p == p.resolve(strict=True), "ar369_module")
        hashes[name] = exp.digest(p)
        paths.update(f"tests-v2/voice_lab/{prefix}{p.name}" for prefix in ("", "test_"))
    changes = git(
        exp.ROOT, "diff", "--no-renames", "--name-status", evidence.NATIVE, current
    ).splitlines()
    require(
        Path.cwd() == exp.ROOT
        and git(exp.ROOT, "merge-base", evidence.BASE, evidence.LAB) == evidence.BASE
        and git(exp.ROOT, "merge-base", evidence.LAB, BUILD) == evidence.LAB
        and git(exp.ROOT, "merge-base", BUILD, evidence.NATIVE) == BUILD
        and git(exp.ROOT, "merge-base", evidence.NATIVE, current) == evidence.NATIVE
        and len(changes) == len(paths)
        and set(changes) == {"A\t" + p for p in paths}
        and not git(
            exp.ROOT,
            "diff",
            "--name-only",
            evidence.BASE,
            current,
            "--",
            "crates/*/src",
            "workers",
            "Cargo.toml",
            "Cargo.lock",
        )
        and not git(
            exp.ROOT,
            "diff",
            "--name-only",
            BUILD,
            current,
            "--",
            "crates/nexa-brain",
            "crates/*/build.rs",
        )
        and exp.digest(exp.LAB / "ARRAY_ADMISSION.md") == evidence.PLAN
        and simulator.PIN == HOUSE
        and simulator.TEST == "synthetic_array_brain"
        and house.RECEIPTS == FILES
        and house.ORDERS == effects.ORDERS
        and house.ARMS == effects.ARMS
        and house.ROLES == effects.ROLES,
        "ar369_driver",
    )
    return dict(
        driver=current,
        build=BUILD,
        acquisition=evidence.NATIVE,
        modules=hashes,
        runners=source["runners"],
    )


def _check_grid(root, grid, context):
    layout = root / (evidence.history.PREFIX + "-layout") / REPORT
    store.locked(layout, LAYOUT)
    require(
        context["capture"] == CAPTURE == sha(encode(context["artifacts"]))
        and context["evidence"] == GRID == house._stamp(*grid)
        and context["release"] == evidence.BASE
        and context["lab"] == evidence.LAB
        and context["acquisition"] == evidence.NATIVE
        and context["audiod"] == evidence.PROCESS
        and context["plan"] == evidence.PLAN
        and context["metadata"] == sha(encode(grid[-1]))
        and sum(map(len, grid[-1])) == 224
        and len(grid[2]) == 263
        and len(grid[1]) == 1392,
        "ar369_evidence",
    )


def _counts(report):
    require(
        type(report) is dict
        and list(report) == [a + "-" + r for a in house.ARMS for r in house.ROLES],
        "ar369_report",
    )
    for cell in report.values():
        groups = cell["groups"]
        require(
            cell.keys() == {"groups", "veto"} and groups.keys() == SIZES.keys(),
            "ar369_groups",
        )
        for name, n in SIZES.items():
            row = groups[name]
            require(
                row.keys() == groups["all"].keys()
                and row["n"] == n
                and all(type(v) is int and 0 <= v <= n for v in row.values())
                and row["published"] + row["unpublished"] == n
                and row["hit_played"]
                <= row["hit"]
                <= row["published_both"]
                <= row["published"]
                and row["hit_single"]
                <= row["hit"]
                <= row["first_hit_any"]
                <= row["admitted"],
                "ar369_count",
            )
        total = groups["all"]
        require(
            encode(cell["veto"])
            == encode({k: total[k] for k in effects._VETO if total[k]}),
            "ar369_veto",
        )


def _bind(files, inputs, report, source, context):
    require(
        tuple(files) == tuple(inputs) == FILES
        and all(bank._pin(h) for h in inputs.values()),
        "ar369_files",
    )
    _counts(report)
    target = dict(binary=HOUSE, build=BUILD, test=simulator.TEST)
    slots = {}
    for i, k in enumerate(SEQUENCE):
        digest = sha(files[k])
        slots[k] = dict(
            n=224,
            batch=inputs[k],
            receipt=digest,
            binding=sha(encode([target, source, context, i, k, inputs[k], digest])),
        )
    files[REPORT] = encode(
        dict(
            schema="nexa-ar369-summary-v1",
            **STATUS,
            delta=context["delta"],
            results=report,
        )
    )
    files[INDEX] = encode(
        dict(
            schema="nexa-ar369-index-v1",
            **STATUS,
            target=target,
            source=source,
            inputs=context,
            layout=LAYOUT,
            order=list(SEQUENCE),
            slots=slots,
            outputs={k: sha(v) for k, v in files.items()},
        )
    )
    require(
        all(type(v) is bytes and 0 < len(v) <= store.LIMIT for v in files.values()),
        "ar369_size",
    )
    return files


def _build(root, source, grid, context, target, cache):
    if cache is None:
        binary, stamp = target

        def execute(body):
            return simulator.execute(root, binary, stamp, body)

        saved = None
    else:
        require(target is None, "ar369_mode")
        execute = None
        saved = {k: cache[k] for k in FILES}
    files, inputs, results = house.evaluate(*grid, execute, saved)
    cases, slots, _, _, metadata = grid
    report = effects.report(cases, slots, results, metadata)
    _check_grid(root, grid, context)
    return _bind(files, inputs, report, source, context)


def _stored(folder, pin):
    before = bank._snapshot(folder)
    require(before[1].keys() == {*FILES, REPORT, INDEX}, "ar369_inventory")
    raw = store.locked(folder / INDEX, bank._pin(pin))
    doc = store.record(raw, "ar369_index")
    outputs = doc["outputs"]
    require(
        doc["schema"] == "nexa-ar369-index-v1"
        and raw == encode(doc)
        and doc["order"] == list(SEQUENCE)
        and outputs.keys() == {*FILES, REPORT},
        "ar369_index",
    )
    files = {
        k: store.locked(folder / k, bank._pin(outputs[k])) for k in (*FILES, REPORT)
    }
    require(before == bank._snapshot(folder), "ar369_saved")
    return dict(files, **{INDEX: raw})


def _snapshot(root):
    return evidence._snapshot(root), bank._snapshot(
        root / (evidence.history.PREFIX + "-layout")
    )


def run(root: Path, *, verify=None):
    node = store.private(root, folder=True)
    out = root / FOLDER
    if verify is None:
        require(not os.path.lexists(out), "ar369_new")
        cache = None
        target = simulator.target()
    else:
        prior = bank._snapshot(out)
        cache = _stored(out, verify)
        target = None
    before = _snapshot(root)
    source = _source()
    grid, context = evidence.load(root, CAPTURE)
    _check_grid(root, grid, context)
    require(before == _snapshot(root), "ar369_inputs")
    files = _build(root, source, grid, context, target, cache)
    require(
        before == _snapshot(root)
        and source == _source()
        and os.path.samestat(node, store.private(root, folder=True)),
        "ar369_changed",
    )
    seal = sha(files[INDEX])
    if verify is None:
        require(target == simulator.target(), "ar369_binary")
        store.store_new(root, out, files)
    else:
        require(
            seal == verify and cache == files and prior == bank._snapshot(out),
            "ar369_replay",
        )
    require(_stored(out, seal) == files, "ar369_receipt")
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--acquire", action="count", default=0)
    modes.add_argument("--verify", action="append")
    old = os.umask(0o077)
    try:
        args = parser.parse_args(argv)
        [pin] = args.verify or [None]
        require(args.acquire == int(pin is None), "ar369_usage")
        print(run(args.root, verify=pin))
        return 0
    except (Exception, KeyboardInterrupt):
        print("AR369 measurement failed", file=sys.stderr)
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    raise SystemExit(main())

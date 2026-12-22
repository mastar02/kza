"""WK334. Replay a deliberately favorable wake hypothesis on synthetic FT63.

The index binds every condition, even when two scripts happen to be equal.
An audit reconstructs all joins without a test binary, GPU or model service.
"""

import argparse
import os
from pathlib import Path
import sys

import delivery_echo_run as echo
import delivery_lost_inputs as src
import delivery_signal_runs as saved
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import lost_delivery as lab
import lost_effects as score
import profile_stage as stage

TARGETS = {
    60: (
        "d32e6ea456f6402a0a3a295907f4c492d6e8b526",
        "3292119c3b14014558b395c7af53079cf8e543f185ef17f805a20f7b6f9599dd",
    ),
    81: (
        "6f5b40bb0336b8fb02f9acfe421ee48e657244c2",
        "d4c7aa06c14f9e0f7398fec229053bfee294ad35a58844c22d0eaaa73ec51af9",
    ),
}
BINARY = (
    "target/release/build/nexa-brain/90a37590fc6ba927/out/voice_lab-90a37590fc6ba927"
)
INDEX = "index.json"
TABLE = "summary.json"
FILES = (*lab.RECEIPTS, TABLE)
STATUS = dict(
    synthetic_only=True,
    diagnostic_only=True,
    independent_validation=False,
    production_authorized_by_report=False,
    physical_actions_measured=False,
    deadlines_observed=False,
    wake_assumed=True,
    queue_cost_measured=False,
    original_veto_retained=True,
    initial_trial_eligible=False,
    pilot=False,
)


def _identity(version):
    require(type(version) is int and version in TARGETS, "wk334_version")
    git, binary = TARGETS[version]
    return dict(version=version, git=git, binary=binary, test=echo.TEST, path=BINARY)


def _target(wt, version):
    meta = _identity(version)
    require(
        isinstance(wt, Path)
        and wt.is_absolute()
        and wt.resolve() == wt
        and wt != exp.ROOT,
        "wk334_target",
    )
    binary = wt / meta["path"]
    stamp = echo.runner._stamp(binary)
    require(
        echo._PATH.fullmatch(meta["path"])
        and echo.TEST == "echo63::synthetic_echo"
        and Path(echo.git(wt, "rev-parse", "--show-toplevel")) == wt
        and echo.git(wt, "rev-parse", "HEAD") == meta["git"]
        and not echo.git(wt, "status", "--porcelain", "--untracked-files=all")
        and exp.digest(binary) == meta["binary"]
        and echo.runner._stamp(binary) == stamp,
        "wk334_binary",
    )
    return binary, stamp


def _source():
    require(
        lab.ORDERS == score.ORDERS == src.lost_grid.ORDERS == ("forward", "reverse")
        and lab.ARMS
        == score.ARMS
        == (
            "base",
            "wla1",
            "wla2",
            "base_wla1",
            "base_wla2",
            "wla1_base",
            "wla2_base",
            "reference",
        )
        and len(FILES) == len(set(FILES)) == 17
        and exp.digest(exp.LAB / "LOST_DELIVERY.md") == src.PLAN,
        "wk334_protocol",
    )
    driver = src.source.revision(exp.ROOT)
    modules = (
        sys.modules[__name__],
        src,
        lab,
        score,
        exp,
        src.lost_grid,
        src.lost_grid.lost_words,
        src.source,
        src.lost_replay,
        src.fj,
        src.fj.fj,
        lab.transfer_score,
        echo,
        echo.inputs,
        echo.receipts,
        echo.runner,
        stage,
        saved,
        src.hybrid_run,
    )
    files = {}
    for module in modules:
        file = Path(module.__file__)
        require(
            file.resolve(strict=True) == file
            and file.parent == exp.LAB
            and file.name not in files,
            "wk334_code",
        )
        files[file.name] = exp.digest(file)
    return dict(driver=driver, modules=files)


def _binding(target, context, inputs, files):
    require(
        tuple(inputs) == tuple(files) == lab.RECEIPTS
        and all(saved.provenance.digest(p) for p in inputs.values()),
        "wk334_slots",
    )
    slots = {}
    for i, name in enumerate(lab.RECEIPTS):
        output = sha(files[name])
        binding = sha(encode([context, target, i, name, inputs[name], output]))
        slots[name] = dict(
            count=src.COUNT, batch=inputs[name], receipt=output, binding=binding
        )
    return slots


def _metrics(group):
    return (
        type(group) is int
        and group >= 0
        or type(group) is dict
        and bool(group)
        and all(type(k) is str and _metrics(v) for k, v in group.items())
    )


def _materialize(root, version, source, grid, vetoes, target, cache):
    if cache is None:
        binary, stamp = target

        def execute(body):
            return echo.execute(root, binary, stamp, body)

        stored = None
    else:
        require(target is None, "wk334_replay_mode")
        execute = None
        stored = {k: cache[k] for k in lab.RECEIPTS}
    files, inputs, scores = lab.evaluate(*grid, execute, stored)
    context = dict(
        plan=src.PLAN,
        matrix=src.MATRIX,
        inventory=src.INVENTORY,
        report=src.REPORT,
        overlap=src.OVERLAP,
    )
    meta = _identity(version)
    slots = _binding(meta, context, inputs, files)
    report = score.report(*grid[:2], scores)
    require(
        type(report) is dict
        and report.keys() == {"groups"}
        and type(report["groups"]) is dict
        and {"all", "new", "cancelled", "f02", "references", "controls"}
        <= report["groups"].keys()
        and _metrics(report)
        and all(v["lost_negation"] > 0 for v in vetoes.values())
        and set(vetoes) == {"wla1", "wla2"},
        "wk334_report",
    )
    files[TABLE] = encode(
        dict(**STATUS, version=version, original_vetoes=vetoes, **report)
    )
    header = dict(
        schema="nexa-wk334-simulated-house-v1",
        **STATUS,
        target=meta,
        source=source,
        inputs=context,
        slots=slots,
        order=list(lab.RECEIPTS),
        outputs={k: sha(v) for k, v in files.items()},
    )
    files[INDEX] = encode(header)
    require(
        set(files) == {INDEX, *FILES}
        and all(type(b) is bytes and 0 < len(b) <= stage.LIMIT for b in files.values()),
        "wk334_size",
    )
    return files


def _stored(folder, pin):
    return saved._stored(folder, pin, False, names=FILES)


def run(root, version, *, wt=None, verify=None):
    _identity(version)
    require(
        (verify is None and isinstance(wt, Path))
        or (wt is None and saved.provenance.digest(verify)),
        "wk334_mode",
    )
    node = stage.private(root, folder=True)
    folder = root / f"wk334-house-{version}"
    if verify is None:
        require(not os.path.lexists(folder), "wk334_new")
        cache = prior = None
        target = _target(wt, version)
    else:
        prior = src.files._snapshot(folder)
        cache = _stored(folder, verify)
        target = None
    before = src.snapshot(root)
    source = _source()
    grid, vetoes = src.load(root)
    require(before == src.snapshot(root), "wk334_inputs")
    files = _materialize(root, version, source, grid, vetoes, target, cache)
    require(
        before == src.snapshot(root)
        and source == _source()
        and os.path.samestat(node, stage.private(root, folder=True)),
        "wk334_change",
    )
    seal = sha(files[INDEX])
    if verify is None:
        require(target == _target(wt, version), "wk334_target_change")
        stage.store_new(root, folder, files)
    else:
        require(
            verify == seal and cache == files and prior == src.files._snapshot(folder),
            "wk334_replay",
        )
    require(_stored(folder, seal) == files, "wk334_integrity")
    return seal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("version", type=int, choices=tuple(TARGETS))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wt", type=Path)
    mode.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        receipt = run(args.root, args.version, wt=args.wt, verify=args.verify)
    except (
        OSError,
        RuntimeError,
        ValueError,
        LookupError,
        TypeError,
        ArithmeticError,
        AttributeError,
        exp.Invalid,
    ):
        print("WK334 failed", file=sys.stderr)
        return 2
    print(receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

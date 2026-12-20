"""SS120-U. Apply a fixed synthetic house to both passes of SS120-W.

Only the sealed, locally built echo63 libtest has an execution path. Verification
replays the joins and scores from the recorded receipts with no binary or GPU.
The outer digest and the eight slot bindings are required: FT63 itself cannot
distinguish two identical inputs in different trials. An untrusted replacement
for the external digest cannot establish which trial historically ran.
"""

import asyncio
import logging
import math
import os
from pathlib import Path
import sys
from types import MappingProxyType

import delivery_echo_run as echo
import delivery_signal_runs as runs
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import separation_echo as simulate
import separation_inputs as src
import separation_score as score
import separation_words as words
import voice_design_bank as bank

TARGET = MappingProxyType(
    dict(
        git="d32e6ea456f6402a0a3a295907f4c492d6e8b526",
        binary="3292119c3b14014558b395c7af53079cf8e543f185ef17f805a20f7b6f9599dd",
        path="target/release/build/nexa-brain/90a37590fc6ba927/out/voice_lab-90a37590fc6ba927",
        test="echo63::synthetic_echo",
    )
)
# SS120-M emits these six flags. Only the outer index has pilot and
# initial_trial_eligible. Never silently accept them in the score itself.
_STATUS = MappingProxyType(
    dict(
        synthetic_only=True,
        diagnostic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        deadlines_observed=False,
    )
)
OUT = "ss120-house"
TABLE = "summary.json"
INDEX = "index.json"
SLOTS = tuple((order, arm) for order in words.ORDERS for arm in src.ARMS)
RECEIPTS = tuple(f"{order}-{arm}.jsonl" for order, arm in SLOTS)
FILES = (*RECEIPTS, TABLE)


def _directory(path):
    try:
        return (
            isinstance(path, Path)
            and path.is_absolute()
            and path.is_dir()
            and path == path.resolve(strict=True)
        )
    except (RuntimeError, OSError, ValueError):
        return False


def _target(wt):
    require(
        _directory(wt)
        and exp.ROOT != wt
        and echo.TEST == TARGET["test"]
        and echo._PATH.fullmatch(TARGET["path"]),
        "ss120u_target",
    )
    binary = wt / TARGET["path"]
    require(binary.is_file(), "ss120u_build")
    stamp = echo.runner._stamp(binary)
    require(
        Path(echo.git(wt, "rev-parse", "--show-toplevel")) == wt
        and echo.git(wt, "rev-parse", "HEAD") == TARGET["git"]
        and not echo.git(wt, "status", "--porcelain", "--untracked-files=all")
        and exp.digest(binary) == TARGET["binary"]
        and echo.runner._stamp(binary) == stamp,
        "ss120u_build",
    )
    return binary, stamp


def _source():
    require(
        simulate.ARMS == score.ARMS == words.ARMS == src.ARMS
        and simulate.ORDERS == score.ORDERS == words.ORDERS == ("forward", "reverse")
        and exp.digest(exp.LAB / "SEPARATION_REPLAY.md") == src.PLAN,
        "ss120u_protocol",
    )
    identity, code = runs._source()
    for mod in (
        src,
        words,
        score,
        simulate,
        score.tables,
        score.effects,
        score.fj,
        score.words,
        echo,
        echo.receipts,
        echo.runner,
        sys.modules[__name__],
    ):
        file = Path(mod.__file__).resolve()
        require(file.parent == exp.LAB and file.is_file(), "ss120u_path")
        code[file.name] = exp.digest(file)
    return dict(identity=identity, code=code)


def _snapshot(root):
    return (src._stamps(root), bank._snapshot(root / src.OUT), _source())


def _stored(folder, pin):
    return runs._stored(folder, pin, False, names=FILES)


def _bindings(pin, grid, files, inputs):
    """Bind name, sequence, evidence and all clip metadata outside FT63."""
    require(type(grid) is tuple and len(grid) == 3, "ss120u_sequence")
    cases, clips, passes = grid
    require(
        type(inputs) is type(files) is dict
        and tuple(inputs) == tuple(files) == RECEIPTS,
        "ss120u_slots",
    )
    # Only the cases span all BA1 positions. Each arm has its own ordered
    # subset. SS120-W has already restored both reads to that canonical order.
    require(
        type(cases) is dict
        and len(cases) == 1204
        and type(clips) is dict
        and tuple(clips) == src.ARMS
        and all(
            type(group) is dict and len(group) == n
            for group, n in zip(clips.values(), src.SIZES, strict=True)
        )
        and type(passes) is dict
        and tuple(passes) == words.ORDERS
        and all(type(p) is dict and tuple(p) == src.ARMS for p in passes.values()),
        "ss120u_sequence",
    )
    result = {}
    for i, (name, (order, arm)) in enumerate(zip(RECEIPTS, SLOTS, strict=True)):
        keys = list(clips[arm])
        require(
            type(passes[order][arm]) is dict
            and keys
            == list(passes[order][arm])
            == [k for k in cases if k in clips[arm]],
            "ss120u_sequence",
        )
        if order == "reverse":
            keys.reverse()
        positions = sha(
            encode([(k, cases[k], clips[arm][k], passes[order][arm][k]) for k in keys])
        )
        result[name] = dict(
            count=len(keys),
            batch=inputs[name],
            positions=positions,
            binding=sha(
                encode([pin, i, order, arm, positions, inputs[name], sha(files[name])])
            ),
        )
    return result


def _metrics(value):
    # SS120-M groups contain only counts and optional rates. Boolean flags
    # are confined to the top level, even under an unrecognized name.
    if type(value) is dict:
        return all(type(k) is str and _metrics(v) for k, v in value.items())
    return (type(value) is int and value >= 0) or (
        type(value) is float and math.isfinite(value) and value >= 0
    )


def _materialize(root, pin, grid, source, target, cached):
    if cached is None:
        binary, stamp = target

        def execute(body):
            return echo.execute(root, binary, stamp, body)

        stored = None
    else:
        stored = {k: cached[k] for k in RECEIPTS}
        execute = None
    files, inputs, scores = simulate.evaluate(*grid, execute, stored)
    slots = _bindings(pin, grid, files, inputs)
    report = score.report(*grid, scores)
    require(
        type(report) is dict
        and report.keys() == _STATUS.keys() | {"groups"}
        and all(report[k] is flag for k, flag in _STATUS.items())
        and type(report["groups"]) is dict
        and "all" in report["groups"]
        and all(
            type(group) is dict
            and group.keys() == {"scheduled", "requests", "controls", "unnamed", "arms"}
            and type(group["scheduled"]) is int
            and type(group["arms"]) is dict
            and group["arms"].keys() == set(src.ARMS)
            for group in report["groups"].values()
        )
        and report["groups"]["all"]["scheduled"] == len(grid[0])
        and _metrics(report["groups"]),
        "ss120u_status",
    )
    files[TABLE] = encode(report)
    header = dict(
        schema="nexa-ss120-house-v1",
        pilot=False,
        initial_trial_eligible=False,
        **_STATUS,
        target=dict(TARGET),
        source=source,
        plan=src.PLAN,
        inputs=words.GRID,
        asr=pin,
        slots=slots,
        slot_order=list(RECEIPTS),
        outputs={k: sha(v) for k, v in files.items()},
    )
    files[INDEX] = encode(header)
    require(
        set(files) == {INDEX, *FILES}
        and all(0 < len(b) <= stage.LIMIT for b in files.values()),
        "ss120u_volume",
    )
    return files


def run(root, pin, *, wt=None, verify=None):
    require(
        _directory(root) and runs.provenance.digest(pin),
        "ss120u_root",
    )
    require(
        (verify is None and isinstance(wt, Path))
        or (wt is None and runs.provenance.digest(verify)),
        "ss120u_mode",
    )
    node = stage.private(root, folder=True)
    folder = root / OUT
    if verify is None:
        require(not os.path.lexists(folder), "ss120u_new")
        cached = prior = None
        target = _target(wt)
    else:
        prior = bank._snapshot(folder)
        cached = _stored(folder, verify)
        target = None
    before = _snapshot(root)
    grid = words.load(root, pin)
    require(_snapshot(root) == before, "ss120u_inputs")
    files = _materialize(root, pin, grid, before[2], target, cached)
    require(
        _snapshot(root) == before
        and os.path.samestat(node, stage.private(root, folder=True)),
        "ss120u_change",
    )
    seal = sha(files[INDEX])
    if verify is None:
        require(target == _target(wt), "ss120u_target_change")
        stage.store_new(root, folder, files)
    else:
        require(
            verify == seal and files == cached and prior == bank._snapshot(folder),
            "ss120u_replay",
        )
    require(_stored(folder, seal) == files, "ss120u_integrity")
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wt", type=Path)
    mode.add_argument("--verify")
    args = parser.parse_args(argv)
    old = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        print(run(args.root, args.pin, wt=args.wt, verify=args.verify))
        return 0
    except (KeyboardInterrupt, asyncio.CancelledError):
        return 130
    except Exception:
        print("ss120u_failed", file=sys.stderr)
        return 1
    finally:
        logging.disable(old)


if __name__ == "__main__":
    raise SystemExit(main())

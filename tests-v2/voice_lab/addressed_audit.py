"""BA15-F. Reconcile first obstacles with the independently sealed TR1 grid.

Use a clean acquisition checkout FIRST on PYTHONPATH, this one second,
and Python -P. No ASR, native replay, Brain, normal inference or requests.
"""

from pathlib import Path
from contextlib import suppress
import os
import resource
import sys

import addressed_matrix as matrix
import addressed_reads as reader
import addressed_run as acquisition
import addressed_stages as stages
import experiment as exp
import profile_stage as stage
from experiment import require
from hybrid_run import encode, sha

PRODUCER = "a70ef0dbfab586548968802f1de43fabfc4a1bb3"
INDEX = "index.json"


def provenance():
    lab = Path(__file__).resolve().parent
    root = lab.parents[1]
    require(
        lab != exp.LAB
        and all(
            Path(mod.__file__).resolve().parent == exp.LAB
            for mod in (reader, acquisition, matrix, stage)
        )
        and Path(stages.__file__).resolve().parent == lab
        and exp.source()["git"] == PRODUCER,
        "ba15f_paths",
    )

    def git(*args):
        return exp.version(["git", "-C", str(root), *args])

    ref = git("rev-parse", "--verify", "HEAD")
    require(
        len(ref) == 40 and not git("status", "--porcelain", "--untracked-files=all"),
        "ba15f_checkout",
    )
    files = {}
    # Stage code belongs to the analytical checkout. Acquisition metadata
    # must still be recomputed by the original stack of imported modules.
    for filename in ("addressed_audit.py", "addressed_stages.py"):
        path = lab / filename
        rel = path.relative_to(root).as_posix()
        require(
            path.is_file()
            and not path.is_symlink()
            and git("hash-object", "--", rel) == git("rev-parse", ref + ":" + rel),
            "ba15f_files",
        )
        files[filename] = exp.digest(path)
    return dict(acquisition=PRODUCER, analysis=ref, files=files)


def options(tokens):
    parser = exp.Parser(allow_abbrev=False, add_help=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("version", choices=("50", "49"))
    parser.add_argument("replay")
    parser.add_argument("house")
    parser.add_argument("--verify")
    args = parser.parse_args(tokens)
    require(
        sum(t.partition("=")[0] == "--verify" for t in tokens) <= 1
        and all(
            v is None or acquisition.HEX.fullmatch(v)
            for v in (args.replay, args.house, args.verify)
        ),
        "ba15f_arguments",
    )
    return args


def reconcile(first, reference):
    require(
        first["waves"] == reference["waves"] == 1152
        and first["initial"] == reference["initial"]
        and first["profile"] == reference["profile"]
        and first["arms"].keys() == reference["arms"].keys() == set(matrix.ARMS),
        "ba15f_condition",
    )
    for arm, groups in reference["arms"].items():
        for key, counts in groups.items():
            cell = first["arms"][arm][key]
            values = {"n": cell["n"], **cell["observed"]}
            require(
                counts.keys() <= values.keys()
                and encode({k: values[k] for k in counts}) == encode(counts),
                "ba15f_counts",
            )


def _columns(folder, report, batch):
    inputs, outputs = matrix.base._files(matrix.order())
    seals = report["output_sha256"]
    bodies = matrix._columns(batch)
    for arm, name in inputs.items():
        require(
            stage.locked(folder / name, report["input_sha256"][name]) == bodies[arm],
            "ba15f_inputs",
        )
    pairs = {}
    grid = report["outcome"]["measurements"]
    for direction, initial, mode, arm in outputs:
        if arm != matrix.ARMS[0]:
            continue
        receipts = {}
        for a in matrix.ARMS:
            name = outputs[direction, initial, mode, a]
            receipts[a] = matrix.repeat.checked(
                bodies[a], stage.locked(folder / name, seals[name]), initial, mode
            )
        first = stages.summarize(*batch, receipts, initial=initial, profile=mode)
        dual = grid[initial][mode]
        baseline = dual[direction]
        if baseline is None:
            require(
                direction == "reverse"
                and report["outcome"]["reverse_null_means_identical"] is True,
                "ba15f_direction",
            )
            baseline = dual["forward"]
        reconcile(first, baseline)
        pairs.setdefault(initial, {}).setdefault(mode, {})[direction] = first
    require(sum(len(rows) for rows in pairs.values()) == 12, "ba15f_grid")
    for group in pairs.values():
        for pair in group.values():
            require(pair.keys() == {"forward", "reverse"}, "ba15f_direction")
            if encode(pair["forward"]) == encode(pair["reverse"]):
                pair["reverse"] = None
    return pairs


def build(args):
    source = provenance()
    root = args.root
    folder = root / ("ba15-house-" + args.version)
    stage.private(root, folder=True)
    stage.private(folder, folder=True)
    report = stage.record(stage.locked(folder / INDEX, args.house), "ba15f_house")
    links = report["source"]
    verify = acquisition.options(
        [
            str(root),
            "--replay",
            args.replay,
            "house",
            args.version,
            "--forward",
            links["forward"],
            "--reverse",
            links["reverse"],
            "--identity",
            links["identity_sha256"],
            "--summary",
            links["summary_sha256"],
            "--verify",
            args.house,
        ]
    )
    # Verify both original ASR passes and the complete TR1 ledger before
    # interpreting it. Never call a path that launches a house process.
    require(
        verify.verify == args.house and acquisition.execute(verify) == args.house,
        "ba15f_verification",
    )
    batch, raw, _ = acquisition._score(verify)
    require(sha(raw) == verify.summary, "ba15f_summary")
    acquisition._bound(root, raw, verify.summary)
    pairs = _columns(folder, report, batch)
    require(
        provenance() == source and acquisition.execute(verify) == args.house,
        "ba15f_changed",
    )
    data = encode(
        dict(
            schema="nexa-synthetic-addressed-audit-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            version=args.version,
            house_sha256=args.house,
            replay_sha256=args.replay,
            source=source,
            blockers=report["blockers"],
            reverse_null_means_identical_counts=True,
            measurements=pairs,
        )
    )
    require(len(data) < stage.LIMIT, "ba15f_size")
    return data


def execute(args):
    out = args.root / ("ba15-audit-" + args.version)
    if args.verify is None:
        require(not os.path.lexists(out), "ba15f_exists")
    data = build(args)
    pin = sha(data)
    if args.verify is None:
        stage.store_new(args.root, out, {INDEX: data})
    else:
        require(pin == args.verify, "ba15f_pin")
    before = stage.private(out, folder=True)
    require(
        {p.name for p in out.iterdir()} == {INDEX}
        and stage.locked(out / INDEX, pin) == data,
        "ba15f_audit",
    )
    after = stage.private(out, folder=True)
    require(
        os.path.samestat(before, after) and before.st_ctime_ns == after.st_ctime_ns,
        "ba15f_changed",
    )
    return pin


def main():
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        fd = acquisition._console()
    except (OSError, ValueError):
        return 1
    try:
        pin = execute(options(sys.argv[1:]))
        if type(pin) is str and acquisition.HEX.fullmatch(pin):
            return int(os.write(fd, (pin + "\n").encode("ascii")) != 65)
    except (Exception, SystemExit):
        pass
    finally:
        with suppress(OSError):
            os.close(fd)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

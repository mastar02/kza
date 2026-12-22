"""AG350. Rebuild the complete causal-gain schedule from the twelve sealed streams."""

import os
from pathlib import Path
import re
import sys

import experiment as exp
from experiment import require
import gain_capture as capture
import gain_pairs
from hybrid_run import encode, sha
import profile_stage as stage

RESULT = "ag350-results"
INDEX = "summary.json"
ACQUISITION = "691e4781ee6fca79f583568ab822b5c977330c8a"
SIZES = dict(
    all=1204,
    requests=222,
    controls=982,
    references=80,
    variants=142,
    f02=28,
    f02_literal=6,
    f02_variants=22,
    tune_requests=102,
    holdout_requests=120,
)


def _metrics(obj):
    if type(obj) is int:
        return obj >= 0
    return type(obj) is dict and all(
        type(k) is str and _metrics(v) for k, v in obj.items()
    )


def _groups():
    # All keys come from the fixed grid, including groups with no observations.
    return {name for name, _ in gain_pairs._group_indices(())}


def _veto(report):
    names = {
        level + "_" + reason
        for level in capture.LEVELS
        for reason in (
            "drift",
            "lost_published",
            "lost_first_complete",
            "lost_first_complete_quiet",
            "added_control",
            "added_multiple",
            "added_rails",
            "added_saturated",
        )
    } | {"weak_tune_no_gain", "weak_holdout_no_gain"}
    return (
        type(report) is dict
        and report.keys() == set(capture.PROFILES[1:])
        and all(
            type(row) is dict
            and row.keys() <= names
            and all(type(n) is int and 0 < n <= SIZES["all"] for n in row.values())
            for row in report.values()
        )
    )


def _summary(cases, runs):
    report = gain_pairs.report(cases, runs)
    require(
        type(report) is dict
        and _metrics(report)
        and report.keys() == {"groups", "veto"}
        and _veto(report["veto"])
        and type(report["groups"]) is dict
        and report["groups"].keys() == _groups()
        and all(
            type(row) is dict
            and type(row.get("n")) is int
            and row["n"] <= SIZES["all"]
            and (g not in SIZES or row["n"] == SIZES[g])
            for g, row in report["groups"].items()
        ),
        "ag350_totals",
    )
    return report


def _same(root, acquired):
    for step, (pin, info) in acquired.items():
        folder = root / capture._label(step)
        stage.private(folder, folder=True)
        require(
            {p.name for p in folder.iterdir()} == {capture.STREAM, capture.INDEX},
            "ag350_files",
        )
        require(stage.locked(folder / capture.INDEX, pin) == encode(info), "ag350_seal")
        stage.locked(folder / capture.STREAM, info["events"])


def _basis(root, wt, binary):
    # Reuse the frozen producer only after excluding acquisition changes.
    # Neither the scoring code nor its tests are imported by that producer.
    cases, current = capture._basis(root, wt, binary)
    git = capture.fj.git
    head = current["source"]["driver"]
    paths = {
        f"tests-v2/voice_lab/{prefix}gain_{module}.py"
        for module in ("score", "pairs")
        for prefix in ("", "test_")
    }
    changes = git(
        exp.ROOT, "diff", "--name-status", "--no-renames", ACQUISITION, head
    ).splitlines()
    require(
        git(exp.ROOT, "merge-base", ACQUISITION, head) == ACQUISITION
        and len(changes) == len(paths)
        and set(changes) == {"A\t" + p for p in paths},
        "ag350_producer",
    )
    files = {}
    for module, name in (
        (gain_pairs, "gain_pairs.py"),
        (sys.modules[__name__], "gain_score.py"),
    ):
        path = exp.LAB / name
        require(
            Path(module.__file__) == path == path.resolve(strict=True), "ag350_scorer"
        )
        files[name] = exp.digest(path)
    identity = dict(current, source=dict(current["source"], driver=ACQUISITION))
    return cases, identity, dict(git=head, files=files)


def _observe(root, wt, binary, pins):
    require(
        len(pins) == len(capture.SCHEDULE) == len(set(pins))
        and all(type(k) is str and re.fullmatch("[a-f0-9]{64}", k) for k in pins),
        "ag350_pins",
    )
    cases, identity, scorer = _basis(root, wt, binary)
    orders = capture.ORDERS
    runs = {
        o: {lv: dict.fromkeys(capture.PROFILES) for lv in capture.LEVELS}
        for o in orders
    }
    acquired = {}
    for step, pin in zip(capture.SCHEDULE, pins, strict=True):
        table, receipt = capture._load(root, cases, identity, step, pin)
        order, level, profile = step
        runs[order][level][profile] = table
        acquired[step] = (pin, receipt)
    for level, profile in capture.FORWARD:
        for k in cases:
            a, b = (runs[o][level][profile][k] for o in orders)
            require(
                a["event"]["sha256"] == b["event"]["sha256"]
                and a["signal"] == b["signal"],
                "ag350_rerender",
            )
    # At 1/8 even an input of -32768 rounds to at most 4096 in magnitude.
    # Both gain rules must produce identical weak WAVs, even before comparison.
    for order in orders:
        x, y = (acquired[order, "weak", p][1] for p in capture.PROFILES[1:])
        require(
            x["manifest"] == y["manifest"] and x["signals"] == y["signals"],
            "ag350_weak",
        )
    summary = _summary(cases, runs)
    data = encode(
        dict(
            schema="nexa-ag350-summary-v1",
            **capture.STATUS,
            **identity,
            scorer=scorer,
            schedule=[
                dict(order=o, level=lv, profile=p, pin=pin, stable=row["stable"])
                for (o, lv, p), (pin, row) in acquired.items()
            ],
            report=summary,
        )
    )
    require(0 < len(data) <= stage.LIMIT, "ag350_size")
    _same(root, acquired)
    require(_basis(root, wt, binary) == (cases, identity, scorer), "ag350_changed")
    return data


def run(root, wt, binary, pins, verify=None):
    folder = root / RESULT
    if verify is None:
        require(not os.path.lexists(folder), "ag350_existing")
    else:
        stage.private(folder, folder=True)
        require([p.name for p in folder.iterdir()] == [INDEX], "ag350_extra")
        stored = stage.locked(folder / INDEX, verify)
    raw = _observe(root, wt, binary, pins)
    pin = sha(raw)
    if verify is None:
        stage.store_new(root, folder, {INDEX: raw})
    else:
        require(raw == stored and pin == verify, "ag350_repeat")
    require(stage.locked(folder / INDEX, pin) == raw, "ag350_final")
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for field in ("root", "wt", "binary"):
        parser.add_argument(field, type=Path)
    parser.add_argument("pins", nargs=len(capture.SCHEDULE))
    parser.add_argument("--verify", action="append")
    mask = os.umask(0o077)
    try:
        args = parser.parse_args(argv)
        require(args.verify is None or len(args.verify) == 1, "ag350_once")
        print(
            run(
                args.root,
                args.wt,
                args.binary,
                args.pins,
                args.verify[0] if args.verify else None,
            )
        )
        return 0
    except (Exception, KeyboardInterrupt):
        print("AG350 contrast failed", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())

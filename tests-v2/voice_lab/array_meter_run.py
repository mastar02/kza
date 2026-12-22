"""AR380. Evidence availability on two known synthetic four-room banks.

No executable is selected by the CLI. Verification reconstructs all
aligned and shifted inputs and repeats both native directions. Counts are
reported by chronology and as unions over the same synthetic mixture.
"""

from collections import Counter, defaultdict
from itertools import groupby, product
from operator import itemgetter
import os
from pathlib import Path
import sys

import array_meter_bank as data
import array_meter_score as score
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from journey_inputs import git
import profile_stage as stage
import voice_design_bank as bank

PROTOCOL = "4198aa58025f0acbd908d77ea5412e5a1847e13ad60418f7a8df9dc92e077fa0"
ACQUISITION = "475ce1263443f5ae9462490447241c78a32cbc32"
BUILD = "52d25f2a052b6cca9f6fe10604de95bee4cceee1"
PROOF = "fe7ac28bd86d5878869fed59d202186ce7a0b326f7225ff5064a82442d57e342"
POSITIONS = "56ea3f173fe51b70901cd07f0347b059b1992cc4a76bfe502c076a6caaa28c48"
FOLDER = "ar380-meter"
FILE = "summary.json"


def _source():
    revision = exp.source()["git"]
    plan = exp.LAB / "ARRAY_METER.md"
    old = data.PARENT
    lab = exp.LAB.relative_to(exp.ROOT)
    native = "crates/nexa-audiod/tests/array_lab/"
    expected = {native + "objection" + suffix + ".rs" for suffix in ("", "_replay")}
    expected.add(str(lab / plan.name))
    late = set()
    hashes = {}
    for name, module in (
        ("causal_input", data.adapter),
        ("meter_wire", data.wire),
        ("meter_shift", data.shifted),
        ("meter_bank", data),
        ("meter_score", score),
        ("meter_run", sys.modules[__name__]),
    ):
        p = exp.LAB / ("array_" + name + ".py")
        require(p == Path(module.__file__) == p.resolve(strict=True), "ar380_module")
        paths = {str(lab / (prefix + p.name)) for prefix in ("", "test_")}
        if name in ("meter_score", "meter_run"):
            late.update(paths)
        expected.update(paths)

    def additions(start):
        changes = git(
            exp.ROOT, "diff", "--name-status", "--no-renames", start, revision
        )
        return {
            line.removeprefix("A\t")
            for line in changes.splitlines()
            if line.startswith("A\t")
        }, len(changes.splitlines())

    require(
        Path.cwd() == exp.ROOT
        and git(exp.ROOT, "merge-base", old, BUILD) == old
        and git(exp.ROOT, "merge-base", BUILD, ACQUISITION) == BUILD
        and git(exp.ROOT, "merge-base", ACQUISITION, revision) == ACQUISITION
        and additions(old) == (expected, len(expected))
        and additions(ACQUISITION) == (late, len(late))
        and exp.digest(plan) == PROTOCOL,
        "ar380_code",
    )
    for name in sorted(expected):
        p = exp.ROOT / name
        require(p == p.resolve(strict=True), "ar380_file")
        hashes[name] = exp.digest(p)
    return dict(
        driver=revision,
        original=old,
        build=BUILD,
        acquisition=ACQUISITION,
        files=hashes,
    )


def _snapshot(root):
    return data.old._snapshot(root), bank._snapshot(root / data.old.OUT)


def _counts(obj):
    if type(obj) is dict:
        return all(type(k) is str and _counts(v) for k, v in obj.items())
    return type(obj) is int and obj >= 0


def _facts(row, first):
    """The pinned pair has full offset support. A lost vote is still data."""
    flags = score._flags(row, first)
    c = row["clock"]
    if c is None:
        return flags
    offsets = c["offsets"]
    require(
        c["complete"]
        and all(
            offsets.get(k) is not None and (k, "n") in flags
            for k in data._variant_keys(c["winner"])
        ),
        "ar380_support",
    )
    # Check the decision-bearing part of each row independently of the union.
    two = c["base"] == 7
    if two:
        margin = 40 * (c["half"] - 2 * (c["at"] + 4))
        require(margin > 640 and ("margin_ms", margin) in flags, "ar380_totals")
    reasons = set()
    critical = two and row["state"] == "clear_other" and row["group"] == "off_here"
    for name, value in offsets.items():
        kind = "trim" if name == "trim" else "shift"
        if critical and value != 7:
            reasons.add(kind + "_critical_lost")
        if row["state"] == "clear_source" and value == 7:
            if not two:
                reasons.add(kind + "_source_gained")
            if name.startswith("late") and offsets["trim"] != 7:
                reasons.add("late_vs_trim_source_gained")
    require(
        flags.intersection(score._VETO) == reasons
        and ("vetoed" in flags) == bool(reasons),
        "ar380_union",
    )
    return flags


def _census(rows, runs):
    """Group the original predicates by identity. Union them before counting."""
    counts = defaultdict(Counter)
    for (_, profile), positions in groupby(rows, key=itemgetter("id", "profile")):
        block = list(positions)
        first = block[0]
        group = first["group"]
        groups = {"all", group, "control" if group == "control" else "request"}
        require(len(block) == len(runs), "ar380_score")
        facts = [_facts(r, first) for r in block]
        union = set.union(*facts)
        for p, g in product(("all", profile), groups):
            counts["any_run", p, g].update(union)
            for run, row_flags in zip(runs, facts, strict=True):
                counts[run, p, g].update(row_flags)
                counts["chronologies", p, g].update(row_flags)
    return counts


def _check_cell(cell, counts):
    expected = score._panel(counts)
    require(type(cell) is dict and cell.keys() == expected.keys(), "ar380_score")
    actual = cell["offsets"]
    require(
        type(actual) is dict and actual.keys() == {"trim", *score._SHIFTS},
        "ar380_support",
    )
    for name, result in actual.items():
        # The winner varies by chronology; its own two offsets do not exist.
        n = counts[name, "n"]
        require(
            type(result) is dict
            and all(result.get(key) == n for key in ("n", "supported", "compared"))
            and result.get("unsupported") == result.get("critical_unsupported") == 0
            and (not name.startswith("late") or result.get("vs_trim_compared") == n),
            "ar380_support",
        )
    require(
        all(cell[k] == expected[k] for k in (*score._VETO, "vetoed")), "ar380_union"
    )
    require(cell == expected, "ar380_totals")


def _summary(rows, reserve):
    before = sha(encode(rows))
    panel = score.report(rows, reserve=reserve)
    runs = tuple(
        f"{i}_{order}" for i in range(4 if reserve else 1) for order in score._ORDERS
    )
    require(
        sha(encode(rows)) == before
        and type(panel) is dict
        and panel.keys() == {"chronologies", "any_run", "by_run", "veto"}
        and type(panel["by_run"]) is dict
        and panel["by_run"].keys() == set(runs),
        "ar380_score",
    )
    require(_counts(panel), "ar380_counts")
    counts = _census(rows, runs)
    profiles = {"all", *(score._RESERVE if reserve else score._PROFILES)}
    groups = {"all", "request", "control"}
    if not reserve:
        groups.add("off_here")
    for view in ("chronologies", "any_run", *runs):
        table = panel["by_run"][view] if view in runs else panel[view]
        require(type(table) is dict and table.keys() == profiles, "ar380_score")
        for p, row in table.items():
            require(type(row) is dict and row.keys() == groups, "ar380_score")
            for g, cell in row.items():
                _check_cell(cell, counts[view, p, g])
    total = panel["chronologies"]["all"]["all"]
    any_run = panel["any_run"]["all"]["all"]
    triple = (11200, 4512, 248) if reserve else (1392, 162, 14)
    require(
        (total["n"], total["clear"], total["two"]) == triple
        and any_run["n"] == (1400 if reserve else 696)
        and total["incomplete_wave"] == 0
        and total["measured"] == triple[1]
        and sum(total["margin_ms"].values()) == triple[-1]
        and total["delays"]["640"]["strict_lost"] == 0
        and total["delays"]["640"]["strict"] == triple[-1]
        and (reserve or panel["any_run"]["all"]["off_here"]["critical"] == 3),
        "ar380_totals",
    )
    require(
        panel["veto"] == {k: any_run[k] for k in score._VETO if any_run[k]}
        and bool(panel["veto"]) == bool(any_run["vetoed"]),
        "ar380_union",
    )
    return panel


def _measure(root, source):
    tune, reserve, proof = data.measure(root)
    require(
        sha(encode(proof)) == PROOF
        and sha(encode([*tune, *reserve])) == proof["positions"] == POSITIONS,
        "ar380_acquisition",
    )
    a, b = _summary(tune, False), _summary(reserve, True)
    return encode(
        dict(
            schema="nexa-synthetic-ar380-v1",
            source=source,
            prior=data.INDEX,
            measurements=proof,
            protocol=PROTOCOL,
            synthetic_only=True,
            automatic_promotion=False,
            physical_actions_measured=False,
            real_time_measured=False,
            live_causality_proven=False,
            independent_validation=False,
            production_authorized_by_report=False,
            veto=bool(a["veto"] or b["veto"]),
            tune=a,
            reserve=b,
        )
    )


def run(root, verify=None):
    parent = stage.private(root, folder=True)
    folder = root / FOLDER
    if verify is None:
        require(not os.path.lexists(folder), "ar380_exists")
    else:
        stamp = bank._snapshot(folder)
        require(stamp[1].keys() == {FILE}, "ar380_files")
        saved = stage.locked(folder / FILE, bank._pin(verify))
    start = _snapshot(root)
    source = _source()
    raw = _measure(root, source)
    pin = sha(raw)
    require(
        0 < len(raw) <= stage.LIMIT
        and _source() == source
        and _snapshot(root) == start
        and os.path.samestat(parent, stage.private(root, folder=True)),
        "ar380_change",
    )
    if verify is None:
        stage.store_new(root, folder, {FILE: raw})
    else:
        require(
            raw == saved and pin == verify and stamp == bank._snapshot(folder),
            "ar380_repeat",
        )
    require(
        bank._snapshot(folder)[1].keys() == {FILE}
        and stage.locked(folder / FILE, pin) == raw,
        "ar380_store",
    )
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--acquire", action="count", default=0)
    mode.add_argument("--verify", action="append")
    mask = os.umask(0o077)
    try:
        args = parser.parse_args(argv)
        [pin] = args.verify or [None]
        require(args.acquire == int(pin is None), "ar380_mode")
        print(run(args.root, pin))
        return 0
    except (Exception, KeyboardInterrupt):
        print("AR380 experiment failed", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())

"""AR380. Evidence availability on two known synthetic four-room banks.

No executable is selected by the CLI. Verification reconstructs all
aligned and shifted inputs and repeats both native directions. Counts are
reported by chronology and as unions over the same synthetic mixture.
"""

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


def _summary(rows, reserve):
    before = sha(encode(rows))
    panel = score.report(rows, reserve=reserve)
    require(
        sha(encode(rows)) == before
        and type(panel) is dict
        and panel.keys() == {"chronologies", "any_run", "by_run", "veto"},
        "ar380_score",
    )
    total = panel["chronologies"]["all"]["all"]
    any_run = panel["any_run"]["all"]["all"]
    triple = (11200, 4512, 248) if reserve else (1392, 162, 14)
    require(
        all(
            type(total[k]) is int and total[k] == v
            for k, v in zip(("n", "clear", "two"), triple, strict=True)
        )
        and any_run["n"] == (1400 if reserve else 696)
        and total["incomplete_wave"] == 0
        and len(panel["by_run"]) == (8 if reserve else 2)
        and sum(total["margin_ms"].values()) == triple[-1]
        and total["delays"]["640"]["strict_lost"] == 0
        and total["delays"]["640"]["strict"] == triple[-1]
        and (reserve or panel["any_run"]["all"]["off_here"]["critical"] == 3)
        and encode(panel["veto"])
        == encode({k: any_run[k] for k in score._VETO if any_run[k]}),
        "ar380_totals",
    )
    require(bool(panel["veto"]) == bool(any_run["vetoed"]), "ar380_union")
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

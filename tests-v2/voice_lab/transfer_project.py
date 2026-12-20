"""FT58. Seal a paired, synthetic report without a microphone or home service.

Always supply all six pins. Each describes both passes over the *same* clips.
A repeated direction is a stability check, never an additional observation.
The only executable is the pinned offline router from the Linux experiment.
The output contains hashes and grouped observations, never speech or text.
"""

from itertools import combinations
from pathlib import Path
import subprocess
import sys

import delivery_bank
import delivery_reads
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
import transfer_acoustics as acoustic
import transfer_disputes as disputes
import transfer_overlay as overlay
import transfer_projection as projection
import transfer_reads as readers
import transfer_router as router
import transfer_timing as clock
import transfer_veto as veto
import transfer_window as window
from voice_design_capture import BAD
import voice_design_pass as vd

BINARY = "3b99d4103dbee052b422844355e62e64ef1ede4eadc813b353c50ce9081f85ed"
BUILT_AT = "fb20c631a59794f9903d61ecc2b20741158af64c"
POLICY = dict(
    synthetic_only=True,
    production_authorized_by_report=False,
    physical_actions_measured=False,
    independent_validation=False,
)


def _digest(value):
    return sha(encode(value))


def _source():
    # This also binds the worker, the curated plan and the clean checkout.
    return dict(
        reader=delivery_reads._source(),
        files={
            p.name: exp.digest(p)
            for p in sorted(exp.LAB.glob("*.py"))
            if not p.name.startswith("test_")
        },
    )


def _read(root, pins):
    cases, views, readings = readers.load(root, pins)
    frames = acoustic.load(root)
    native, pcm, ledger, baseline = delivery_bank.load(root, delivery_reads.SPECS)
    require(
        cases == native
        and list(cases)
        == list(native)
        == list(frames)
        == list(ledger)
        == list(baseline)
        and len(cases) == 1204
        and list(readings) == list(pins)
        and len(pcm) == 312
        and sum(v is not None for v in ledger.values()) == 312
        and _digest(baseline) == delivery_reads.BASELINE,
        "ft58_schedule",
    )
    return cases, views, frames, readings, ledger, baseline


def _check(tables, names):
    p = tables["projection"]
    d = tables["disputes"]
    x = tables["overlay"]
    w = tables["window"]
    v = tables["veto"]
    t = tables["timing"]
    arms = set(names) | {"+".join(k) for k in combinations(sorted(names), 2)}
    require(
        all(all(a[k] is flag for k, flag in POLICY.items()) for a in tables.values())
        and p["arms"].keys() == d["arms"].keys() == x["arms"].keys() == arms
        and p["columns"] == v["columns"] == w["columns"] == t["columns"]
        and t["timing"] == p["timing"] == x["timing"] == w["timing"]
        and v["frames"] == w["frames"]
        and v["tails"] == x["tails"]
        and p["outcomes"] == x["outcomes"]
        and x["baseline"] == delivery_reads.BASELINE,
        "ft58_evidence",
    )
    for group in arms:
        for side in ("forward", "reverse"):
            for profile in clock.PRESETS:
                totals = p["arms"][group][side][profile]
                conflicts = d["arms"][group][side][profile]["screened"]
                cohorts = x["arms"][group][side][profile]
                for key, n in (("request", 222), ("control", 982)):
                    tile = cohorts[key]
                    require(
                        tile["scheduled"] == n
                        and tile["change"]["n"] == totals[key]["light_change"]
                        and tile["qualified"]["n"] == totals[key]["exposed_qualified"]
                        and tile["uncredited_change"]["n"]
                        == totals[key]["light_change_uncredited_or_control"],
                        "ft58_cohorts",
                    )
                uncredited = sum(
                    totals[k]["light_change_uncredited_or_control"]
                    for k in ("request", "control")
                )
                require(
                    uncredited == conflicts["qualified_uncredited"]
                    and uncredited + totals["request"]["credited_room"]
                    == conflicts["strict_uncredited"],
                    "ft58_conflicts",
                )


def _report(root, batch, outcomes):
    cases, views, frames, readings, ledger, baseline = batch
    full = cases, views, frames, readings, outcomes
    return dict(
        projection=projection.report(*full),
        overlay=overlay.report(root, *full, ledger, baseline),
        disputes=disputes.report(*full),
        window=window.compare(cases, views, frames),
        veto=veto.report(root, cases, views, frames),
        timing=clock.report(cases, views, frames),
    )


def run(root: Path, binary: Path, pins: dict, verify=None):
    require(
        type(pins) is dict
        and set(pins) == set(readers.NAMES)
        and all(type(v) is str and vd.PINS.fullmatch(v) for v in pins.values())
        and len(set(pins.values())) == len(pins),
        "ft58_pins",
    )
    pins = {n: pins[n] for n in readers.NAMES}
    stage.private(root, folder=True)
    out = root / "ft58-projection"
    if verify is None:
        require(not out.exists() and not out.is_symlink(), "ft58_exists")
    else:
        require(type(verify) is str and vd.PINS.fullmatch(verify), "ft58_pin")
        stage.private(out, folder=True)
        stage.locked(out / "index.json", verify)
    source = _source()
    stamp = router._target(binary, BINARY)
    batch = _read(root, pins)
    proof = _digest(batch)
    results = router.inspect(root, binary, BINARY, batch[3])
    tables = _report(root, batch, results)
    _check(tables, pins)
    require(_digest(batch) == proof, "ft58_mutated")
    del batch
    require(
        _digest(_read(root, pins)) == proof
        and stamp == router._target(binary, BINARY)
        and _source() == source,
        "ft58_drift",
    )
    files = {k + ".json": encode(v) for k, v in tables.items()}
    files["index.json"] = encode(
        dict(
            schema="nexa-synthetic-ft58-v1",
            **POLICY,
            source=source,
            readers=pins,
            reader_commit=readers.READER,
            reader_source=readers.SOURCE,
            binary=BINARY,
            binary_commit=BUILT_AT,
            baseline=delivery_reads.BASELINE,
            specifications=_digest(delivery_reads.SPECS),
            inputs=proof,
            outcomes=_digest(results),
            distinct_texts=len(results),
            files={k: sha(v) for k, v in files.items()},
        )
    )
    require(all(0 < len(v) <= stage.LIMIT for v in files.values()), "ft58_size")
    if verify is None:
        stage.store_new(root, out, files)
        verify = sha(files["index.json"])
    vd._verify(out, verify, files)
    return verify


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    for name in readers.NAMES:
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(
            run(
                args.root,
                args.binary,
                {k: getattr(args, k) for k in readers.NAMES},
                args.verify,
            )
        )
    except (Invalid, OSError, subprocess.SubprocessError, *BAD):
        print('{"error":"ft58_invalid"}', file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

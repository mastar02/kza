"""VD54-U. Verify twenty historical VD54-R batches and seal only VD54-M totals.

Use the external index digests in af, bf, br, ar order, five blocks per arm.
The last two folders end in control-a and control-b. The recorded options
retain underscores. This checks evidence and calendar, not wall-clock order.
Verification rebuilds ROOT/<prefix>-complete.json with the same analyzer.
No model, service or native binary is started.
"""

import os
from pathlib import Path
import re
import subprocess
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as identity
import journey_score
import profile_stage as storage
import voice_design_adapter as adapter
import voice_design_journey as runner
import voice_design_metrics as metrics
import voice_design_outcomes as outcomes

# SHA-256 of encode(source) and encode(driver) from the acquisition tree.
# Do not substitute the current analyzer or require an old checkout on replay.
PRODUCER = dict(
    git="f3f6bd2c3922ccc13793def2cd871faec26f78a6",
    source_sha256="a0bb04673496fb3774d8dddf0ff29d728670adf0846da9f75a84c4185bba173a",
    driver_sha256="cb0b23382892ad7ed340866e2bba8454bbb1575a44332b8e0fe1be3e7387d8dc",
)
# Pinned inference environment, in addition to each caller-supplied index.
ASR = "9ba2c1bfdb1005144687ac9cc682a4caabedcf5971697c74f8c88429957e610b"
TARGETS = {
    "a": dict(
        git="04ce7175ff17bcb94b5dc29924046808b0513a50",
        sha256="1b94b1c4217f58e68311dd9087a216eefa0dd8c2eb78e23cf40d305fb9744dda",
    ),
    "b": dict(
        git="406935d25e5ab77bce4e791555651db1bcb90352",
        sha256="137c6ca231e76bb6d5526c2fda3f202837100f546ce4f87a943e81d61270cba3",
    ),
}
ARMS = ("af", "bf", "br", "ar")
BLOCKS = ("start", "other", "stop", "control_a", "control_b")
PROFILE = dict(scene="solo", model="silent", fault="none")


def _origin(source, driver):
    return dict(
        git=source["git"],
        source_sha256=sha(encode(source)),
        driver_sha256=sha(encode(driver)),
    )


def _snapshot(root, folders):
    # An individual verified() call only brackets its own directory. Span
    # every original file through the last score, including the WAV sources.
    bank = adapter.bank
    return (
        _origin(*runner._origin()),
        adapter._snapshot(root / adapter.FOLDER),
        bank._snapshot(root / bank.FOLDER),
        tuple(bank._snapshot(bank.native._path(root, k)) for k in adapter.ORDERS),
        tuple(runner.fj._stamp(root, p) for p in folders),
    )


def _build(root, prefixes, pins, targets, header, *, analyze_b=None):
    batches = [(arm, block) for arm in ARMS for block in BLOCKS]
    folders = [
        root / f"{prefixes[arm[0]]}-{arm}-{block.replace('_','-')}"
        for arm, block in batches
    ]
    before = _snapshot(root, folders)
    slots = adapter.load(root, *runner.PINS)
    cases = outcomes.cases(slots)
    arms = {k: [] for k in ARMS}
    native = {}
    records = []
    for (arm, block), folder, pin in zip(batches, folders, pins, strict=True):
        rows, asr, index = runner.verified(root, folder, pin, slots)
        target = index["binary"]
        revision, direction = arm
        order = "forward" if direction == "f" else "reverse"
        require(
            _origin(index["source"], index["driver"]) == PRODUCER
            and sha(encode(asr["identity"])) == ASR
            and targets[revision].items() <= target.items()
            and native.setdefault(revision, target) == target
            and index["options"] == dict(PROFILE, block=block, order=order),
            "vd54u_identity",
        )
        # Only after binding the full batch to the pinned side. Historical
        # campaigns and both A orders always keep the original VD54-L oracle.
        analyze = (
            analyze_b if revision == "b" and analyze_b is not None else outcomes.analyze
        )
        arms[arm].extend(analyze(root, cases, rows, asr))
        records.append(dict(arm=arm, block=block, sha256=pin))
    data = encode(
        dict(
            **header,
            **journey_score._SCOPES,
            source=before[0],
            producer=PRODUCER,
            targets=targets,
            profile=PROFILE,
            plan=runner.PLAN,
            bank=list(runner.PINS),
            assets=runner.src.ASSETS,
            asr_sha256=ASR,
            pins=records,
            report=metrics.report(cases, arms),
        )
    )
    require(
        len(data) <= storage.LIMIT and before == _snapshot(root, folders),
        "vd54u_changed",
    )
    return data


def _sealed(
    root, prefixes, pins, verify, *, targets, schema, comparison=None, analyze_b=None
):
    """Use the same batch bindings for all fixed two-build comparisons."""
    with runner.fj._evidence():
        require(
            isinstance(root, Path)
            and prefixes.keys() == targets.keys() == {"a", "b"}
            and all(
                type(p) is str
                and re.fullmatch(r"vd54r-[a-z0-9](?:[a-z0-9-]{0,40}[a-z0-9])?", p)
                for p in prefixes.values()
            )
            and type(pins) is list
            and len(pins) == 20
            and all(map(identity.digest, pins))
            and len(set(pins)) == len(pins)
            and (verify is None or identity.digest(verify)),
            "vd54u_arguments",
        )
        storage.private(root, folder=True)
        out = root / (prefixes["b"] + "-complete.json")
        if verify is None:
            require(not os.path.lexists(out), "vd54u_exists")
        else:
            storage.private(out)
            stamp = exp.stamps({"report": out})
            storage.locked(out, verify)
        header = dict(schema=schema)
        if comparison is not None:
            header["comparison"] = dict(comparison, prefixes=prefixes)
        data = _build(root, prefixes, tuple(pins), targets, header, analyze_b=analyze_b)
        if verify is None:
            storage.publish(out, data)
            verify = sha(data)
        else:
            require(stamp == exp.stamps({"report": out}), "vd54u_changed")
        require(storage.locked(out, verify) == data, "vd54u_report")
        return verify


def complete(
    root: Path, prefix: str, pins: list[str], verify: str | None = None
) -> str:
    """Create once or authenticate and reconstruct without writing anything."""
    return _sealed(
        root,
        dict(a=prefix, b=prefix),
        pins,
        verify,
        targets=TARGETS,
        schema="nexa-synthetic-vd54-complete-v1",
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prefix", required=True, action="append")
    parser.add_argument("--pins", required=True, action="append", nargs=20)
    parser.add_argument("--verify", action="append")
    args = parser.parse_args(argv)
    try:
        [prefix], [pins], [verify] = args.prefix, args.pins, args.verify or [None]
        pin = complete(args.root, prefix, pins, verify)
    except (
        exp.Invalid,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        LookupError,
        ArithmeticError,
        AttributeError,
        subprocess.SubprocessError,
    ):
        print("VD54-U invalid", file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

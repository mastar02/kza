"""VD256. Reproduce and partition a sealed synthetic VD54/PJ87 comparison.

The original clean analyzer supplies design_release and all its imports.
Put its voice_lab directory first, then this reader's, on PYTHONPATH.
Only the published comparison and its twenty verified batches are read.
No recognition, native executable, connected service or action is used.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

import design_release as release
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import verified_transitions as transitions

full = release.complete
storage = full.storage


def _scope(version, pin, verify):
    require(
        type(version) is str
        and version in release.TARGETS
        and release._ORACLES.get(version) == "PJ87"
        and full.identity.digest(pin)
        and (verify is None or full.identity.digest(verify)),
        "vd256_arguments",
    )
    here = Path(__file__).resolve(strict=True).parent
    paths = (Path(__file__), Path(transitions.__file__))
    require(
        all(p.resolve(strict=True) == p and p.parent == here for p in paths)
        and Path(release.__file__).resolve(strict=True).parent == exp.LAB
        and full.metrics is transitions.metrics,
        "vd256_source",
    )
    return {p.name: p for p in paths}


def _paths(root, version):
    rows = [(a, b) for a in full.ARMS for b in full.BLOCKS]
    prefixes = {"a": "vd54r-main", "b": "vd54r-safe" + version}
    return [(a, root / f"{prefixes[a[0]]}-{a}-{b.replace('_', '-')}") for a, b in rows]


def _project(root, version, pin, original, files):
    doc = json.loads(original)
    paths = _paths(root, version)
    pins = [item["sha256"] for item in doc["pins"]]
    folders = [p for _, p in paths]
    before = full._snapshot(root, folders)
    # Rebuild the entire comparison, including order, source pins, versions
    # and responses. Validate the submitted report before using any row.
    require(
        release.run(root, version, pins, pin) == pin
        and doc["comparison"]["oracles"] == {"a": "FJ1", "b": "PJ87"},
        "vd256_original",
    )
    slots = full.adapter.load(root, *full.runner.PINS)
    cases = full.outcomes.cases(slots)
    arms = {k: [] for k in full.ARMS}
    for (arm, folder), key in zip(paths, pins, strict=True):
        rows, asr, _ = full.runner.verified(root, folder, key, slots)
        # In particular the two forms of clarification defined by PJ87
        # must never be scored against the other generation's responses.
        analyze = full.outcomes.analyze if arm[0] == "a" else release._analyze61
        arms[arm].extend(analyze(root, cases, rows, asr))
    require(
        encode(full.metrics.report(cases, arms)) == encode(doc["report"]),
        "vd256_scoring",
    )
    report = transitions.report(cases, arms)
    require(
        report["synthetic_only"] is True
        and all(
            report[k] is False
            for k in (
                "production_authorized_by_report",
                "independent_validation",
                "physical_actions_measured",
                "audible_latency_measured",
            )
        )
        and before == full._snapshot(root, folders),
        "vd256_scope",
    )
    return encode(
        dict(
            schema="nexa-synthetic-vd256-partition-v1",
            source=pin,
            comparison=doc["comparison"],
            reader={k: exp.digest(path) for k, path in files.items()},
            report=report,
        )
    )


def run(root, version, pin, verify=None):
    with full.runner.fj._evidence():
        files = _scope(version, pin, verify)
        storage.private(root, folder=True)
        comparison = root / f"vd54r-safe{version}-complete.json"
        out = root / f"vd256-safe{version}.json"
        original = storage.locked(comparison, pin)
        tracked = dict(files, comparison=comparison)
        if verify is None:
            require(not os.path.lexists(out), "vd256_exists")
        else:
            storage.locked(out, verify)
            tracked["result"] = out
        stamp = exp.stamps(tracked)
        raw = _project(root, version, pin, original, files)
        require(
            stamp == exp.stamps(tracked)
            and original == storage.locked(comparison, pin)
            and len(raw) <= storage.LIMIT,
            "vd256_changed",
        )
        if verify is None:
            storage.publish(out, raw)
            verify = sha(raw)
        require(storage.locked(out, verify) == raw, "vd256_report")
        return verify


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("version")
    p.add_argument("comparison")
    p.add_argument("--verify", action="append")
    args = p.parse_args(argv)
    try:
        [verify] = args.verify or [None]
        pin = run(args.root, args.version, args.comparison, verify)
    except (
        exp.Invalid,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        RuntimeError,
        AttributeError,
        ArithmeticError,
        subprocess.SubprocessError,
    ):
        print("vd256_invalid", file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

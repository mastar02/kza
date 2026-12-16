"""PR6. Reproduce the synthetic four-room matrix with a paired absolute-lead ablation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import array_contrast_score as score
import array_lab as lab
import array_tempo as cache
import array_tempo_matrix as matrix
import experiment as exp
from array_delay_native import records, unique
from experiment import require

PROTOCOL = "e6dcd7b9744c74a5f2d09fdfb118cfd8c975692c"
CACHE = (
    "rc40pr5a2",
    "63c79ced790cf5bc413aad53b0b1c811294c142a737d153f64e6d600c0adc0cc",
)
HISTORY = (
    "rc40pr5b1",
    "6476805583bfdf99c0744cf138db1028117c2a977813f70cf47066313ff4bb36",
)
TEST = "measured::tempo::run::pipeline::synthetic_array_contrast"
OBSERVED = "observed.jsonl"
PAIRED = "paired.jsonl"
SEALED = (OBSERVED, PAIRED, "run.json")


def _input(root, out):
    require(
        out.parent == root
        and re.fullmatch("rc[0-9]+pr6[a-z0-9-]+", out.name)
        and exp.outside(out) == out,
        "location",
    )
    name, pin = HISTORY
    old = root / name
    grid, links, producer, source = matrix._input(root, old, CACHE)
    # PR5-B is immutable historical evidence. Its consumer had its own source
    # revision. Recompute its pairs and summary with the verified PR5-A data.
    files = matrix._inventory(old, SEALED)
    require(files["run.json"] == pin, "reference_pin")
    original = json.loads((old / "run.json").read_bytes(), object_pairs_hook=unique)
    state = (grid, links, producer, original["source"])
    restored = matrix._inspect(root, old, state, True)
    require(
        hashlib.sha256(cache.canonical(restored)).hexdigest() == pin
        and files == matrix._inventory(old, SEALED),
        "reference_changed",
    )
    for path in [Path(__file__), Path(score.__file__), exp.LAB / "ARRAY_CONTRAST.md"]:
        source["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    history = dict(
        directory=name,
        sha256=pin,
        git=original["source"]["git"],
        files=original["files"],
    )
    return grid, links, dict(producer=producer, history=history, source=source)


def _launch(root, out, producer):
    cmd = lab.CARGO.copy()
    pos = cmd.index("--test")
    cmd[pos:pos] = ["--features", "voice-lab"]
    cmd[cmd.index("synthetic_array_election")] = TEST
    env = exp.environment()
    env.update(
        NEXA_TEMPO_ROOT=str(root),
        NEXA_TEMPO_OUT=str(out),
        NEXA_TEMPO_CACHE=str(root / producer["directory"]),
        NEXA_TEMPO_PLAN_SHA256=producer["files"]["plan.json"],
        NEXA_TEMPO_LINKS_SHA256=producer["files"]["links.jsonl"],
        NEXA_TEMPO_TRACE_SHA256=producer["files"]["trace.jsonl"],
    )
    require(exp.invoke(cmd, env) == 0, "native_failed")


def _fresh(row, expected, grid, links, raw):
    require(type(row) is dict and "vetoes" in row, "missing_checks")
    row = row.copy()
    checks = matrix._list(row.pop("vetoes"))
    matrix._checked(row, expected, grid, links, raw)
    row["vetoes"] = checks
    score.check_witnesses(row)
    return row


def _pairs(root, out, grid, links, meta):
    producer, history = meta["producer"], meta["history"]
    raw = {
        t["pcm_sha256"]: t
        for t in records(root / producer["directory"] / "trace.jsonl")
    }
    old = iter(records(root / history["directory"] / OBSERVED))
    fresh = iter(records(out / OBSERVED))
    for i, t in enumerate(grid["trials"]):
        for rotation in (0, 3):
            for reverse in (False, True):
                key = (i, rotation, reverse)
                arms = {
                    arm: matrix._checked(next(old, None), (*key, arm), grid, links, raw)
                    for arm in matrix.score.ARMS
                }
                for arm in reversed(score.ARMS) if reverse else score.ARMS:
                    arms[arm] = _fresh(next(fresh, None), (*key, arm), grid, links, raw)
                yield grid["samples"][t["sample"]], t, arms
    require(next(fresh, None) is None and next(old, None) is None, "extra_row")


def _inspect(root, out, state, verify):
    files = matrix._inventory(out, SEALED if verify else (OBSERVED,))
    results = score.Results()
    digest = hashlib.sha256()
    with (out / PAIRED).open("rb" if verify else "xb") as paired:
        if not verify:
            os.fchmod(paired.fileno(), 0o600)
        for sample, trial, arms in _pairs(root, out, *state):
            payload = cache.canonical(results.add(sample, trial, arms))
            digest.update(payload)
            if verify:
                require(paired.readline() == payload, "pair_changed")
            else:
                paired.write(payload)
        require(not verify or not paired.read(1), "extra_pair")
    expected = files | {PAIRED: digest.hexdigest()}
    require(matrix._inventory(out, expected) == expected, "rows_changed")
    return dict(
        schema="nexa-synthetic-array-contrast-v1",
        preregistration=PROTOCOL,
        **state[2],
        files={f: expected[f] for f in (OBSERVED, PAIRED)},
        rooms=lab.ROOMS,
        verifier="always_approve_padded_secondary",
        cpu_inference=False,
        asr_measured=False,
        actions_measured=False,
        rollout_eligible=False,
        summary=results.report(),
    )


def run(root: Path, out: Path):
    require(not out.exists() and not out.is_symlink(), "new_output_required")
    state = _input(root, out)
    out.mkdir(mode=0o700)
    _launch(root, out, state[2]["producer"])
    report = _inspect(root, out, state, False)
    require(state == _input(root, out), "input_changed")
    cache._write(out / "run.json", report)
    return exp.digest(cache._regular(out / "run.json"))


def load_verified(root: Path, out: Path, seal: str):
    state = _input(root, out)
    report = cache._regular(out / "run.json")
    require(cache._sha(seal) and exp.digest(report) == seal, "seal")
    replay = _inspect(root, out, state, True)
    require(
        state == _input(root, out)
        and hashlib.sha256(cache.canonical(replay)).hexdigest() == seal
        and exp.digest(report) == seal,
        "stale_run",
    )
    return replay


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args(argv)
    try:
        if args.verify is None:
            print(run(args.root, args.out))
        else:
            load_verified(args.root, args.out, args.verify)
    except (
        exp.Invalid,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        subprocess.SubprocessError,
    ):
        print("PR6: invalid evidence or incomplete run", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

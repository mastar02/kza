"""Reconcile two native EA2 runs per arm, binding every clip to its source."""

from __future__ import annotations

import json
import re
from pathlib import Path

import boundary_score as score
import experiment as exp
from experiment import Invalid, require
from fresh_bank import publish, to_wave
from hybrid_run import encode, sha

MANIFEST = "3c7843af9034d703beec3a9002f87f2566b193e9f6c20e833568a149a2603ba4"
PLAN = "a1627c117d821e38c1c2485a1880fac949e55a10"
PROGRAM = (
    "boundary_audit.py",
    "boundary_score.py",
    "boundary_bank.py",
    "measure.py",
    "fresh_bank.py",
    "hybrid_run.py",
    "experiment.py",
)
COPIES = ("a", "b")


def read(path, cap):
    require(
        path.is_absolute()
        and path.resolve() == path
        and path.is_file()
        and path.stat().st_nlink == 1
        and 0 < path.stat().st_size <= cap,
        "ea2_input",
    )
    with path.open("rb") as f:
        body = f.read(cap + 1)
    require(0 < len(body) <= cap, "ea2_size")
    return body


def lines(path, pin):
    body = read(path, 2**20)
    require(sha(body) == pin, "ea2_pin")
    rows = [json.loads(row) for row in body.splitlines()]
    require(len(rows) == 1296 and b"".join(map(encode, rows)) == body, "ea2_encoding")
    return rows


def files(root, args):
    trials = {}
    for name, label, commit, pin in args:
        require(
            re.fullmatch("[a-z][a-z0-9]{0,7}", name)
            and re.fullmatch("rc[0-9]{2,3}ea2[a-z0-9]{1,18}", label)
            and name not in trials
            and re.fullmatch("[a-f0-9]{40}", commit)
            and re.fullmatch("[a-f0-9]{64}", pin),
            "ea2_arguments",
        )
        trials[name] = dict(label=label, commit=commit, sha256=pin)
    require(trials.keys() >= {"a", "b"} and len(trials) <= 8, "ea2_arms")
    inputs = {}
    for name, entry in trials.items():
        label = entry["label"]
        inputs[name] = root / (label + ".commit")
        for copy in COPIES:
            inputs[name + "-" + copy] = root / f"ea2-{name}-{label}-{copy}.jsonl"
    return trials, inputs


def readings(trials, inputs):
    rows = {}
    for name, entry in trials.items():
        commit = read(inputs[name], 41)
        require(commit == (entry["commit"] + "\n").encode(), "ea2_ref")
        for copy in COPIES:
            current = lines(inputs[name + "-" + copy], entry["sha256"])
            require(name not in rows or rows[name] == current, "ea2_replica")
            rows[name] = current
    return rows


def check_pcm(data, case, clips):
    import numpy as np

    require(
        sha(data) == case["sha256"]
        and len(data) == 44 + 2 * case["samples"]
        and to_wave(data[44:]) == data,
        "ea2_wav",
    )
    pcm = np.frombuffer(data, dtype="<i2", offset=44).astype("<f4") / np.float32(32768)
    for clip in clips:
        if clip is not None:
            start, end = clip["start"], clip["end"]
            require(
                type(start) is type(end) is int
                and 0 <= start < end <= len(pcm)
                and sha(pcm[start:end].astype("<f4", copy=False).tobytes())
                == clip["pcm"],
                "ea2_pcm",
            )


def invariant(baseline, veto):
    """B may veto, never add a delivery, change samples or release a veto."""
    changed = 0
    for a, b in zip(baseline, veto, strict=True):
        if a == b:
            continue
        x, y = a["clip"], b["clip"]
        require(
            x is not None
            and y is not None
            and x["tail"] in ("quiet", "unknown")
            and y == dict(x, tail="continued")
            and b == dict(a, clip=y),
            "ea2_boundary_only",
        )
        changed += 1
    return changed


def source():
    return dict(
        checkout=exp.source(), files={f: exp.digest(exp.LAB / f) for f in PROGRAM}
    )


def evaluate(root, args):
    require(
        root.is_absolute() and root.is_dir() and exp.outside(root) == root, "ea2_root"
    )
    trials, inputs = files(root, args)
    banks = [root / ("ea2-bank-" + copy) for copy in COPIES]
    paths = [d / "manifest.jsonl" for d in banks]
    src = source()
    ref = lines(paths[0], MANIFEST)
    require(lines(paths[1], MANIFEST) == ref, "ea2_manifest")
    names = [f"tune-ea2-{i:04d}.wav" for i in range(1296)]

    def snapshot():
        items = inputs.copy()
        for i, d in enumerate(banks):
            require(
                d.resolve() == d
                and {p.name for p in d.iterdir()} == {"manifest.jsonl", *names},
                "ea2_listing",
            )
            for f in ("manifest.jsonl", *names):
                items[f"{i}/{f}"] = d / f
        return exp.stamps(items)

    stamps = snapshot()
    rows = readings(trials, inputs)
    comparisons = {
        key: score.summarize(ref, rows["a"], group)
        for key, group in rows.items()
        if key != "a"
    }
    # Only B promises identical PCM. Candidate endpoint arms may move
    # the boundary and must report their gains AND losses against A.
    changes = invariant(rows["a"], rows["b"])
    for i, (name, case) in enumerate(zip(names, ref, strict=True)):
        wav = read(banks[0] / name, 2**20)
        require(wav == read(banks[1] / name, 2**20), "ea2_wave_mismatch")
        check_pcm(wav, case, [group[i]["clip"] for group in rows.values()])
    require(
        stamps == snapshot()
        and source() == src
        and all(exp.digest(p) == MANIFEST for p in paths),
        "ea2_changed",
    )
    return dict(
        schema="nexa-ea2-audit-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        synthetic_pulse_only=True,
        preregistration=PLAN,
        source=src,
        manifest_sha256=MANIFEST,
        trials=trials,
        boundary_only_vetoes=changes,
        comparisons=comparisons,
    )


def run(root, arms, out, expected=None):
    require(
        out.parent == root
        and re.fullmatch("ea2-[a-z0-9-]+\\.json", out.name)
        and exp.outside(out) == out
        and not out.is_symlink(),
        "ea2_output",
    )
    if expected is None:
        require(not out.exists(), "ea2_exists")
    else:
        require(
            re.fullmatch("[a-f0-9]{64}", expected)
            and sha(read(out, 8 * 2**20)) == expected,
            "ea2_report",
        )
    data = encode(evaluate(root, arms))
    if expected is None:
        publish(out, data)
    require(
        read(out, 8 * 2**20) == data and (expected is None or sha(data) == expected),
        "ea2_drift",
    )
    return sha(data)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--arm",
        action="append",
        nargs=4,
        metavar=("NAME", "LABEL", "COMMIT", "SHA256"),
        required=True,
    )
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        print(run(a.root, a.arm, a.out, a.verify))
    except Invalid as exc:
        code = exc.args[0] if len(exc.args) == 1 else None
        print(
            code
            if type(code) is str and re.fullmatch(r"ea2_[a-z_]{1,40}", code)
            else "invalid records"
        )
        return 2
    except Exception:
        print("failed audit")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

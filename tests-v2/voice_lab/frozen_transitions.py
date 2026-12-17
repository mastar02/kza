"""TR1-P. Only the pinned synthetic transition test executables on Linux.

This launcher does not compile a target, select arbitrary tests or accept any
real home connection. A caller must authenticate its synthetic input contract
before constructing a batch. Verification of saved artifacts never runs Cargo.
"""

from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess
import sys

import boundary_proof as proof
import experiment as exp
import profile_execute as trial
import profile_stage as stage
import transition_score as tr
from experiment import Invalid, require
from hybrid_run import sha

PROGRAM = Path(
    "target/debug/build/nexa-brain/20fd2add1bb02302/out/voice_lab-20fd2add1bb02302"
)
TARGETS = {
    "50": (
        "4af7fe0d2f74095e28ba4170461b92f37707d49c",
        "5a806ee4ed3be6cab8a0644be2c14e0529475a2b1208a5755976abbaeeed15e7",
    ),
    "51": (
        "9a1ed0ce21d9a3e451208f095e9d61223107e376",
        "fa8bf751f23313c9f47bd2cf1c01cc066518b9fc986e4cbb8d05163d843b5e39",
    ),
    "52": (
        "7f4d90b84826350a6aa24f90d0b39f28c55950d4",
        "2b0c201ba98aa8f81ae18d76002023258205674c406e1b98adf2c291fe326c54",
    ),
    "52f": (
        "f42fff3ef2b84c0deec251d3bf26b48b73b7b632",
        "9c05c1b87026f6af42468e7fdfcfc1b72b88478c847659cb223d6d772f60ad03",
    ),
}
TEST = "synthetic_voice_transitions"


def identity(version):
    require(type(version) is str and version in TARGETS, "tr1p_version")
    commit, pin = TARGETS[version]
    return dict(commit=commit, executable=pin, test=TEST, concurrency=4)


def _git(brain, *args):
    return subprocess.run(
        ("git", *args),
        cwd=brain,
        env=trial._environment(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=20,
    ).stdout


def check(brain, version):
    trial._target(brain)
    meta = identity(version)
    require(
        sys.platform == "linux"
        and os.getuid() != 0
        and brain.is_absolute()
        and brain == brain.resolve(strict=True)
        and _git(brain, "rev-parse", "--show-toplevel") == os.fsencode(brain) + b"\n"
        and _git(brain, "rev-parse", "--verify", "HEAD")
        == meta["commit"].encode() + b"\n"
        and not _git(brain, "status", "--porcelain", "--untracked-files=all"),
        "tr1p_brain",
    )
    program = brain / PROGRAM
    desc = program.lstat()
    require(
        stat.S_ISREG(desc.st_mode)
        and desc.st_uid == os.getuid()
        and desc.st_nlink == 1
        and stat.S_IMODE(desc.st_mode) == 0o700
        and program.resolve(strict=True) == program
        and exp.digest(program) == meta["executable"]
        and os.path.samestat(desc, program.lstat()),
        "tr1p_binary",
    )
    return program, desc


def _invoke(brain, program, src, dest, initial, mode):
    env = {
        "LC_ALL": "C",
        "PATH": "/usr/bin:/bin",
        "CUDA_VISIBLE_DEVICES": "",
        "NEXA_LAB_INITIAL": initial,
        "NEXA_LAB_CONCURRENCY": "4",
        "NEXA_LAB_DECISIONS": str(src),
        "NEXA_LAB_TRANSITIONS": str(dest),
    }
    if proof.MODES[mode] is not None:
        env["NEXA_LAB_SUGGESTION"] = proof.MODES[mode]
    output = subprocess.run(
        (str(program), "--ignored", "--exact", TEST, "--test-threads=1"),
        cwd=brain,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        umask=0o077,
        timeout=trial.TIMEOUT,
        check=True,
    )
    summary = [s for s in output.stdout.splitlines() if s.startswith(b"test result: ")]
    require(
        len(summary) == 1
        and trial.SUMMARY.fullmatch(summary[0])
        and f"test {TEST} ... ok".encode() in output.stdout.splitlines(),
        "tr1p_test",
    )


def execute(brain, version, src, dest, pin, initial, mode):
    """Never re-use a previous output. Direct test harness with mock devices only."""
    try:
        require(
            type(initial) is str
            and initial in tr.INITIALS
            and type(mode) is str
            and mode in proof.MODES
            and type(pin) is str
            and src.parent == dest.parent
            and src != dest
            and src.suffix == dest.suffix == ".jsonl"
            and not os.path.lexists(dest),
            "tr1p_condition",
        )
        parent = stage.private(src.parent, folder=True)
        column = stage.locked(src, pin)
        reads = proof.records(column, canonical=True)
        require(
            all(
                r["schema"] == "nexa-synthetic-v1"
                and type(r["id"]) is str
                and r["id"]
                and type(r["clip"]) is int
                and r["clip"] >= 0
                for r in reads
            ),
            "tr1p_input",
        )
        keys = [(r["id"], r["clip"]) for r in reads]
        require(len(set(keys)) == len(keys), "tr1p_duplicate")
        program, before = check(brain, version)
        _invoke(brain, program, src, dest, initial, mode)
        _, after = check(brain, version)
        require(
            os.path.samestat(before, after)
            and os.path.samestat(parent, stage.private(src.parent, folder=True))
            and stage.locked(src, pin) == column,
            "tr1p_drift",
        )
        raw = stage.locked(dest)
        records = proof.records(raw, False)
        require(len(records) == len(keys), "tr1p_size")
        proof.bind_receipts(column, records, proof.MODES[mode])
        require(
            all(
                r["transition"]["before"]["light_on"] is (initial[:2] == "on")
                and r["transition"]["before"]["cosmos"] is initial.endswith("_on")
                for r in records
            ),
            "tr1p_initial",
        )
        # A batch digest does not identify the clip within the batch.
        # Reuse the scorer's exact, typed state and ordered slot checks.
        slots = trial.ep._slots(raw, keys)
        tr._project(slots, initial, (4, proof.MODES[mode]))
        return sha(raw)
    except (
        OSError,
        subprocess.SubprocessError,
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        OverflowError,
        RecursionError,
        RuntimeError,
        AttributeError,
    ):
        raise Invalid("tr1p_failure") from None

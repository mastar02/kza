"""Build the exact opt-in test and feed it synthetic F32LE over a pipe."""

import json
import os
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path

import experiment as exp
from experiment import require

TEST = "crates/nexa-audiod/tests/mic_masks.rs"
CARGO = [
    "cargo",
    "test",
    "--locked",
    "--offline",
    "-j1",
    "-p",
    "nexa-audiod",
    "--features",
    "hardware,voice-lab",
    "--test",
    "mic_masks",
    "--no-run",
    "--message-format=json",
]


def artifact(lines):
    records = [
        row
        for row in map(json.loads, lines)
        if row["reason"] == "compiler-artifact" and row.get("executable")
    ]
    matches = [
        r
        for r in records
        if r["target"]["name"] == "mic_masks" and r["target"]["kind"] == ["test"]
    ]
    require(len(matches) == 1, "wrong_artifact_count")
    record = matches[0]
    root = exp.ROOT
    exe = Path(record["executable"])
    debug = root / "target/debug"
    suffix = re.fullmatch(r"mic_masks-([a-f0-9]{16})", exe.name)
    require(
        record["profile"]["test"] is True
        and {"hardware", "voice-lab"} <= set(record["features"])
        and Path(record["manifest_path"]) == root / "crates/nexa-audiod/Cargo.toml"
        and Path(record["target"]["src_path"]) == root / TEST
        and suffix is not None
        and exe.parent
        in (
            debug / "deps",
            debug / "build/nexa-audiod" / suffix[1] / "out",
        )
        and exe.resolve() == exe
        and exe.is_file()
        and os.access(exe, os.X_OK),
        "wrong_artifact",
    )
    return exe


def build():
    result = subprocess.run(
        CARGO,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        cwd=exp.ROOT,
        env=exp.environment(),
        timeout=3600,
    )
    require(result.returncode == 0, "cargo_test_build")
    return artifact(result.stdout.splitlines())


@contextmanager
def stream(binary, folder, model, ort, result):
    env = exp.environment()
    env.update(
        ORT_DYLIB_PATH=str(ort),
        NEXA_MM1_FOLDER=str(folder),
        NEXA_MM1_MODEL=str(model),
        NEXA_MM1_RESULT=str(result),
    )
    cmd = [
        str(binary),
        "--ignored",
        "--exact",
        "synthetic_mic_masks",
        "--test-threads",
        "1",
    ]
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=exp.ROOT,
        env=env,
    ) as child:
        try:
            with child.stdin as pipe:
                yield pipe
            require(child.wait(timeout=120) == 0, "native_failed")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    require(not result.is_symlink() and result.is_file(), "missing_observation")

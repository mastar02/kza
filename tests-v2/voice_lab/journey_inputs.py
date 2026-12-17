"""FJ1-R. A pinned synthetic inventory, explicit order and native test target."""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat
import subprocess

import experiment as exp
import function_journey as fj
from experiment import require
from hybrid_run import encode, sha
import profile_stage as storage

MATRIX = "51e384d8b23f6bce0794729e4febe66f0ec7bc0679df901ee62ac0d572c77d6d"
ASSETS = "44fa430a1f83fe453e65848fd15c3dccdda70f5aaf36cda7fcd98e0e0a9d2ed8"
TEST = "journey::live_synthetic_house"
SCENES = ("solo", "delayed", "tie")
FAULTS = ("none", "reject_first", "ignore_first")
MODELS = ("silent", "turn_on", "turn_off")
ARMS = ("reference", "variant", "control", "wiring")
INITIALS = ("primary", "off_off", "on_off", "off_on", "on_on")
ORDERS = ("forward", "reverse")
DEFAULTS = dict(
    arm="reference",
    order="forward",
    batch=0,
    scene="solo",
    initial="primary",
    model="silent",
    fault="none",
)
# Independent of outcomes. This short connectivity check contains one
# switch, a query, a control and a compound command. Never pool with scores.
SMOKE = ("tune-0-000-0", "tune-0-012-0", "tune-0-017-0", "tune-0-005-0")


def schedule(cases, options):
    require(options.keys() == DEFAULTS.keys(), "fj_options")
    arm, n = options["arm"], options["batch"]
    require(
        arm in ARMS
        and options["scene"] in SCENES
        and options["fault"] in FAULTS
        and options["model"] in MODELS
        and options["initial"] in INITIALS
        and options["order"] in ORDERS
        and type(n) is int
        and 0 <= n < 16,
        "fj_options",
    )
    if arm == "wiring":
        keys = list(SMOKE)
        require(
            all(k in cases for k in keys)
            and [cases[k]["cohort"] for k in keys]
            == ["reference", "reference", "control", "reference"],
            "fj_wiring",
        )
    else:
        keys = [k for k, c in cases.items() if c["cohort"] == arm]
    if options["order"] == "reverse":
        keys.reverse()
    batch = keys[n * 80 : (n + 1) * 80]
    require(batch, "fj_batch")
    return [
        dict(
            id=k,
            scene=options["scene"],
            fault=options["fault"],
            model=options["model"],
            initial=cases[k]["initial"]
            if options["initial"] == "primary"
            else options["initial"],
        )
        for k in batch
    ]


def bank(root):
    storage.private(root, folder=True)
    cases, info = fj.load(root)
    require(info["matrix_sha256"] == MATRIX, "fj_matrix")
    return cases


def native_assets(root):
    # This existing, independently pinned inventory covers ONNX, the CPU
    # runtime, Parakeet and the original MA1 manifest. We use BA1 waves only.
    manifest = root / "rc47ma1b1" / "inputs.sha"
    raw = storage.locked(manifest, ASSETS)
    pairs = [line.split("  ") for line in raw.decode("ascii").splitlines()]
    require(len(pairs) == 13 and len({name for _, name in pairs}) == 13, "fj_assets")
    for pin, name in pairs:
        path = root / name
        require(
            path.resolve() == path and path.is_file() and exp.digest(path) == pin,
            "fj_asset",
        )
    return ASSETS


def git(wt, *args):
    return (
        subprocess.run(
            ["git", "-C", str(wt), *args], check=True, capture_output=True, timeout=60
        )
        .stdout.decode("utf-8")
        .strip()
    )


def target(wt: Path, binary: Path, revision: str, pin: str):
    require(
        re.fullmatch("[a-f0-9]{40}", revision) and re.fullmatch("[a-f0-9]{64}", pin),
        "fj_binary_pin",
    )
    require(
        wt.is_absolute()
        and wt.resolve() == wt
        and binary.resolve() == binary
        and binary.is_relative_to(wt)
        and exp.ROOT.resolve() != wt,
        "fj_binary",
    )
    relative = binary.relative_to(wt).as_posix()
    require(
        re.fullmatch(
            r"target/release/(?:deps|build/nexa-brain/[0-9a-f]{16}/out)/voice_lab-[0-9a-f]{16}",
            relative,
        ),
        "fj_release_test",
    )
    mode = binary.stat()
    require(
        stat.S_ISREG(mode.st_mode)
        and mode.st_uid == os.getuid()
        and stat.S_IMODE(mode.st_mode) & 0o022 == 0
        and os.access(binary, os.X_OK)
        and exp.digest(binary) == pin,
        "fj_binary",
    )
    require(
        git(wt, "rev-parse", "HEAD") == revision
        and not git(wt, "status", "--porcelain", "--untracked-files=all")
        and Path(git(wt, "rev-parse", "--show-toplevel")) == wt,
        "fj_checkout",
    )
    return dict(git=revision, sha256=pin, test=TEST, path=relative)


def environment(root, runtime, pin):
    return dict(
        PATH="/usr/bin:/bin",
        LC_ALL="C",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        ORT_DYLIB_PATH=str(root / "assets/lib/libonnxruntime.so"),
        NEXA_FJ_ROOT=str(root),
        NEXA_FJ_RUN=str(runtime),
        NEXA_FJ_PIN=pin,
    )


def rows(raw, order):
    result = [storage.record(line, "fj_observation") for line in raw.splitlines()]
    require(
        len(result) == len(order)
        and all(
            type(r) is dict
            and r.get("schema") == "nexa-synthetic-journey-r1"
            and encode(r.get("case")) == encode(c)
            and type(r.get("events")) is list
            and type(r.get("chunks")) is list
            and type(r.get("speech")) is list
            and all(
                type(r.get(k)) is dict for k in ("house", "history", "audio", "catalog")
            )
            for r, c in zip(result, order, strict=True)
        ),
        "fj_alignment",
    )
    return result


def identity(source, target_info, options, order):
    return dict(
        schema="nexa-synthetic-fj1-acquisition-v1",
        source=source,
        binary=target_info,
        options=options,
        cases=len(order),
        matrix=MATRIX,
        assets=ASSETS,
        schedule=sha(encode(order)),
        synthetic_only=True,
        physical_actions_measured=False,
        independent_validation=False,
        production_authorized_by_report=False,
    )

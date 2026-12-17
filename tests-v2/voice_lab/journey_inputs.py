"""FJ1-R. A pinned synthetic inventory, explicit order and native test target."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess

import experiment as exp
import function_journey as fj
import journey_identity as provenance
from experiment import require
from hybrid_run import encode, sha
import profile_stage as storage

MATRIX = "51e384d8b23f6bce0794729e4febe66f0ec7bc0679df901ee62ac0d572c77d6d"
ASSETS = "44fa430a1f83fe453e65848fd15c3dccdda70f5aaf36cda7fcd98e0e0a9d2ed8"
TEST = "journey::live_synthetic_house"
MARGIN_TEST = "journey::live_synthetic_margin"
SCHEMA = "nexa-synthetic-journey-r1"
MARGIN_SCHEMA = "nexa-synthetic-journey-lp5-b-r1"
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
    require(type(options) is dict and options.keys() == DEFAULTS.keys(), "fj_options")
    require(
        type(cases) is dict
        and all(
            type(k) is str
            and type(c) is dict
            and c.get("cohort") in ARMS[:3]
            and c.get("initial") in INITIALS[1:]
            for k, c in cases.items()
        ),
        "fj_cases",
    )
    arm, n = options["arm"], options["batch"]
    require(
        all(type(options[k]) is str for k in DEFAULTS if k != "batch")
        and arm in ARMS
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
    require(raw.isascii(), "fj_assets")
    pairs = [line.split("  ") for line in raw.decode("ascii").splitlines()]
    require(
        len(pairs) == 13
        and all(len(r) == 2 for r in pairs)
        and len({root / name for _, name in pairs}) == 13,
        "fj_assets",
    )
    for pin, name in pairs:
        path = root / name
        require(
            provenance.digest(pin)
            and path.is_relative_to(root)
            and ".." not in Path(name).parts
            and path.resolve() == path
            and path.is_file()
            and exp.digest(path) == pin,
            "fj_asset",
        )
    return ASSETS


def git(wt, *args):
    try:
        return (
            subprocess.run(
                ["git", "-C", str(wt), *args],
                check=True,
                capture_output=True,
                timeout=60,
            )
            .stdout.decode("utf-8")
            .strip()
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise exp.Invalid("fj_checkout") from None


def wire_schema(test):
    """Closed correspondence between an exact libtest name and every raw row."""
    require(type(test) is str and test in (TEST, MARGIN_TEST), "fj_binary")
    return MARGIN_SCHEMA if test == MARGIN_TEST else SCHEMA


def target(wt: Path, binary: Path, revision: str, pin: str, *, test=TEST):
    wire_schema(test)
    require(
        provenance.revision(revision) and provenance.digest(pin),
        "fj_binary_pin",
    )
    require(
        isinstance(wt, Path)
        and isinstance(binary, Path)
        and wt.is_absolute()
        and wt.resolve() == wt
        and binary.resolve() == binary
        and binary.is_relative_to(wt)
        and exp.ROOT.resolve() != wt,
        "fj_binary",
    )
    relative = binary.relative_to(wt).as_posix()
    require(
        provenance.RELEASE.fullmatch(relative),
        "fj_release_test",
    )
    require(binary.is_file(), "fj_binary")
    mode = binary.stat()
    require(
        stat.S_ISREG(mode.st_mode)
        and mode.st_uid == os.getuid()
        and stat.S_IMODE(mode.st_mode) & 0o6022 == 0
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
    return dict(git=revision, sha256=pin, test=test, path=relative)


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


def rows(raw, order, *, test=TEST):
    schema = wire_schema(test)
    require(
        type(raw) is bytes
        and 0 < len(raw) <= storage.LIMIT
        and raw.endswith(b"\n")
        and type(order) is list
        and 1 <= len(order) <= 80
        and raw.count(b"\n") == len(order),
        "fj_alignment",
    )
    result = [storage.record(line, "fj_observation") for line in raw[:-1].split(b"\n")]
    fields = set(
        "schema case origin_ms offset_ms end_ms consent_continuous drain_timeout audio events speech chunks history catalog house".split()
    )
    require(
        len(result) == len(order)
        and all(
            type(r) is dict
            and r.keys() == fields
            and r["schema"] == schema
            and encode(r["case"]) == encode(c)
            and type(r["origin_ms"]) is type(r["end_ms"]) is type(r["offset_ms"]) is int
            and 0 < r["origin_ms"] <= r["end_ms"] < 2**64
            and -(2**63) <= r["offset_ms"] < 2**63
            and type(r["consent_continuous"]) is type(r["drain_timeout"]) is bool
            and type(r["events"]) is list
            and len(r["events"]) <= 2048
            and all(
                type(e) is dict
                and e.keys() == {"event", "us", "body"}
                and type(e["event"]) is str
                and (e["us"] is None or (type(e["us"]) is int and 0 <= e["us"] < 2**64))
                for e in r["events"]
            )
            and type(r["chunks"]) is list
            and all(
                type(part) is dict
                and part.keys() == {"id", "zone", "samples", "end", "rate"}
                and type(part["id"]) is type(part["zone"]) is str
                and type(part["samples"]) is type(part["rate"]) is int
                and 0 <= part["samples"] < 2**64
                and 0 <= part["rate"] < 2**32
                and type(part["end"]) is bool
                for part in r["chunks"]
            )
            and type(r["speech"]) is list
            and all(type(x) is str for x in r["speech"])
            and all(
                type(r.get(k)) is dict for k in ("house", "history", "audio", "catalog")
            )
            for r, c in zip(result, order, strict=True)
        ),
        "fj_alignment",
    )
    return result


def identity(source, target_info, options, order):
    provenance.source(source)
    require(type(target_info) is dict, "fj_binary")
    test = target_info.get("test")
    wire_schema(test)
    provenance.binary(target_info, test)
    require(test == TEST or source["git"] != provenance.PRODUCER, "fj_producer")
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

"""Authenticate the neutral archive, original H90 shadows and pinned model pair."""

import hashlib
import platform
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import contrast_names as plain
import experiment as exp
import measure
import nbest
import phase_repeat as phase
import phase_repeat_inputs as inventory
import rate_views
import word_gap_inputs as archive
from experiment import require
from nbest import fingerprint

REGISTRATION = "b6cb9c435c8e01d20dac5cd989b9d2e7d6b2a989"
PLAN = "c1f07746f6aecf2c072a2ea2a9e91fb9a77b67c4446947432fb2af69e2cb1eb3"
MODEL = exp.WHISPER["large"]
# Same five-member bundle verified by signal_rpc, without importing its gRPC server.
LARGE = {
    "files": 5,
    "sha256": "db12093975db062581a0d41acf8862175cf00b4835cd3aff13db4bc81345e6f0",
}
# git show 0d442a94:<path> | sha256sum. Only these nonexecuted files changed.
# The current tree's digests are always captured independently in protocol.source.
ARCHIVE_AUX = {
    "crates/nexa-audiod/tests/voice_lab.rs": "b14e1d21d1946c4772f0ddd39ee9a708bdf9565fbda8cdc0a664fe7b1ac43db6",
    "crates/nexa-brain/tests/support/mod.rs": "e7ba69c9bfd72e2308c1cfbfafcb916f5d45fd704779dcc99a2437bd9f06cbff",
    "crates/nexa-brain/tests/voice_lab.rs": "35b5ca494ee0f83a25a27a4c8261142d30059edaa87cd29d616218c9dded01e2",
    "tests-v2/voice_lab/TIME_ORIGIN.md": "7bfdfa72629781e998084a1bd29ddc54c0e00a8a6711755dcb8a5fe0357ecdbd",
}


def source() -> dict:
    """Include the exact inherited readers, contrasts and frozen registration."""
    src = archive.source()
    for name in (
        "third_vote_report.py",
        "third_vote_inputs.py",
        "rebind_reads.py",
        "ablate_transcript.py",
        "large_pair.py",
        "large_pair_inputs.py",
        "large_pair_score.py",
        "LARGE_PAIR.md",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    plan = (
        (exp.LAB / "LARGE_PAIR.md")
        .read_bytes()
        .partition("\n## Ejecución reproducible".encode())[0]
    )
    require(hashlib.sha256(plan).hexdigest() == PLAN, "registration_changed")
    return src


def shadows(run: Path, expected: list[dict]) -> list[dict]:
    """Match each H90 record to the entire archived row, never by position alone."""
    path = run.with_name("reads.jsonl")
    data = measure.rows_by_clip(path)
    require(len(data) == len(expected), "wrong_shadow_count")
    result = []
    for item in expected:
        row = data[item["id"], item["clip"]]
        require(
            fingerprint(row) == item["original_row_sha256"]
            and type(row["kind"]) is int
            and row["kind"] in (1, 5)
            and type(row["solo"]) is type(row["leading_speech_cut"]) is bool
            and row["leading_speech_cut"] == item["reference"]["leading_speech_cut"]
            and isinstance(row["shadow"], str)
            and type(row["shadow_ms"]) is int
            and row["shadow_ms"] >= 0,
            "wrong_shadow",
        )
        result.append({k: row[k] for k in ("kind", "solo", "shadow", "shadow_ms")})
    return result


def catalog(args: Namespace, progress: dict) -> tuple:
    """Validate all four splits and both weight bundles before loading a decoder."""
    progress["stage"] = "reference"
    src = source()
    turbo = plain.decoder_options(exp.outside(args.assets), "plain")
    settings = {k: v for k, v in vars(turbo).items() if k != "assets"}
    candidate = settings | dict(engine="large", precision="int8_float16")
    large = SimpleNamespace(assets=turbo.assets, **candidate)
    packages = {
        k: rate_views.version(k) for k in (*nbest.PINS, "numpy", "psutil", "soundfile")
    }
    require(all(packages[k] == v for k, v in nbest.PINS.items()), "package_mismatch")
    refs, native = {}, {}
    for split in inventory.COUNTS:
        progress["stage"] = "reference_" + split
        params = getattr(args, split)
        refs[split] = inventory.reference(split, params, src, settings)
        expected = refs[split][1]
        if split == "controls":
            native[split] = [None] * len(expected)
        else:
            native[split] = shadows(Path(params[1]), expected)
    progress["stage"] = "repeat"
    historical = dict(runners=src["runners"] | ARCHIVE_AUX)
    prior = archive.check_repeat(args.repeat, historical, settings, refs)
    progress["stage"] = "weights"
    files = exp.artifact_files(turbo, {}) | exp.artifact_files(large, {})
    for path in files.values():
        require(exp.outside(path).is_file(), "invalid_weights")
    stamps = exp.stamps(files)
    weights = exp.fingerprint(files)
    require(
        all(
            weights == {nbest.MODEL: r[2]["model"], MODEL: LARGE} for r in refs.values()
        )
        and stamps == exp.stamps(files),
        "weights_mismatch",
    )
    protocol = dict(
        registration=REGISTRATION,
        plan_sha256=PLAN,
        source=src,
        options=dict(turbo=settings, large=candidate),
        models=weights,
        references={k: r[2] for k, r in refs.items()},
        native_sha256=fingerprint(native),
        repeat_auxiliary_sha256=ARCHIVE_AUX,
        repeat_run_sha256=archive.PREVIOUS,
        repeat_protocol_sha256=prior,
        recipe=dict(
            hz=16000,
            warmup_zeros=phase.WARMUP,
            splits=list(inventory.COUNTS),
            run_sha256=inventory.PINS,
            additional_padding=0,
        ),
        runtime=dict(
            python=platform.python_version(), arch=platform.machine(), packages=packages
        ),
    )
    return refs, native, large, protocol, stamps

"""Fixed holdout-only selection and byte-preserving transport for the array lab."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

import array_lab as lab
import array_onnx as engine
import array_onnx_p12 as probe
import array_persistence as tune
import corpus
import experiment as exp
import nbest
import rebind_reads as binder
from experiment import require

PROTOCOL = "ff23cd1ce4a43dd3b1f1c50f57810eeaa87f84bb"
BASE = "a0b544e16bb78843baba31a6d221c244f542758a"
TUNING = "e91dad12f28522e963724206f9a8f5f4aaac18ed98d009a3aa73446da2205a88"
RUNNERS = "106e9d20dadd307d507390e26ed8b9a84808612753b4dc14b0e149e0a126e9d7"
MANIFEST = "ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140"
VAD = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
ORT = "12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b"
VARIANTS = ("near", "far", "pause", "overlap")
DOCUMENT = "tests-v2/voice_lab/ARRAY_VALIDATION.md"
TRIALS = 1920
# These file slots are outside the tune manifest. No tune bank is consulted.
SLOTS = tuple(f"tune-2-{i}-0" for i in range(900, 930))


def source() -> dict:
    """Require the original vote, capture implementation and protocol history."""
    src = tune.source()
    require(nbest.fingerprint(src["runners"]) == RUNNERS, "changed_frozen_sources")
    parent = exp.version(["git", "rev-parse", PROTOCOL + "^"])
    original = exp.version(["git", "show", f"{PROTOCOL}:{DOCUMENT}"])
    require(
        parent == BASE
        and (exp.ROOT / DOCUMENT)
        .read_text(encoding="utf8")
        .startswith(original + "\n"),
        "different_protocol",
    )
    for name in (
        "ARRAY_VALIDATION.md",
        "array_validation_plan.py",
        "array_validation.py",
    ):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return src


def verify_tuning(path: Path) -> None:
    """Only the passing, externally pinned tune decision can open this test."""
    old = tune.checked(path, TUNING)
    require(
        old["schema"] == tune.SCHEMA
        and old["preregistration"] == tune.PROTOCOL
        and old["source"]["git"] == BASE
        and old["source"]["dirty"] is False
        and nbest.fingerprint(old["source"]["runners"]) == RUNNERS
        and old["matched_trials"] == tune.TRIALS
        and old["summary"]["candidate_for_independent_test"] is True
        and old["rollout_eligible"] is False,
        "wrong_tuning_decision",
    )


def model_pins(paths: tuple[Path, Path, Path] | None = None) -> dict:
    """Bind both heads, both front ends, VAD and ORT to the same inputs."""
    expected = dict(
        primary=binder.PRIMARY, probe=binder.PROBE, vad=VAD, onnxruntime=ORT
    )
    if paths:
        models, ort, head = paths
        primary = [
            exp.digest(exp.outside(models / "wakeword" / name)) for name in engine.WAKE
        ]
        actual = dict(
            primary=primary,
            probe=probe.pins(head),
            vad=exp.digest(exp.outside(models / engine.VAD)),
            onnxruntime=exp.digest(exp.outside(ort)),
        )
        require(actual == expected, "changed_model")
    return expected


def _words(text: str) -> tuple[str, ...]:
    plain = unicodedata.normalize("NFD", text.casefold())
    return tuple(
        re.findall(r"\w+", "".join(c for c in plain if not unicodedata.combining(c)))
    )


def independence() -> dict:
    """Verify cross-split separation using only the synthetic registries."""
    used = {_words(text) for text, _ in corpus.phrases("tune")}
    new = {_words(text) for text, kind in corpus.phrases("holdout") if kind != "none"}
    models = {
        split: {corpus.VOICE_HASHES[voice] for voice, _, _ in corpus.VOICES[split]}
        for split in ("tune", "holdout")
    }
    require(
        len(new) == 15
        and len(models["holdout"]) == 2
        and new.isdisjoint(used)
        and models["holdout"].isdisjoint(models["tune"]),
        "overlap_with_tuning",
    )
    return dict(
        requests=len(new),
        shared_phrases=0,
        shared_models=0,
        voices=[v[0] for v in corpus.VOICES["holdout"]],
    )


def make_plan(cases: dict, variant: str) -> dict:
    """Cross all held-out requests with the original eight array conditions."""
    require(variant in VARIANTS, "unknown_variant")
    index = VARIANTS.index(variant)
    requests = [
        i for i, (_, kind) in enumerate(corpus.phrases("holdout")) if kind != "none"
    ]
    samples, trials = [], []
    for voice in range(2):
        keys = [f"holdout-{voice}-{i:03}-{index}" for i in requests]
        for key in sorted(keys, key=lambda k: (lab.fixed(k), k)):
            case = cases.get(key, {})
            require(
                case.get("id") == key
                and case["split"] == "holdout"
                and case["request"] is case["named"] is True
                and case["profile"] == variant
                and case["onset"] >= 16 * lab.FRAME
                and case["end"] + 66 * lab.FRAME <= case["samples"],
                "invalid_holdout_case",
            )
            n = len(samples)
            samples.append(
                {k: case[k] for k in ("id", "sha256", "onset", "end", "samples")}
            )
            order = sorted(range(4), key=lambda role: lab.fixed(f"{key}/{role}"))
            for profile in lab.PROFILES:
                for rotation in range(4):
                    for release in (order, order[::-1]):
                        trials.append(
                            dict(
                                sample=n,
                                profile=profile,
                                rotation=rotation,
                                order=release,
                                seed=lab.fixed(key),
                            )
                        )
    require(len(samples) == len(SLOTS) and len(trials) == TRIALS, "wrong_grid")
    return dict(samples=samples, trials=trials, profiles=lab.PROFILES)


def plans(bank: Path) -> dict:
    """Check the immutable manifest before opening any waveform."""
    manifest = bank / "manifest.jsonl"
    require(
        bank.name == "holdout"
        and not bank.is_symlink()
        and exp.outside(bank).name == "holdout"
        and not manifest.is_symlink()
        and exp.digest(manifest) == MANIFEST,
        "wrong_holdout",
    )
    cases, identity = exp.validate_bank(bank)
    require(
        identity == dict(split="holdout", cases=280, manifest_sha256=MANIFEST),
        "invalid_manifest",
    )
    matrices = {variant: make_plan(cases, variant) for variant in VARIANTS}
    unique = {s["sha256"] for plan in matrices.values() for s in plan["samples"]}
    require(len(unique) == len(SLOTS) * len(VARIANTS), "duplicate_wav")
    return dict(bank=identity, independence=independence(), plans=matrices)


def transport(plan: dict) -> dict:
    """Only the native loader receives aliases. Trials and labels are unchanged."""
    return plan | dict(
        samples=[
            source | dict(id=alias)
            for source, alias in zip(plan["samples"], SLOTS, strict=True)
        ]
    )


def copy_batch(bank: Path, plan: dict, directory: Path) -> None:
    """Populate a new private temporary directory with exact registered bytes."""
    directory.mkdir(mode=0o700)
    for sample, alias in zip(plan["samples"], SLOTS, strict=True):
        require(re.fullmatch(r"holdout-[01]-\d{3}-[0-3]", sample["id"]), "bad_id")
        src = bank / (sample["id"] + ".wav")
        require(src.is_file() and not src.is_symlink(), "bad_wave")
        data = src.read_bytes()
        require(hashlib.sha256(data).hexdigest() == sample["sha256"], "changed_wave")
        with (directory / (alias + ".wav")).open("xb") as out:
            out.write(data)
    check_batch(plan, directory)


def check_batch(plan: dict, directory: Path) -> None:
    """Bind every transport slot to its exact source wave, also after inference."""
    require(
        not directory.is_symlink()
        and set(p.name for p in directory.iterdir()) == {s + ".wav" for s in SLOTS},
        "unexpected_transport_file",
    )
    for sample, alias in zip(plan["samples"], SLOTS, strict=True):
        path = directory / (alias + ".wav")
        require(
            path.is_file()
            and not path.is_symlink()
            and exp.digest(path) == sample["sha256"],
            "changed_copy",
        )

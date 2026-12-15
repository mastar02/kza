"""Ensayo sintético local. No lee grabaciones, no publica ni controla dispositivos."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import signal
import struct
import subprocess
import sys
import time
import wave
from datetime import UTC, datetime
from pathlib import Path

import corpus
import measure
import recognize
from corpus import digest

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
WHISPER = {"turbo": "whisper-v3-turbo", "large": "whisper-large-v3"}
PARAKEET = "nemo-parakeet-tdt-0.6b-v3"
# Fixed competing names and everyday words. Never accept arbitrary private
# vocabulary through this diagnostic or pass a contextualized name to Brain.
LEXICONS = {
    "name": "Nexa",
    "contrast": "Alexa, Nexo, Lexa, Nexa, Nexus, mesa, Anexa, esa, no, nunca",
    "rooms": "luz, luces, escritorio, living, cocina, hall, aire, hora, temperatura",
}
RUNNERS = [
    *(
        LAB / name
        for name in (
            "experiment.py",
            "corpus.py",
            "recognize.py",
            "measure.py",
            "challenge.py",
            "whisper_bridge.c",
        )
    ),
    ROOT / "crates/nexa-audiod/tests/voice_lab.rs",
    ROOT / "crates/nexa-brain/tests/voice_lab.rs",
    ROOT / "crates/nexa-brain/tests/support/mod.rs",
    ROOT / "workers/nexa-ml/src/nexa_ml/whisper_slot.py",
    ROOT / "Cargo.lock",
]


class Invalid(Exception):
    """A fixed reason code with no input, paths, exception details or child output."""


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Opciones inválidas. Consultá --help.\n")


def require(ok, reason):
    if not ok:
        raise Invalid(reason)


def args_for(argv):
    p = Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("bank", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--engine", required=True, choices=[*recognize.ENGINES, "parakeet"])
    p.add_argument(
        "--mode", default="native", choices=["native", "oracle", "challenge", "frozen"]
    )
    p.add_argument("--compare", type=Path)
    p.add_argument(
        "--consensus-sha256",
        help="SHA-256 del manifiesto del banco separado de controles completos.",
    )
    p.add_argument(
        "--capture-change",
        action="append",
        choices=measure.CAPTURE_CHANGES,
        default=[],
        help="Cambio intencional de implementación en captura al comparar arquitecturas.",
    )
    p.add_argument("--force", type=float)
    p.add_argument("--suggestion", choices=["turn_on", "turn_off"])
    p.add_argument("--concurrency", type=int, choices=[1, 2, 4])
    p.add_argument("--models", type=Path)
    p.add_argument("--ort", type=Path)
    p.add_argument("--bridge", type=Path)
    p.add_argument("--wake", type=Path)
    p.add_argument("--threshold", type=float)
    p.add_argument(
        "--settle-ms",
        type=int,
        choices=measure.SETTLE_MS,
        help="Ensayo post-wake sólo en captura nativa. 0 mantiene el cierre original.",
    )
    p.add_argument("--primary-only", action="store_true")
    p.add_argument("--probe", type=Path)
    p.add_argument("--probe-min", type=float)
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument(
        "--precision", choices=["float16", "float32", "int8_float16", "int8"]
    )
    p.add_argument("--cpu-threads", type=int, choices=[1, 2, 4])
    p.add_argument("--beam", type=int, choices=[1, 3, 5])
    p.add_argument("--chunk", type=int, choices=[80, 160, 560, 1120])
    context = p.add_mutually_exclusive_group()
    context.add_argument("--hints", action="store_true")
    context.add_argument("--lexicon", choices=LEXICONS)
    return p.parse_args(argv)


def settings(a):
    """Return only effective decoder options, also checked against its own metadata."""
    native = a.mode == "native"
    frozen = a.mode == "frozen"
    whisper = a.engine in WHISPER
    brain = whisper and a.mode in ("native", "challenge")
    require(not a.lexicon or (frozen and whisper), "lexicon_requires_frozen_whisper")
    if not native:
        require(
            not a.primary_only
            and a.wake is None
            and a.threshold is None
            and a.settle_ms is None
            and a.probe is None
            and a.probe_min is None,
            "capture_options_require_native",
        )
    if a.mode == "challenge":
        require(
            whisper and a.force is not None and 0.4 <= a.force <= 1, "invalid_challenge"
        )
    else:
        require(a.force is None, "forced_scores_only_for_challenge")
    require(not frozen or a.compare, "frozen_requires_reference")
    require(
        not a.compare or frozen or (native and whisper),
        "comparison_requires_native_whisper",
    )
    require(
        not a.capture_change or (native and a.compare),
        "capture_change_requires_comparison",
    )
    require(not a.suggestion or brain, "suggestion_requires_brain")
    require(not a.concurrency or brain, "concurrency_requires_brain")
    require((a.probe is None) == (a.probe_min is None), "incomplete_probe")
    require(a.probe_min is None or 0.55 <= a.probe_min <= 1, "invalid_probe_min")
    require(a.threshold is None or 0.01 <= a.threshold <= 1, "invalid_threshold")
    require((a.engine == "whisper.cpp") == bool(a.bridge), "invalid_bridge")
    require(a.engine == "nemotron" or not a.chunk, "invalid_chunk")
    require(
        a.engine != "parakeet" or a.mode in ("oracle", "frozen"),
        "parakeet_requires_oracle_or_frozen",
    )
    require(
        native or a.engine == "parakeet" or not (a.models or a.ort), "unused_models"
    )
    opts = {"engine": a.engine, "pad": 0}
    if frozen:
        opts["frozen"] = True
    if whisper:
        device = a.device or "cuda"
        precision = a.precision or ("int8" if device == "cpu" else "float16")
        require(
            device != "cpu" or precision in ("float32", "int8"), "invalid_cpu_precision"
        )
        opts.update(
            device=device,
            precision=precision,
            beam=a.beam or 5,
            hints=a.hints,
            vad=False,
        )
        if native:
            opts["reread"] = 320
        if a.lexicon:
            opts["vocabulary"] = LEXICONS[a.lexicon]
    else:
        require(
            not (a.precision or a.beam or a.hints or a.device == "cuda"),
            "whisper_options",
        )
    if whisper or a.engine in ("qwen3", "whisper.cpp"):
        opts["cpu_threads"] = a.cpu_threads or 2
    else:
        require(a.cpu_threads is None, "unused_thread_count")
    if a.engine == "nemotron":
        opts["chunk"] = a.chunk or 160
    return opts


def outside(path):
    resolved = path.resolve()
    require(
        not resolved.is_relative_to(ROOT)
        and not any((p / ".git").exists() for p in (resolved, *resolved.parents)),
        "path_inside_git",
    )
    return resolved


def expected_grid(split, phrases, profiles):
    return {
        f"{split}-{v}-{i:03}-{p}"
        for v in range(len(corpus.VOICES[split]))
        for i in range(len(phrases))
        for p in range(len(profiles))
    }


def validate_bank(bank, consensus_sha256=None):
    """Check the registered synthetic phrase/voice/label and PCM before any replay."""
    if consensus_sha256 is not None:
        import consensus

        return consensus.validate(bank, consensus_sha256)
    manifest = bank / "manifest.jsonl"
    require(not manifest.is_symlink(), "invalid_manifest")
    fingerprint = digest(manifest)
    cases = recognize.indexed(manifest)
    split = next(iter(cases.values()))["split"]
    phrases = corpus.phrases(split)
    profiles = (
        ("near", "far") if split == "tune" else ("near", "far", "pause", "overlap")
    )
    require(cases.keys() == expected_grid(split, phrases, profiles), "incomplete_grid")
    for key, row in cases.items():
        measure.check_case(key, row)
        _, v, i, p = key.split("-")
        name, speaker, speed = corpus.VOICES[split][int(v)]
        if split == "blind":
            recipe = corpus.blind_recipe(int(v), int(i), int(p))
            speed = recipe["length_scale"]
            require(
                all(k in row and row[k] == value for k, value in recipe.items()),
                "blind_recipe_changed",
            )
        require(
            key == f"{split}-{int(v)}-{int(i):03}-{int(p)}"
            and row["split"] == split
            and (row["text"], row["expected"]) == phrases[int(i)]
            and row["profile"] == profiles[int(p)]
            and (row["voice"], row["speaker"], row["length_scale"])
            == (name, speaker, speed)
            and row["voice_sha256"] == corpus.VOICE_HASHES[name],
            "unknown_synthetic_case",
        )
        margin = 4 * corpus.FRAME
        require(
            row["onset"] >= margin and row["end"] + margin <= row["samples"],
            "oracle_margin",
        )
        path = bank / (key + ".wav")
        require(
            not path.is_symlink() and digest(path) == row["sha256"], "wav_hash_mismatch"
        )
        with wave.open(str(path), "rb") as f:
            require(
                (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes())
                == (corpus.HZ, 1, 2, row["samples"])
                and not row["samples"] % corpus.FRAME,
                "waveform_format",
            )
    require(digest(manifest) == fingerprint, "manifest_changed")
    return cases, {"split": split, "cases": len(cases), "manifest_sha256": fingerprint}


def artifact_files(a, opts):
    """Match filenames and precision selection in the native and Python adapters."""
    files = {}

    def add(role, path):
        require(path.is_file(), "missing_model_or_runtime")
        files[role] = path

    def bundle(role, root):
        members = sorted(p for p in root.rglob("*") if p.is_file())
        require(members, "empty_model_bundle")
        for p in members:
            add(f"{role}/{p.relative_to(root).as_posix()}", p)

    def wake(role, path):
        add(role, path)
        for name in ("melspectrogram.onnx", "embedding_model.onnx"):
            add(role + "/" + name, path.with_name(name))

    if a.mode == "native":
        wake("wake", a.wake or a.models / "wakeword/nexa.onnx")
        if a.probe:
            wake("probe", a.probe)
        add("vad", a.models / "vad/silero_vad.onnx")
    if a.mode == "native" or a.engine == "parakeet":
        if a.ort:
            add("onnxruntime", a.ort)
        path = a.models / "stt" / PARAKEET
        pair = ("encoder-model", "decoder_joint-model")
        full = all((path / f"{k}.onnx").is_file() for k in pair)
        suffix = ".onnx" if full else ".int8.onnx"
        for name in ("nemo128.onnx", "vocab.txt", *(k + suffix for k in pair)):
            add(PARAKEET + "/" + name, path / name)
        for data in path.glob("*.data"):
            add(PARAKEET + "/" + data.name, data)
    candidates = a.assets / "candidates"
    if a.engine in WHISPER:
        model = WHISPER[a.engine]
        path = a.assets / "models" / model
        for name in ("model.bin", "tokenizer.json", "config.json"):
            add(model + "/" + name, path / name)
        bundle(model, path)
    elif a.engine == "nemotron":
        name = f"sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-{opts['chunk']}ms-int8-2026-06-11"
        for member in (
            "tokens.txt",
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "joiner.int8.onnx",
        ):
            add(name + "/" + member, candidates / name / member)
    elif a.engine == "qwen3":
        name = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
        for member in ("conv_frontend.onnx", "encoder.int8.onnx", "decoder.int8.onnx"):
            add(name + "/" + member, candidates / name / member)
        bundle(name + "/tokenizer", candidates / name / "tokenizer")
    elif a.engine.startswith("vosk"):
        name = "vosk-model-small-es-0.42"
        bundle(name, candidates / name)
    elif a.engine == "whisper.cpp":
        add("bridge", a.bridge)
        add("ggml-large-v3-turbo-q5_0.bin", candidates / "ggml-large-v3-turbo-q5_0.bin")
    return files


def fingerprint(files):
    # Save no user-supplied filenames. A group hash binds all member names and bytes.
    grouped = {}
    for name, path in sorted(files.items()):
        role, _, member = name.partition("/")
        grouped.setdefault(role, []).append((member, digest(path)))
    return {
        role: {
            "files": len(items),
            "sha256": items[0][1]
            if len(items) == 1
            else hashlib.sha256(json.dumps(items).encode()).hexdigest(),
        }
        for role, items in grouped.items()
    }


def stamps(files):
    # Reading weights changes atime on some filesystems. Only bind identity and contents.
    result = {}
    for key, path in files.items():
        s = path.stat()
        result[key] = s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
    return result


def environment():
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("NEXA_", "HA_", "HASS_", "HOME_ASSISTANT_"))
    }
    env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        CARGO_NET_OFFLINE="true",
        # A shared target directory can reuse stale generated protobuf
        # bindings across detached worktrees, even on a clean checkout.
        CARGO_TARGET_DIR=str(ROOT / "target"),
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(ROOT / "workers/nexa-ml/src"),
    )
    return env


def version(argv):
    return subprocess.run(
        argv,
        cwd=ROOT,
        env=environment(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=30,
        text=True,
    ).stdout.strip()


def source():
    head = version(["git", "rev-parse", "--verify", "HEAD"])
    require(re.fullmatch("[0-9a-f]{40}", head), "unknown_checkout")
    require(
        not version(["git", "status", "--porcelain", "--untracked-files=all"]),
        "dirty_checkout",
    )
    return {
        "git": head,
        "dirty": False,
        "runners": {p.relative_to(ROOT).as_posix(): digest(p) for p in RUNNERS},
    }


def invoke(argv, env):
    # An interrupted experiment must not leave cargo's native children
    # decoding in the background. Each stage owns only its own process group.
    with subprocess.Popen(
        argv,
        cwd=ROOT,
        env=env,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as child:
        try:
            return child.wait(timeout=3 * 60 * 60)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise Invalid(
                "stage_timeout"
                if isinstance(error, subprocess.TimeoutExpired)
                else "interrupted"
            ) from None


def read_json(path):
    with path.open(encoding="utf8") as f:
        return json.load(f)


def baseline(path, cases, fingerprint, run):
    report = read_json(path)
    require(
        report["manifest"] == fingerprint
        and report["cases"].keys() == cases.keys()
        and report["scope"] == "synthetic_single_room"
        and report["production_authorized_by_report"] is False
        and all(
            re.fullmatch("[a-f0-9]{64}", report[k])
            for k in ("capture_sha256", "reads_sha256", "receipts_sha256")
        ),
        "baseline_not_paired",
    )
    index = path.with_name("run.json")
    require(index.is_file() and not index.is_symlink(), "baseline_run_required")
    prior = read_json(index)
    require(
        prior["schema"] == "nexa-experiment-v2"
        and prior["state"] in ("complete", "blocked")
        and prior["mode"] == "native"
        and prior["source"]["dirty"] is False
        and re.fullmatch("[a-f0-9]{40}", prior["source"]["git"])
        and prior["bank"] == run["bank"]
        and prior["artifacts"]["report.json"] == digest(path),
        "baseline_changed",
    )
    require(
        prior["concurrency"] == run["concurrency"]
        and prior["suggestion"] == run["suggestion"]
        and "forced_score" not in prior,
        "incompatible_simulation",
    )
    files = {
        key: path.with_name(key + ".jsonl") for key in ("capture", "reads", "receipts")
    }
    for key, item in files.items():
        require(
            item.is_file()
            and not item.is_symlink()
            and prior["artifacts"][item.name]
            == report[key + "_sha256"]
            == digest(item),
            "baseline_changed",
        )
    receipts = measure.rows_by_clip(files["receipts"])
    expected = list(bytes.fromhex(report["reads_sha256"]))
    require(
        all(
            row["input_sha256"] == expected
            and row["concurrency"] == run["concurrency"]
            and row["suggestion"] == run["suggestion"]
            for row in receipts.values()
        ),
        "baseline_receipts",
    )
    try:
        report = measure.reference(path, cases, fingerprint)
    except ValueError:
        raise Invalid("baseline_inconsistent") from None
    # Vary the architecture deliberately. Bind the sources and explicitly
    # name which experimental factors changed. The mock world stays fixed.
    run["baseline_run_sha256"] = digest(index)
    run["baseline_git"] = prior["source"]["git"]
    # Older native experiments had only the original endpoint.
    prior["capture"].setdefault("settle_ms", 0)
    run["changed_factors"] = [
        field
        for field in ("source", "engine", "decoder", "capture", "models")
        if prior[field] != run[field]
    ]
    # Decoder packages become available only on final verification.
    if "packages" in run["dependencies"] and (
        prior["dependencies"] != run["dependencies"]
        or prior["models"].get("onnxruntime") != run["models"]["onnxruntime"]
    ):
        run["changed_factors"].append("dependencies")
    changes = set(run["declared_capture_changes"])
    if prior["capture"]["settle_ms"] != run["capture"]["settle_ms"]:
        changes.add("segmentation")
    if {**prior["capture"], "settle_ms": run["capture"]["settle_ms"]} != run["capture"]:
        changes.add("capture")
    for role in ("wake", "probe", "vad", PARAKEET):
        if prior["models"].get(role) != run["models"].get(role):
            changes.add("parakeet" if role == PARAKEET else role)
    run["capture_changes"] = sorted(changes)
    return report


def frozen_reference(path, cases, bank):
    """Only complete native v2 evidence can establish the original ASR inputs."""
    index = path.with_name("run.json")
    require(
        path.name == "report.json" and index.is_file() and not index.is_symlink(),
        "invalid_frozen_reference",
    )
    prior = read_json(index)
    engine = prior["engine"]
    brain = engine in WHISPER
    require(
        prior["schema"] == "nexa-experiment-v2"
        and prior["state"] in ("complete", "blocked")
        and prior["mode"] == "native"
        and prior["scope"] == ("synthetic_pipeline" if brain else "recognition_only")
        and prior["production_authorized_by_report"] is False
        and prior["bank"] == bank
        and prior["source"]["dirty"] is False
        and re.fullmatch("[a-f0-9]{40}", prior["source"]["git"])
        and engine in recognize.ENGINES
        and "forced_score" not in prior,
        "invalid_frozen_reference",
    )
    names = ["report.json", "reads.jsonl", "reads.meta.json", "capture.jsonl"]
    if brain:
        names.append("receipts.jsonl")
    for name in names:
        item = path.with_name(name)
        require(
            item.is_file()
            and not item.is_symlink()
            and prior["artifacts"][name] == digest(item),
            "frozen_artifact_changed",
        )
    manifest = bank["manifest_sha256"]
    capture = path.with_name("capture.jsonl")
    reads = path.with_name("reads.jsonl")
    events = recognize.indexed(capture)
    meta = read_json(path.with_name("reads.meta.json"))
    require(
        list(events) == list(cases)
        and meta["mode"] == "native"
        and meta["capture"] == prior["artifacts"][capture.name]
        and meta["manifest"] == manifest
        and meta["git"] == prior["source"]["git"]
        and meta["runner"]
        == prior["source"]["runners"]["tests-v2/voice_lab/recognize.py"]
        and meta["options"] == prior["decoder"]
        and meta["options"]["engine"] == engine
        and meta["options"]["pad"] == 0
        and not meta["options"].get("vad")
        and meta["rows"] == sum(len(event["clips"]) for event in events.values()),
        "frozen_provenance",
    )
    if brain:
        measure.reference(path, cases, manifest)
    else:
        report = read_json(path)
        current = measure.evidence(cases, manifest, capture, reads, None)
        require(all(report[k] == v for k, v in current.items()), "frozen_inconsistent")
    return {
        "git": prior["source"]["git"],
        "engine": engine,
        "run_sha256": digest(index),
        "report_sha256": prior["artifacts"][path.name],
        "reads_sha256": prior["artifacts"][reads.name],
        "capture_sha256": prior["artifacts"][capture.name],
        "asr_input_sha256": measure.capture_keys(events)["asr_input_sha256"],
    }


def verify_crops(bank, cases, events, rows):
    """Independently reconstruct decoder input bytes from the PCM16 WAV."""
    expected = [(key, i) for key in cases for i in range(len(events[key]["clips"]))]
    require(list(rows) == expected, "frozen_clip_order")
    for key, i in expected:
        row = rows[key, i]
        clip = events[key]["clips"][i]
        start, end = clip["start"], clip["end"]
        require(
            type(start) is int
            and type(end) is int
            and 0 <= start < end <= cases[key]["samples"]
            and row["sha256"] == cases[key]["sha256"]
            and all(type(row[k]) is int for k in ("start", "end", "samples"))
            and row["start"] == start
            and row["end"] == end
            and row["samples"] == end - start,
            "frozen_crop_mismatch",
        )
        require(
            not {
                "score",
                "kind",
                "admitted",
                "posts",
                "confirmed",
                "shadow",
            }.intersection(row),
            "unexpected_frozen_decision",
        )
        with wave.open(str(bank / (key + ".wav")), "rb") as wav:
            wav.setpos(start)
            raw = wav.readframes(end - start)
        require(
            len(raw) == (end - start) * 2
            and row["pcm_f32le_sha256"]
            == recognize.pcm_digest(
                sample / 32768.0 for (sample,) in struct.iter_unpack("<h", raw)
            ),
            "frozen_pcm_mismatch",
        )


def validate_reads(a, cases, capture, reads, opts, run):
    """Reject an incomplete pair before invoking even the isolated mock brain."""
    rows = measure.rows_by_clip(reads)
    events = recognize.indexed(capture) if capture else None
    frozen = a.mode == "frozen"
    if frozen:
        verify_crops(a.bank, cases, events, rows)
    else:
        measure.score(cases, events, rows, None)
        if events is not None:
            require(
                all(
                    math.isclose(c["threshold"], a.threshold, abs_tol=1e-6)
                    for c in events.values()
                ),
                "threshold_mismatch",
            )
            require(
                all(
                    c.get("settle_ms", 0) == run["capture"]["settle_ms"]
                    for c in events.values()
                ),
                "settle_mismatch",
            )
    if a.engine != "parakeet":
        meta = read_json(reads.with_suffix(".meta.json"))
        require(
            meta["git"] == run["source"]["git"]
            and meta["runner"] == digest(LAB / "recognize.py")
            and meta["options"] == opts
            and meta["rows"] == len(rows)
            and meta["manifest"] == run["bank"]["manifest_sha256"]
            and meta["capture"] == (digest(capture) if capture else None)
            and meta["device"] == opts.get("device", "cpu")
            and meta["mode"] == (a.mode if capture else "known_boundaries"),
            "asr_provenance",
        )
        run["dependencies"]["packages"] = meta["packages"]
    for (key, clip), row in rows.items():
        require(
            row["schema"] == "nexa-synthetic-v1"
            and len(row["reads"]) == (2 if "reread" in opts else 1),
            "invalid_reads",
        )
        if "reread" in opts:
            require(row["reread_padding_ms"] == opts["reread"], "wrong_reread")
        if events is None:
            case = cases[key]
            require(
                row["samples"] == case["end"] - case["onset"] + 10240,
                "wrong_oracle_crop",
            )
        elif not frozen:
            cut = events[key]["clips"][clip].get("leading_speech_cut", False)
            require(
                type(cut) is bool and row.get("leading_speech_cut", False) is cut,
                "cut_mismatch",
            )
        for read in row["reads"]:
            require(isinstance(read["text"], str), "invalid_text")
            if frozen and a.engine not in WHISPER:
                require(
                    not {
                        "avg_logprob",
                        "compression_ratio",
                        "no_speech_prob",
                    }.intersection(read),
                    "unexpected_frozen_confidence",
                )
            if a.engine in WHISPER:
                require(
                    read["model_id"] == WHISPER[a.engine]
                    and all(
                        type(read.get(k)) in (int, float) and math.isfinite(read[k])
                        for k in ("avg_logprob", "compression_ratio", "no_speech_prob")
                    )
                    and 0 <= read["no_speech_prob"] <= 1,
                    "missing_whisper_evidence",
                )
    run["read_clips"] = len(rows)


def preflight(a, run):
    """Bind the current checkout, inputs and selected adapters before spending compute."""
    run["stage"] = "preflight"
    opts = settings(a)
    a.bank = outside(a.bank)
    a.assets = a.assets.absolute()
    a.models = (a.models or a.assets / "models").absolute()
    if a.mode == "native" or a.engine == "parakeet":
        if not a.ort and os.environ.get("ORT_DYLIB_PATH"):
            a.ort = Path(os.environ["ORT_DYLIB_PATH"])
        require(a.ort is not None, "ort_library_required")
    run["source"] = source()
    deps = run["dependencies"] = {
        "python": platform.python_version(),
        "os": platform.system(),
        "arch": platform.machine(),
    }
    if a.mode in ("native", "challenge") or a.engine == "parakeet":
        deps.update(
            cargo=version(["cargo", "--version"]), rustc=version(["rustc", "--version"])
        )
    if a.mode == "native" or a.engine == "parakeet":
        deps["onnxruntime"] = "fingerprinted"
    run["decoder"] = opts
    if a.mode in ("native", "challenge") and a.engine in WHISPER:
        run["concurrency"] = a.concurrency or 1
    if a.mode == "native":
        a.threshold = 0.4 if a.threshold is None else a.threshold
        run["capture"] = {
            "threshold": a.threshold,
            "settle_ms": a.settle_ms or 0,
            "primary_only": a.primary_only,
            "probe_min": a.probe_min,
            "custom_wake": bool(a.wake),
        }
    elif a.mode != "frozen":
        run["oracle_margin_ms"] = 320
    if a.force is not None:
        run["forced_score"] = a.force
    run["stage"] = "bank"
    require(
        a.consensus_sha256 is None or (a.mode == "native" and a.engine in WHISPER),
        "consensus_native_only",
    )
    cases, run["bank"] = validate_bank(a.bank, a.consensus_sha256)
    manifest = run["bank"]["manifest_sha256"]
    require(a.mode != "challenge" or run["bank"]["split"] == "guard", "guard_only")
    previous = None
    run["stage"] = "models"
    files = artifact_files(a, opts)
    if a.mode == "frozen":
        for path in files.values():
            outside(path)
    initial = stamps(files)
    run["models"] = fingerprint(files)
    if a.mode == "frozen":
        run["stage"] = "frozen_reference"
        require(not a.compare.is_symlink(), "invalid_frozen_reference")
        a.compare = outside(a.compare)
        run["frozen_reference"] = frozen_reference(a.compare, cases, run["bank"])
    elif a.compare:
        run["stage"] = "baseline"
        run["declared_capture_changes"] = sorted(set(a.capture_change))
        a.compare = outside(a.compare)
        run["baseline_sha256"] = digest(a.compare)
        previous = baseline(a.compare, cases, manifest, run)
    return cases, previous, initial


def stage(run, name, cmd, output, extra=None):
    run["stage"] = name
    require(not output.exists(), "existing_output")
    env = environment()
    env.update(extra or {})
    start = time.monotonic()
    code = invoke([str(arg) for arg in cmd], env)
    run["steps"].append(
        {
            "name": name,
            "exit": code,
            "wall_ms": round((time.monotonic() - start) * 1000),
        }
    )
    require(code == 0, "child_failed")
    require(output.is_file() and not output.is_symlink(), "missing_output")
    run["artifacts"][output.name] = digest(output)


def rust(run, test, output, variables, ort=None):
    brain = test == "synthetic_voice_decisions"
    crate = "nexa-brain" if brain else "nexa-audiod"
    cmd = ["cargo", "test", "--locked", "--offline", "-p", crate]
    env = {"NEXA_LAB_" + k: str(v) for k, v in variables.items()}
    if not brain:
        features = (
            "hardware,voice-lab"
            if test == "synthetic_capture" and "SETTLE_MS" in variables
            else "hardware"
        )
        cmd.extend(["--features", features])
        if ort:
            env["ORT_DYLIB_PATH"] = str(ort.absolute())
    cmd.extend(["--test", "voice_lab", "--", "--ignored", "--exact", test])
    stage(run, test, cmd, output, env)


def recognize_bank(a, run, cases):
    opts = run["decoder"]

    inputs = {"BANK": a.bank, "MODELS": a.models}
    capture = None
    if a.mode == "native":
        capture = a.output / "capture.jsonl"
        variables = dict(inputs, CAPTURE=capture, THRESHOLD=a.threshold)
        if a.settle_ms:
            variables["SETTLE_MS"] = a.settle_ms
        if a.primary_only:
            variables["PRIMARY_ONLY"] = 1
        if a.wake:
            variables["WAKE"] = a.wake.absolute()
        if a.probe:
            variables.update(PROBE=a.probe.absolute(), PROBE_MIN=a.probe_min)
        rust(run, "synthetic_capture", capture, variables, a.ort)
    elif a.mode == "frozen":
        run["stage"] = "frozen_capture"
        capture = a.output / "capture.jsonl"
        with capture.open("xb") as out:
            out.write(a.compare.with_name("capture.jsonl").read_bytes())
        run["artifacts"][capture.name] = digest(capture)
        require(
            run["artifacts"][capture.name] == run["frozen_reference"]["capture_sha256"],
            "frozen_capture_changed",
        )

    reads = a.output / "reads.jsonl"
    if a.engine == "parakeet":
        if capture:
            inputs["CAPTURE"] = capture
        rust(run, "synthetic_parakeet", reads, dict(inputs, ASR=reads), a.ort)
    else:
        command = [sys.executable, LAB / "recognize.py", a.bank, a.assets, reads]
        for k, v in opts.items():
            if v is False:
                continue
            command.append("--" + k.replace("_", "-"))
            if v is not True:
                command.append(v)
        if capture:
            command.extend(["--capture", capture])
        if a.bridge:
            command.extend(["--bridge", a.bridge.absolute()])
        device = "0" if opts.get("device") == "cuda" else ""
        stage(run, "recognize", command, reads, {"CUDA_VISIBLE_DEVICES": device})
        meta = reads.with_suffix(".meta.json")
        run["artifacts"][meta.name] = digest(meta)
    run["stage"] = "validate_asr"
    validate_reads(a, cases, capture, reads, opts, run)
    return capture, reads


def simulate(a, run, reads):
    """Only the two scored Whisper decoders can reach the mock action boundary."""
    if a.engine not in WHISPER or a.mode not in ("native", "challenge"):
        return reads, None
    decisions = reads
    if a.mode == "challenge":
        decisions = a.output / "forced.jsonl"
        stage(
            run,
            "force",
            [
                sys.executable,
                LAB / "challenge.py",
                a.bank,
                reads,
                decisions,
                "--force",
                a.force,
            ],
            decisions,
        )

    receipts = a.output / "receipts.jsonl"
    variables = {
        "DECISIONS": decisions,
        "RECEIPTS": receipts,
        "CONCURRENCY": run["concurrency"],
    }
    if a.suggestion:
        variables["SUGGESTION"] = a.suggestion
    rust(run, "synthetic_voice_decisions", receipts, variables)
    outcomes = measure.rows_by_clip(receipts)
    require(
        all(row.get("concurrency") == run["concurrency"] for row in outcomes.values()),
        "concurrency_mismatch",
    )
    require(
        all(
            "suggestion" in row and row["suggestion"] == a.suggestion
            for row in outcomes.values()
        ),
        "suggestion_mismatch",
    )
    try:
        run["mock"] = measure.mock_load(
            outcomes, (run["concurrency"], a.suggestion), require_peak=True
        )
    except ValueError:
        raise Invalid("invalid_mock_overlap") from None
    run["mock_llm_calls"] = sum(row["llm_calls"] for row in outcomes.values())
    return decisions, receipts


def score_frozen(a, run, cases, reads):
    run["stage"] = "measure_frozen_asr"
    started = time.monotonic()
    prior = run["frozen_reference"]
    baseline_reads = a.compare.with_name("reads.jsonl")
    capture = a.output / "capture.jsonl"
    capture_hash = digest(capture)
    input_hash = measure.capture_keys(recognize.indexed(capture))["asr_input_sha256"]
    require(
        digest(baseline_reads) == prior["reads_sha256"]
        and capture_hash == prior["capture_sha256"]
        and input_hash == prior["asr_input_sha256"]
        and digest(reads) == run["artifacts"][reads.name],
        "frozen_evidence_changed",
    )
    report = measure.frozen_asr(
        cases, measure.rows_by_clip(baseline_reads), measure.rows_by_clip(reads)
    )
    report.update(
        manifest=run["bank"]["manifest_sha256"],
        capture_sha256=capture_hash,
        asr_input_sha256=input_hash,
        reads_sha256=run["artifacts"][reads.name],
        receipts_sha256=None,
        frozen_reference=prior,
        scope="synthetic_frozen_asr",
        production_authorized_by_report=False,
    )
    output = a.output / "report.json"
    with output.open("x", encoding="utf8") as f:
        json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
    run["artifacts"][output.name] = digest(output)
    run["steps"].append(
        {
            "name": run["stage"],
            "exit": 0,
            "wall_ms": round(1000 * (time.monotonic() - started)),
        }
    )
    return report


def score_trial(a, run, capture, reads, decisions, receipts):
    challenge = a.mode == "challenge"
    manifest = run["bank"]["manifest_sha256"]
    report_path = a.output / "report.json"
    measurement = a.output / "oracle.json" if challenge else report_path
    cmd = [sys.executable, LAB / "measure.py", a.bank, reads, "--output", measurement]
    if capture:
        cmd.extend(["--capture", capture])
        if receipts:
            cmd.extend(["--receipts", receipts, "--concurrency", run["concurrency"]])
            if a.suggestion:
                cmd.extend(["--suggestion", a.suggestion])
    if a.compare:
        cmd.extend(["--compare", a.compare])
        for change in run["capture_changes"]:
            cmd.extend(["--capture-change", change])
    stage(run, "measure", cmd, measurement)
    report = read_json(measurement)
    require(
        report["manifest"] == manifest
        and report["reads_sha256"] == digest(reads)
        and report["capture_sha256"] == (digest(capture) if capture else None)
        and report["receipts_sha256"]
        == (digest(receipts) if capture and receipts else None),
        "unpaired_measurement",
    )
    if challenge:
        stage(
            run,
            "challenge",
            [
                sys.executable,
                LAB / "challenge.py",
                a.bank,
                decisions,
                report_path,
                "--receipts",
                receipts,
            ],
            report_path,
        )
        report = read_json(report_path)
        require(
            report["mode"] == "forced_acoustic_hit"
            and report["manifest_sha256"] == manifest
            and report["synthetic_wake_scores"] == [a.force]
            and report["reads_sha256"] == digest(decisions)
            and report["receipts_sha256"] == digest(receipts),
            "unpaired_challenge",
        )
    require(
        ("cases" in report) == bool(receipts)
        and report.get("production_authorized_by_report", False) is False,
        "unexpected_scope",
    )
    return report


def conclude(run, report):
    blocks = list(report.get("paired", {}).get("review_blockers", []))
    for key in ("unsafe", "duplicates", "double_publications", "missing_read"):
        if report.get(key) and key not in blocks:
            blocks.append(key)
    reason = measure.tail_review_blocker(report)
    if reason and reason not in blocks:
        blocks.append(reason)
    run["review_blockers"] = blocks
    run["result"] = {
        k: report[k]
        for k in (
            "asr",
            "requests_detected",
            "requests_delivered",
            "confirmed_first_attempt",
            "complete_first_attempt",
            "nonaddressed_wakes",
            "admitted",
            "posts",
            "diagnostics",
            "asr_comparison",
            "paired",
        )
        if k in report
    }
    if "endpoint" in report:
        run["result"]["endpoint"] = {
            k: v for k, v in report["endpoint"].items() if k != "first_end_offset_ms"
        }
    run["state"] = "blocked" if blocks else "complete"
    if run["mode"] == "challenge":
        run["scope"] = "forced_acoustic_hit"
        conclusion = "Estrés de admisión sobre negativos con activación forzada."
    elif run["mode"] == "frozen":
        run["scope"] = "recognition_only"
        conclusion = (
            "Comparación de una lectura por recorte congelado. Solo reconocimiento."
        )
    elif "cases" not in report:
        run["scope"] = "recognition_only"
        conclusion = "Solo reconocimiento. No se simularon decisiones."
    else:
        run["scope"] = "synthetic_pipeline"
        conclusion = (
            "Sin bloqueos en la comparación congelada. Requiere revisión."
            if "paired" in report
            else "Medición sintética sin comparación pareada."
        )
    if blocks:
        conclusion = "Revisar los bloqueos antes de considerar el cambio."
    if "paired" in report:
        for key in ("same_capture", "same_capture_content", "same_asr_input"):
            run[key] = report["paired"][key]
        if not run["same_asr_input"]:
            conclusion += " Las entradas al ASR fueron distintas. Comparación de la cadena completa."
        elif not run["same_capture_content"]:
            conclusion += " Los recortes coinciden, pero cambiaron datos del detector."
    run["conclusion"] = conclusion
    run["stage"] = "finished"


def execute(a, run):
    cases, previous, initial = preflight(a, run)
    capture, reads = recognize_bank(a, run, cases)
    if a.mode == "frozen":
        report = score_frozen(a, run, cases, reads)
    else:
        decisions, receipts = simulate(a, run, reads)
        report = score_trial(a, run, capture, reads, decisions, receipts)
    run["stage"] = "verify"
    require(
        source() == run["source"]
        and validate_bank(a.bank, a.consensus_sha256)[1] == run["bank"],
        "inputs_changed",
    )
    require(stamps(artifact_files(a, run["decoder"])) == initial, "models_changed")
    require(
        all(digest(a.output / k) == v for k, v in run["artifacts"].items()),
        "outputs_changed",
    )
    if a.mode == "frozen":
        require(
            frozen_reference(a.compare, cases, run["bank"]) == run["frozen_reference"],
            "frozen_reference_changed",
        )
    elif previous:
        prior = dict(run)
        require(
            digest(a.compare) == run["baseline_sha256"]
            and baseline(a.compare, cases, run["bank"]["manifest_sha256"], prior)
            == previous
            and prior["baseline_run_sha256"] == run["baseline_run_sha256"]
            and report["paired"]
            == measure.paired(
                previous, report, capture_changes=prior["capture_changes"]
            ),
            "baseline_changed",
        )
        run["changed_factors"] = prior["changed_factors"]
    conclude(run, report)


def main(argv=None):
    a = args_for(argv)
    old = os.umask(0o077)
    try:
        try:
            require(not a.output.is_symlink(), "existing_output")
            a.output = outside(a.output)
            a.output.mkdir(mode=0o700)
        except (Invalid, OSError):
            print("Se requiere una carpeta nueva fuera de Git.", file=sys.stderr)
            return 2
        run = {
            "schema": "nexa-experiment-v2",
            "mode": a.mode,
            "engine": a.engine,
            "suggestion": a.suggestion,
            "started_utc": datetime.now(UTC).isoformat(),
            "state": "error",
            "production_authorized_by_report": False,
            "steps": [],
            "artifacts": {},
        }
        try:
            execute(a, run)
        except (Exception, KeyboardInterrupt) as error:
            # Neither stderr nor arbitrary exception messages belong in an experiment.
            run["error"] = (
                error.args[0]
                if isinstance(error, Invalid)
                else "invalid_or_missing_evidence"
            )
            run["conclusion"] = "Ensayo incompleto. No usar para comparación."
        run["finished_utc"] = datetime.now(UTC).isoformat()
        with (a.output / "run.json").open("x", encoding="utf8") as handle:
            json.dump(
                run,
                handle,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
        print(
            json.dumps(
                {
                    k: run[k]
                    for k in (
                        "state",
                        "stage",
                        "error",
                        "review_blockers",
                        "conclusion",
                    )
                    if k in run
                },
                ensure_ascii=False,
            )
        )
        return {"complete": 0, "blocked": 3, "error": 2}[run["state"]]
    finally:
        os.umask(old)


def terminate(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    # The lazily loaded consensus validator imports Invalid from experiment.
    # Share this script's class so its fixed error codes survive redaction.
    sys.modules.setdefault("experiment", sys.modules[__name__])
    signal.signal(signal.SIGTERM, terminate)
    sys.exit(main())

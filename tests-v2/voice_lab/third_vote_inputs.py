"""Check paired H90, Qwen and optional post-clip evidence. No decoder is loaded."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import ctc_crops
import experiment as exp
import measure
import nbest
import rate_views as rate
import rebind_reads as binder
import recognize
from experiment import require

MODEL = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
MODEL_SHA = "d09690ea73f57ad10a67a6f6c3c168a0006223e1a64398a1d68fc1c6cb16ebf9"
THIRD_GIT = "f94715d457ceda82611567fec80089810b77b026"
REBIND_GIT = "a1c68d389b4ca88cd550414863d20b4e7083493b"
# Canonical hash of binder.source()["runners"] at REBIND_GIT. Three Rust
# fixtures changed since then. Recompute the binding with today's code too.
REBIND_RUNNERS = "1ca2fc26ce596b28bfb879e57a2de5a67af2ba0cd42631300b8c99dce4d58630"
COUNTS = {"tune": 112, "guard": 185, "holdout": 152}
OPTIONS = dict(engine="qwen3", frozen=True, cpu_threads=2, pad=0)
ARMS = ("control", "optimistic", "strict")


def source():
    src = binder.source()
    for file in (
        "third_vote.py",
        "third_vote_inputs.py",
        "third_vote_report.py",
        "THIRD_VOTE.md",
    ):
        src["runners"]["tests-v2/voice_lab/" + file] = exp.digest(exp.LAB / file)
    return src


def external(path):
    p = Path(path)
    require(not p.is_symlink(), "symlink_input")
    return exp.outside(p)


def checked(pins):
    require(
        all(
            p.is_file() and not p.is_symlink() and exp.digest(p) == h
            for p, h in pins.items()
        ),
        "invalid_pin",
    )


def locate(args):
    require(args.bank.name in COUNTS, "unsupported_bank")
    a = SimpleNamespace(
        bank=external(args.bank),
        assets=external(args.assets),
        native=external(args.native[0]),
        third=external(args.third[0]),
        meta=external(args.third[2]),
        model=external(args.model[0]),
        rebind=None,
        receipts={},
    )
    files = [
        (a.bank / "manifest.jsonl", ctc_crops.BANKS[a.bank.name]),
        (a.native, args.native[1]),
        (a.third, args.third[1]),
        (a.meta, args.third[3]),
        (a.model, args.model[1]),
    ]
    require(
        a.native.name == "run.json"
        and a.third.suffix == ".jsonl"
        and a.meta == a.third.with_suffix(".meta.json"),
        "input_names",
    )
    require(args.model[1] == MODEL_SHA, "unregistered_model")
    if args.rebind:
        a.rebind = external(args.rebind[0])
        a.capture = external(args.rebind[2])
        files.append((a.rebind, args.rebind[1]))
    if args.receipts:
        require(a.rebind is not None, "receipts_require_rebind")
        for arm, p, h in zip(
            ARMS, args.receipts[::2], args.receipts[1::2], strict=True
        ):
            a.receipts[arm] = external(p)
            files.append((a.receipts[arm], h))
    pins = dict(files)
    require(len(pins) == len(files), "overlapping_files")
    checked(pins)
    return a, pins


def weights(a):
    # This inventory is produced next to the offline experiment. recognize.py
    # itself doesn't sign weights, so it is deliberately not a model attestation.
    opts = SimpleNamespace(mode="frozen", engine="qwen3", assets=a.assets)
    files = exp.artifact_files(opts, {})
    stamps = exp.stamps(files)
    root = a.assets / "candidates" / MODEL
    actual = {}
    for path in files.values():
        require(path.resolve() == path, "invalid_model_file")
        actual[path.relative_to(root).as_posix()] = exp.digest(path)
    inventory = "".join(f"{actual[k]}  {k}\n" for k in sorted(actual))
    require(inventory.encode() == a.model.read_bytes(), "model_mismatch")
    return lambda: stamps == exp.stamps(exp.artifact_files(opts, {}))


def frozen(a, pins, run):
    before = exp.read_json(a.native)
    require(
        before["source"]["git"] == rate.H90_GIT
        and binder.same(before["capture"], rate.H90)
        and before["read_clips"] == COUNTS[a.bank.name],
        "not_h90",
    )
    ctc_crops.runner_pin(before)
    binder.check_recipe(
        before, exp.read_json(a.native.with_name("reads.meta.json")), run["source"]
    )
    cases, events, reads, info = nbest.reference(
        a.bank, a.native, pins[a.native], run["source"]
    )
    capture = a.native.with_name("capture.jsonl")
    crops = nbest.checked_crops(a.bank, capture, cases, events, reads)
    require(len(reads) == COUNTS[a.bank.name], "unexpected_clip_count")
    for k, r in reads.items():
        require(
            type(r["kind"]) is int
            and r["kind"] in (1, 5)
            and isinstance(r["shadow"], str)
            and type(r["solo"]) is type(r["leading_speech_cut"]) is bool
            and all(
                type(r[f]) in (float, int) and 0 <= r[f] <= 1 for f in ("score", "rms")
            )
            and binder.timing(r["shadow_ms"])
            and binder.timing(r["latency_ms"])
            and "command_tail" not in r,
            "invalid_native_clip",
        )
    run.update(
        native=info["native"],
        bank=info["bank"],
        capture=info["capture"],
        native_models=before["models"],
        native_decoder=info["native_decoder"],
        native_runtime=info["runtime"],
        clips=len(reads),
    )
    meta = exp.read_json(a.meta)
    require(
        binder.same(meta["options"], OPTIONS)
        and meta["git"] == THIRD_GIT
        and meta["packages"]
        == {
            p: nbest.version(p) for p in ("numpy", "soundfile", "psutil", "sherpa-onnx")
        }
        and type(meta["rows"]) is int
        and meta["rows"] == len(reads)
        and meta["gpu_sample_max_mib"] is None
        and binder.timing(meta["load_ms"])
        and binder.timing(meta["rss_sample_max_mib"]),
        "qwen_provenance",
    )
    audit = {"bank": info["bank"], "source": {"git": THIRD_GIT}, "dependencies": {}}
    exp.validate_reads(
        SimpleNamespace(mode="frozen", engine="qwen3", bank=a.bank),
        cases,
        capture,
        a.third,
        OPTIONS,
        audit,
    )
    third = measure.rows_by_clip(a.third)
    require(list(third) == list(reads), "unexpected_order")
    for k, r in third.items():
        read = r["reads"][0]
        require(
            r.keys() == crops[k].keys() | {"schema", "reads", "latency_ms", "cpu_ms"}
            and binder.same({f: r[f] for f in crops[k]}, crops[k])
            and read.keys() == {"model_id", "text"}
            and read["model_id"] == MODEL
            and read["text"] == read["text"].strip()
            and binder.timing(r["latency_ms"])
            and binder.timing(r["cpu_ms"]),
            "qwen_clip",
        )
    run["qwen"] = dict(
        git=THIRD_GIT,
        model=MODEL,
        model_inventory_sha256=MODEL_SHA,
        third_sha256=pins[a.third],
        meta_sha256=pins[a.meta],
        options=OPTIONS,
        **{k: meta[k] for k in ("runner", "packages", "load_ms", "rss_sample_max_mib")},
    )
    return cases, reads, third


def rebound(a, pins, work, run):
    path = a.rebind
    link = exp.read_json(path)
    require(
        path.name == "rebind.json"
        and link["schema"] == "nexa-synthetic-rebind-v1"
        and link["state"] == "complete"
        and link["scope"] == "synthetic_mock_inputs_only"
        and link["asr_measured"]
        is link["timings_measured"]
        is link["production_authorized_by_report"]
        is False
        and link["shadow_ms"] == "new_capture"
        and link["asr_timing"] == "historical"
        and link["source"]["git"] == REBIND_GIT
        and link["source"]["dirty"] is False
        and nbest.fingerprint(link["source"]["runners"]) == REBIND_RUNNERS
        and link["reference"]["native"]["run_sha256"] == pins[a.native],
        "wrong_rebind",
    )
    reads = path.with_name("reads.jsonl")
    extra = {
        reads: link["reads_sha256"],
        a.capture: link["capture_sha256"],
        Path(str(a.capture) + ".cache.json"): link["cache_report_sha256"],
    }
    require(len(extra) == 3 and pins.keys().isdisjoint(extra), "overlapping_files")
    pins.update(extra)
    checked(extra)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        regenerated = binder.execute(
            SimpleNamespace(
                bank=a.bank,
                native=(a.native, pins[a.native]),
                capture=(a.capture, pins[a.capture]),
                report_sha256=link["cache_report_sha256"],
            ),
            Path(tmp),
        )
        regenerated.pop("source")
        require(
            binder.same(regenerated, {k: link[k] for k in regenerated}),
            "changed_binding",
        )
    run["rebind"] = dict(
        git=REBIND_GIT,
        sha256=pins[path],
        **{
            k: link[k]
            for k in (
                "reads_sha256",
                "capture_sha256",
                "cache_sha256",
                "cache_report_sha256",
                "changed_onset_flags",
                "command_tail",
            )
        },
    )
    return recognize.indexed(a.capture), measure.rows_by_clip(reads)

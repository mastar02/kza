"""Authenticate the independent native and ASR auxiliaries and ordered Brain receipts."""

import math
import re
from collections import Counter

import bridge_proof_inputs as native
import direct_wishes as bank
import experiment as exp
import island_reads_inputs as files
import measure
import paired_brain_io as proof
import rebind_reads as binder
from ablate_transcript import fingerprint
from experiment import require
from paired_brain import PROFILES
from rebind_reads import same, timing

ARMS = ("base", "variant")
RECEIPTS = ("silent", "turn_on", "turn_off")
ARTIFACTS = ("capture.jsonl", "reads.jsonl", *(f"{p}.receipts.jsonl" for p in RECEIPTS))
AUX = ("capture.jsonl.cache.json", "reads.meta.json")
GIT = re.compile("[0-9a-f]{40}")
VAD = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
ORT = "12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b"
ASR = dict(
    engine="turbo",
    device="cuda",
    precision="float16",
    beam=5,
    cpu_threads=2,
    hints=False,
    reread=320,
    pad=0,
    vad=False,
)
READ_FIELDS = binder.ROW_KEYS | (native.CLIP - {"start", "end"})


def source():
    state = bank.source()
    for name in (
        "direct_wishes_evidence.py",
        "direct_wishes_eval.py",
        "direct_wishes_score.py",
        "paired_brain_score.py",
    ):
        state["runners"][name] = exp.digest(exp.LAB / name)
    for path in binder.ADAPTERS:
        state["runners"][path] = exp.digest(exp.ROOT / path)
    return state


def bind(args, pins):
    require(
        args.base_git != args.variant_git
        and args.base_pins[:2] == args.variant_pins[:2],
        "unpaired_sources",
    )
    sources = {}
    for arm in ARMS:
        directory = getattr(args, arm)
        git = getattr(args, arm + "_git")
        require(GIT.fullmatch(git), "invalid_revision")
        hashes = dict(zip(ARTIFACTS, getattr(args, arm + "_pins"), strict=True))
        if arm == "base" or any(
            (directory / k).exists() or (directory / k).is_symlink() for k in AUX
        ):
            hashes.update(zip(AUX, args.aux_pins, strict=True))
        require(all(bank.SHA.fullmatch(v) for v in hashes.values()), "invalid_pin")
        files.merge_pins(pins, [(directory / k, v) for k, v in hashes.items()])
        sources[arm] = dict(declared_git=git, files=hashes)
    native.check_pins(pins)
    return sources


def _capture(meta, mode, manifest, src, events, pin):
    probe = mode == "h90"
    key = dict(
        format=binder.CACHE,
        manifest=manifest,
        adapter=[src["runners"][p] for p in binder.ADAPTERS],
        arch="x86_64",
        ort=ORT,
        rate=16000,
        frame=1280,
        vad=VAD,
        primary=binder.PRIMARY,
        bank=True,
        probe=binder.PROBE,
    )
    policy = dict(
        threshold=binder.THRESHOLD,
        settle_ms=0,
        probe_min=binder.PROBE_MIN if probe else None,
        probe_delay_ms=0,
    )
    observed = math.fsum(t[2] for e in events.values() for t in e["trace"])
    lookup = meta["replay_lookup_sum_ms"]
    require(
        set(meta)
        == set(
            "schema mode cases frames capture_sha256 cache_sha256 requested stored policy trace_wake_timing recorded_wake_sum_ms replay_lookup_sum_ms pipeline_wall_sum_ms parakeet".split()
        )
        and meta["schema"] == binder.CACHE
        and meta["mode"] == ("write" if probe else "read")
        and meta["parakeet"] == "live"
        and same(meta["policy"], policy)
        and same(meta["stored"], key)
        and same(meta["requested"], key if probe else key | dict(probe=None))
        and meta["capture_sha256"] == pin
        and bank.SHA.fullmatch(meta["cache_sha256"])
        and same(meta["cases"], len(events))
        and same(meta["frames"], sum(r["frames"] for r in events.values()))
        and meta["trace_wake_timing"]
        == ("native_ms" if probe else "recorded_native_ms")
        and (lookup is None if probe else timing(lookup))
        and timing(meta["pipeline_wall_sum_ms"])
        and timing(meta["recorded_wake_sum_ms"])
        and math.isclose(meta["recorded_wake_sum_ms"], observed, rel_tol=1e-9),
        "wrong_capture_recipe",
    )
    return dict(
        cache_sha256=meta["cache_sha256"],
        stored_sha256=fingerprint(key),
        policy=policy,
        mode=meta["mode"],
    )


def _asr(meta, manifest, count, pin):
    require(
        set(meta) == files.META
        and GIT.fullmatch(meta["git"])
        and meta["runner"] == exp.digest(exp.LAB / "recognize.py")
        and meta["manifest"] == manifest
        and meta["capture"] == pin
        and meta["mode"] == "native"
        and meta["device"] == "cuda"
        and same(meta["options"], ASR)
        and same(meta["rows"], count)
        and timing(meta["load_ms"])
        and timing(meta["rss_sample_max_mib"])
        and (meta["gpu_sample_max_mib"] is None or timing(meta["gpu_sample_max_mib"]))
        and set(meta["packages"]) == files.PACKAGES
        and all(
            re.fullmatch(r"[0-9][0-9A-Za-z.!_+-]{0,63}", v)
            for v in meta["packages"].values()
        ),
        "wrong_asr_recipe",
    )
    return dict(git=meta["git"], options=ASR, packages=meta["packages"])


def _read(row, key, i, case, clip):
    require(
        set(row) == READ_FIELDS
        and row["schema"] == case["schema"]
        and row["id"] == key
        and same(row["clip"], i)
        and row["sha256"] == case["sha256"]
        and same(row["samples"], clip["end"] - clip["start"])
        and all(same(row[k], clip[k]) for k in native.CLIP - {"start", "end"})
        and all(timing(row[k]) for k in ("reread_ms", "cpu_ms", "latency_ms"))
        and same(row["reread_padding_ms"], 320)
        and type(row["reads"]) is list
        and len(row["reads"]) == 2,
        "wrong_script",
    )
    for text in row["reads"]:
        require(
            set(text) == binder.READ_KEYS
            and isinstance(text["text"], str)
            and text["model_id"] == exp.WHISPER["turbo"]
            and timing(text["latency_ms"])
            and timing(text["compression_ratio"])
            and type(text["avg_logprob"]) in (float, int)
            and math.isfinite(text["avg_logprob"])
            and timing(text["no_speech_prob"])
            and text["no_speech_prob"] <= 1,
            "wrong_hypothesis",
        )


def scripts(args, pins, src, manifest):
    root = args.base
    data = root / ARTIFACTS[0]
    events = dict(zip(manifest, proof.lines(data), strict=True))
    require(all(k == e["id"] for k, e in events.items()), "capture_order")
    native.validate_events(events, manifest)
    manifest_pin = pins[args.bank / args.split / "manifest.jsonl"]
    protocol = dict(
        capture=_capture(
            files.read_object(root / AUX[0]),
            args.mode,
            manifest_pin,
            src,
            events,
            pins[data],
        ),
    )
    slots = ((k, i, c) for k, e in events.items() for i, c in enumerate(e["clips"]))
    reads = {}
    for (k, i, c), row in zip(slots, proof.lines(root / ARTIFACTS[1]), strict=True):
        _read(row, k, i, manifest[k], c)
        reads[k, i] = row
    protocol["asr"] = _asr(
        files.read_object(root / AUX[1]), manifest_pin, len(reads), pins[data]
    )
    return events, reads, protocol


def _receipt(row, script, expected):
    # The paired_brain validator fixes one read. This harness explicitly allows
    # a padded second read and reports the number actually requested by Brain.
    require(
        set(row) == proof.RECEIPT
        and same(row["input_sha256"], expected)
        and row["id"] == script["id"]
        and same(row["clip"], script["clip"])
        and row["command_tail"] == script["command_tail"]
        and all(
            type(row[k]) is bool
            for k in ("admitted", "confirmed", "missing_read", "tail_checked")
        )
        and all(
            type(row[k]) is int and row[k] >= 0
            for k in (
                "decision_ms",
                "observation_ms",
                "reads_requested",
                "reads_used",
                "llm_calls",
            )
        )
        and row["decision_ms"] <= row["observation_ms"]
        and row["reads_used"] == min(len(script["reads"]), row["reads_requested"])
        and row["missing_read"] is (row["reads_requested"] > len(script["reads"]))
        and all(
            row[k] is None or isinstance(row[k], str)
            for k in ("path", "reason", "failure", "multi_rate_gate")
        )
        and all(type(row[k]) is str for k in ("playback", "reply"))
        and all(type(row[k]) is list for k in ("posts", "receipts")),
        "wrong_receipt",
    )
    for post in row["posts"]:
        require(
            set(post) == {"path", "body"}
            and type(post["path"]) is str
            and type(post["body"]) is dict
            and isinstance(post["body"].get("entity_id"), str),
            "wrong_post",
        )
    for receipt in row["receipts"]:
        proof.effect_fields(receipt, history=True)
        require(type(receipt["effects"]) is list, "wrong_effects")
        for leaf in receipt["effects"]:
            proof.effect_fields(leaf)
    effects = [leaf for r in row["receipts"] for leaf in r["effects"]]
    check = (
        row["admitted"]
        and bool(row["posts"])
        and bool(row["receipts"])
        and all(r["status"] == "confirmed" and r["effects"] for r in row["receipts"])
        and all(e["status"] == "confirmed" for e in effects)
        and Counter(p["body"]["entity_id"] for p in row["posts"])
        == Counter(e["entity_id"] for e in effects)
    )
    require(row["confirmed"] is check, "inconsistent_confirmation")


def receipts(root, profile, reads, pin):
    result = {}
    expected = list(bytes.fromhex(pin))
    for (slot, script), r in zip(
        reads.items(), proof.lines(root / (profile + ".receipts.jsonl")), strict=True
    ):
        _receipt(r, script, expected)
        require(r["suggestion"] == PROFILES[profile], "different_mock")
        result[slot] = r
    return result, measure.mock_load(result, require_peak=True)

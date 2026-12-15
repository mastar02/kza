"""Verify one pinned pair replay, its observed follow-ups and the exact WAVs."""

import json
import re
import wave
from pathlib import Path

import bridge_proof_inputs as proof
import causal_cover_cache as cache
import experiment as exp
import flow_pairs_bank as bank
import flow_pairs_inputs as pairs
import rebind_reads as binder
import recognize
from experiment import require
from name_cover import F32, native_score

SCHEMA = "nexa-synthetic-flow-follows-v1"
FRAME = bank.FRAME
SIDE = set(
    "schema mode cases frames capture_sha256 cache_sha256 requested stored policy "
    "trace_wake_timing recorded_wake_sum_ms replay_lookup_sum_ms pipeline_wall_sum_ms "
    "parakeet follow_report".split()
)
CASE = set(
    "id sha256 normal late_normal missing_parent ambiguous unmatched followups".split()
)
FIELDS = set(
    "ordinal normal_before parent after_snapshot leading_speech_cut samples duration_ms "
    "pcm_sha256 matches start end".split()
)


def source():
    src = pairs.source()
    for path in (
        "tests-v2/voice_lab/flow_follows_inputs.py",
        "tests-v2/voice_lab/flow_follows.py",
        "crates/nexa-audiod/tests/voice_lab/cadence.rs",
    ):
        src["runners"][path] = exp.digest(exp.ROOT / path)
    return src


def unique_fields(items):
    data = dict(items)
    require(len(items) == len(data), "duplicate_field")
    return data


def uint(n):
    return type(n) is int and 0 <= n < 2**64


def validate_side(side, events, method, recipe, src, pin):
    require(side.keys() in (SIDE, SIDE | {"source_clock"}), "unexpected_report")
    if "source_clock" in side:
        clock = side["source_clock"]
        require(
            clock.keys() == {"period_us", "cases"}
            and binder.same(clock["period_us"], 80_000)
            and type(clock["cases"]) is list
            and len(clock["cases"]) == len(events),
            "bad_clock",
        )
        for row, event in zip(clock["cases"], events.values(), strict=True):
            require(
                row.keys() == {"id", "late_us"}
                and row["id"] == event["id"]
                and type(row["late_us"]) is list
                and len(row["late_us"]) == event["frames"]
                and all(map(uint, row["late_us"])),
                "bad_clock_wave",
            )
    report = side["follow_report"]
    require(
        report.keys() == {"schema", "cases"}
        and report["schema"] == SCHEMA
        and type(report["cases"]) is list
        and len(report["cases"]) == len(events),
        "missing_follow_report",
    )
    key = side["requested"]
    require(
        all(re.fullmatch("[0-9a-f]{64}", key[f]) for f in ("ort", "vad"))
        and isinstance(key["arch"], str)
        and key["arch"]
        and binder.same(side["stored"], key | {"probe": binder.PROBE}),
        "wrong_recording",
    )
    prior = {
        "bank": recipe,
        "dependencies": {"arch": key["arch"]},
        "models": {
            "onnxruntime": {"sha256": key["ort"]},
            "vad": {"sha256": key["vad"]},
        },
        "capture": dict(
            threshold=0.4,
            primary_only=False,
            custom_wake=False,
            probe_min=None if method == "current" else 0.90,
        ),
    }
    policy = side["policy"].copy()
    if method == "subordinate":
        require(policy.pop("probe_subordinate", None) is True, "not_subordinate")
    binder.check_cache(side | {"policy": policy}, prior, src, events, pin)
    return report["cases"]


def verify_wave(path, event, record, method):
    """Authenticate all trace inputs without fabricating a second policy stream."""
    signal = record["signal"]
    require(
        record.keys() == {"signal", "scores"}
        and signal.keys() == {"id", "wav", "pcm", "frames"}
        and signal["wav"] == event["sha256"] == exp.digest(path)
        and signal["id"] == event["id"]
        and len(record["scores"]) == len(signal["frames"]) == event["frames"],
        "cache_wave",
    )
    with wave.open(str(path), "rb") as audio:
        raw = audio.readframes(audio.getnframes())
    for c in event["clips"]:
        pairs.unique(raw, c)
    result = bytearray()
    for samples, digest, scores, tick in zip(
        cache.S16.iter_unpack(raw),
        signal["frames"],
        record["scores"],
        event["trace"],
        strict=True,
    ):
        data = cache.PCM.pack(*(x / 32768 for x in samples))
        require(bank.digest(data) == digest, "cache_frame")
        result.extend(data)
        primary, secondary, probe, _ = (
            cache.probability(scores[k]) for k in ("primary", "bank", "probe", "vad")
        )
        if method == "h90" and probe >= binder.PROBE_MIN:
            secondary = max(secondary, probe)
        bits = scores["native_wake_ms"]
        require(
            scores.keys() == {"primary", "bank", "probe", "vad", "native_wake_ms"}
            and primary == native_score(tick[0])
            and secondary == native_score(tick[1])
            and type(bits) is int
            and bits == cache.U32.unpack(F32.pack(tick[2]))[0],
            "cache_trace",
        )
    require(bank.digest(result) == signal["pcm"], "cache_pcm")
    return memoryview(result)


def verify_log(row, event, pcm):
    clips = event["clips"]
    normal = len(clips)
    require(
        row.keys() == CASE
        and row["id"] == event["id"]
        and row["sha256"] == event["sha256"]
        and binder.same(row["normal"], normal)
        and uint(row["late_normal"])
        and type(row["followups"]) is list
        and len(row["followups"]) + normal + row["late_normal"] <= event["frames"],
        "follow_wave",
    )
    before, late = 0, False
    counts = dict(missing_parent=0, ambiguous=0, unmatched=0)
    for n, f in enumerate(row["followups"]):
        parent, size, prior = f["parent"], f["samples"], f["normal_before"]
        require(
            f.keys() == FIELDS
            and uint(prior)
            and before <= prior
            and binder.same(f["ordinal"], prior + n)
            and type(f["after_snapshot"]) is bool
            and type(f["leading_speech_cut"]) is bool
            and (not late or f["after_snapshot"])
            and (
                normal <= prior <= normal + row["late_normal"]
                if f["after_snapshot"]
                else prior <= normal
            )
            and (
                parent is None
                or (
                    uint(parent)
                    and parent < min(prior, normal)
                    and clips[parent]["kind"] == 1
                )
            )
            and uint(size)
            and 0 < size * 4 <= len(pcm)
            and size % FRAME == 0
            and binder.same(f["duration_ms"], size // 16)
            and re.fullmatch("[0-9a-f]{64}", f["pcm_sha256"]),
            "invalid_follow",
        )
        starts = [
            i
            for i in range(0, len(pcm) // 4 - size + 1, FRAME)
            if bank.digest(pcm[i * 4 : (i + size) * 4]) == f["pcm_sha256"]
        ]
        span = [starts[0], starts[0] + size] if len(starts) == 1 else [None, None]
        require(
            binder.same(f["matches"], len(starts))
            and binder.same([f["start"], f["end"]], span),
            "follow_coordinates",
        )
        counts["unmatched"] += not starts
        counts["ambiguous"] += len(starts) > 1
        counts["missing_parent"] += parent is None
        before, late = prior, f["after_snapshot"]
    require(all(binder.same(row[k], v) for k, v in counts.items()), "follow_counts")


def load(args, src):
    root, archive = Path(args.bank[0]), Path(args.cache[0])
    capture, capture_sha, side_sha = args.capture
    path, sidepath = Path(capture), Path(capture + ".cache.json")
    pins = {
        root / "run.json": args.bank[1],
        root / "manifest.jsonl": pairs.MANIFEST,
        root / "zones.jsonl": pairs.ZONES,
        archive: args.cache[1],
        path: capture_sha,
        sidepath: side_sha,
    }
    require(len({p.resolve() for p in pins}) == 6, "overlapping_proofs")
    proof.check_pins(pins)
    cases, labels, recipe = pairs.regenerate(root, args)
    events = recognize.indexed(path)
    proof.validate_events(events, cases)
    with sidepath.open(encoding="utf8") as handle:
        side = json.load(handle, object_pairs_hook=unique_fields)
    require(side["cache_sha256"] == pins[archive], "wrong_archive")
    logs = validate_side(side, events, args.method, recipe, src, capture_sha)
    records = cache.envelope(archive, side)
    for event, log, record in zip(events.values(), logs, records, strict=True):
        wav = root / (event["id"] + ".wav")
        verify_log(log, event, verify_wave(wav, event, record, args.method))
        pins[wav] = event["sha256"]
    protocol = dict(
        method=args.method,
        policy=side["policy"],
        source=src,
        bank=recipe,
        stored=side["stored"],
        capture_sha256=capture_sha,
        sidecar_sha256=side_sha,
        cache_sha256=pins[archive],
        bank_run_sha256=args.bank[1],
        clock="paced" if "source_clock" in side else "accelerated",
        counts_located_by_position=False,
        followups_are_commands=False,
        parent_reference="earlier_primary_index_zero_based",
    )
    return events, logs, labels, pins, protocol

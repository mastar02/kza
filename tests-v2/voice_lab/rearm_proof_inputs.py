"""Read no files. Bind the sealed RA1 objects before accepting any outcomes."""

import hashlib
import json
import math
import re
from dataclasses import dataclass

import bridge_proof_inputs as proof
import causal_cover_cache as cache
import flow_follows_inputs as follows
import flow_pairs_bank as pairs
import flow_pairs_inputs as grid
import guard_pressure
import name_cover
import rebind_reads as binder
from experiment import require

ARMS = ("current", "subordinate", "ra1")
PAIRS = "flow-pairs"
MANIFEST = {**binder.BANKS, PAIRS: grid.MANIFEST}
SIZE = {"tune": 348, "guard": 576, "holdout": 280, PAIRS: pairs.TOTAL}
CACHE = {
    **guard_pressure.CACHES,
    PAIRS: "5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c",
}
REPORT = "probe_rearm_report"
KEY_ORDER = "format manifest adapter ort arch rate frame vad primary bank probe".split()
SCORES = {"primary", "bank", "probe", "vad", "native_wake_ms"}
FRAME = proof.FRAME


@dataclass(frozen=True, slots=True)
class Tick:
    primary: float
    bank: float
    probe: float
    vad: float
    rms: float
    energy: int


def manifest(rows, compact):
    # flow_pairs_bank.encoded and corpus.py use different JSON separators.
    h = hashlib.sha256()
    for key, row in rows.items():
        require(key == row["id"], "manifest_id")
        if compact:
            h.update(pairs.encoded(row))
        else:
            h.update(
                (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
            )
    return h.hexdigest()


def archive_sha(key, records):
    """Mirror Archive::encode. The sidecar sorted Key, the archive did not."""
    require(key.keys() == set(KEY_ORDER), "archive_key")
    bank = dict(key={k: key[k] for k in KEY_ORDER}, waves=records)
    data = json.dumps(
        bank, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()
    h = hashlib.sha256(
        b'{"sha256":"' + hashlib.sha256(data).hexdigest().encode() + b'","bank":'
    )
    h.update(data)
    h.update(b"}")
    return h.hexdigest()


def sidecar(split, arm, side, events, key, paced):
    expected = guard_pressure.SIDECAR.copy()
    if arm == "ra1":
        expected.add(REPORT)
    if paced:
        expected.update(("source_clock", "follow_report"))
    require(
        side.keys() == expected
        and side["cache_sha256"] == CACHE[split]
        and binder.same(side["stored"], key)
        and re.fullmatch("[0-9a-f]{64}", side["capture_sha256"]),
        "sidecar_identity",
    )
    policy = side["policy"].copy()
    if arm == "ra1":
        require(policy.pop("probe_rearm", None) == "ra1", "rearm_policy")
    if arm != "current":
        require(policy.pop("probe_subordinate", None) is True, "subordinate_policy")
    # Use adapters from the pinned archive, not the evaluator's working tree.
    source = dict(runners=dict(zip(binder.ADAPTERS, key["adapter"], strict=True)))
    prior = dict(
        bank=dict(manifest_sha256=MANIFEST[split]),
        models=dict(onnxruntime=dict(sha256=key["ort"]), vad=dict(sha256=key["vad"])),
        dependencies=dict(arch=key["arch"]),
        capture=dict(
            threshold=0.4,
            primary_only=False,
            custom_wake=False,
            probe_min=None if arm == "current" else 0.9,
        ),
    )
    # The caller authenticates the original JSONL bytes against capture_sha256.
    binder.check_cache(
        side | {"policy": policy}, prior, source, events, side["capture_sha256"]
    )
    if paced:
        report_rows(side["follow_report"], follows.SCHEMA, events)
    return grid.source_clock(side, events)


def report_rows(report, schema, events):
    require(
        report.keys() == {"schema", "cases"}
        and report["schema"] == schema
        and type(report["cases"]) is list
        and [row["id"] for row in report["cases"]] == list(events),
        "wrong_report",
    )
    return report["cases"]


def validate(split, cases, streams, sides, records, labels, paced):
    paired = split == PAIRS
    require(
        split in SIZE
        and type(paced) is bool
        and (not paced or paired)
        and streams.keys() == sides.keys() == set(ARMS)
        and type(records) is list
        and len(records) == len(cases) == SIZE[split]
        and manifest(cases, paired) == MANIFEST[split],
        "wrong_bank",
    )
    if paired:
        require(
            list(labels) == list(cases) and manifest(labels, True) == grid.ZONES,
            "wrong_zones",
        )
    else:
        require(labels is None, "unexpected_labels")
    key = sides["current"]["stored"]
    require(
        archive_sha(key, records) == CACHE[split] and key["probe"] == binder.PROBE,
        "wrong_archive",
    )
    clocks = {}
    for arm in ARMS:
        events = streams[arm]
        proof.validate_events(events, cases)
        clocks[arm] = sidecar(split, arm, sides[arm], events, key, paced)
    marks = report_rows(sides["ra1"][REPORT], "nexa-synthetic-rearm-v1", cases)
    for row in marks:
        armed, sent = row["armed"], row["enqueued"]
        frames = streams["ra1"][row["id"]]["frames"]
        require(
            row.keys() == {"id", "armed", "enqueued"}
            and (armed is None or type(armed) is int and 27 <= armed <= frames)
            and (
                sent is None
                or type(sent) is int
                and armed is not None
                and armed + 24 < sent <= frames
            ),
            "invalid_rearm_marks",
        )
    return marks, clocks


def signal(record, event, raw):
    sig = record["signal"]
    require(
        record.keys() == {"signal", "scores"}
        and sig.keys() == {"id", "wav", "pcm", "frames"}
        and sig["wav"] == event["sha256"]
        and sig["id"] == event["id"]
        and type(raw) is bytes
        and len(raw) == 2 * FRAME * event["frames"]
        and len(sig["frames"]) == len(record["scores"]) == event["frames"],
        "cache_signal",
    )
    decoded = bytearray()
    ticks = []
    for samples, pin, score, observed in zip(
        cache.S16.iter_unpack(raw),
        sig["frames"],
        record["scores"],
        event["trace"],
        strict=True,
    ):
        values = cache.PCM.pack(*(x / 32768 for x in samples))
        require(pairs.digest(values) == pin, "frame_digest")
        decoded.extend(values)
        require(
            score.keys() == SCORES
            and all(
                type(score[k]) is int
                and score[k] == cache.U32.unpack(name_cover.F32.pack(actual))[0]
                for k, actual in zip(
                    ("primary", "bank", "native_wake_ms"), observed, strict=True
                )
            ),
            "cache_trace",
        )
        # For 1280 signed 16-bit samples the integer sum fits exactly in f64.
        energy = sum(x * x for x in samples)
        rms = name_cover.native_score(math.sqrt(energy / FRAME) / 32768)
        ticks.append(
            Tick(
                *(
                    cache.probability(score[k])
                    for k in ("primary", "bank", "probe", "vad")
                ),
                rms,
                energy,
            )
        )
    require(pairs.digest(decoded) == sig["pcm"], "pcm_digest")
    return ticks, memoryview(decoded)


def wave(key, events, record, raw, logs):
    origin = events["current"]
    ticks, samples = signal(record, origin, raw)
    for arm, event in events.items():
        require(
            event["id"] == key and binder.same(event["trace"], origin["trace"]),
            "changed_trace",
        )
        for clip in event["clips"]:
            grid.unique(raw, clip)
        if logs:
            follows.verify_log(logs[arm], event, samples)
    return ticks

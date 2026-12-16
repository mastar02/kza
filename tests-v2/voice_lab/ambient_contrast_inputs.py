"""PC4-C. Authenticate the pair bank, historical PC3 and complete PC4-A batches."""

import io
import json
import re
import wave
from dataclasses import dataclass

import numpy as np

import ambient_contrast_cache as renewal
import flow_pairs_bank as bank
import flow_pairs_inputs as grid
import probe_links as pc3
import rearm_proof_inputs as history
from experiment import require
from guard_pressure import unique
from hybrid_run import encode, sha
from rearm_proof_inputs import FRAME, PAIRS

BATCHES = 12
PERIOD = grid.PERIOD_US
MAX_CLIP = 150
OLD = {
    "current": (
        "cur",
        "dab99ea106468b7f8192b81315cd5b3f4142e09ba5dd5e7356aa885388529990",
        "8256923a65357858783b74ae512271445aa9a2fd4e20dcbefa78a653aec6e97a",
    ),
    "subordinate": (
        "sub",
        "4121a15f3c1a77f2546db184ab0f40e383d59e44c837b4a06a3c2526cf55a7c6",
        "c5c736623bbbdcec4ce5336efd667e3939091dd129938d44e8ec1997d927ba8c",
    ),
    "ra1": (
        "ra1",
        "e380493770469c6e836bf308f939a138b55f947aed8ac7bccc06a70f4abc8bbc",
        "6dad4826c87b3c0fe2e37169d40a8d9725feef24df6e650dff5073a41d399606",
    ),
}
ROW = set("schema id sha256 frames index batch batches observation".split())
COUNTS = ("detected", "selected", "dropped", "no_speech", "incomplete", "guard")
OBSERVED = set(COUNTS) | {"period_us", "late_us", "wall_us", "clips"}
FLAGS = {
    "has_parent",
    "after_snapshot",
    "continues_segment",
    "leading_speech_cut",
    "ambiguous_source",
    "uncontested_wake",
}
CLIP = FLAGS | set(
    "kind ordinal parent start end samples pcm_sha256 interrupted capped clipped_samples".split()
)


def read(path, digest):
    require(path.resolve() == path and path.is_file(), "irregular_path")
    raw = path.read_bytes()
    require(sha(raw) == digest, "digest")
    return raw


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique)


def rows(raw):
    entries = {}
    for line in raw.splitlines():
        row = parse(line)
        key = row["id"]
        require(type(key) is str and key not in entries, "duplicate_id")
        entries[key] = row
    return entries


def inventory(folder, digest):
    raw = read(folder / "output.pins", digest)
    expected = {
        f"{i:02}.jsonl{tail}" for i in range(BATCHES) for tail in ("", ".cache.json")
    }
    pins = {}
    for line in raw.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([a-z0-9.]+)", line)
        require(match and match[2] not in pins, "batch_pin")
        pin, name = match.groups()
        pins[name] = pin
    require(
        pins.keys() == expected | {"commit", "binary.sha256"}
        and {
            p.name
            for p in folder.iterdir()
            if p.name.endswith((".jsonl", ".jsonl.cache.json"))
        }
        == expected,
        "batch_files",
    )
    code = read(folder / "commit", pins["commit"])
    binary = read(folder / "binary.sha256", pins["binary.sha256"])
    require(
        re.fullmatch(rb"[0-9a-f]{40}\n", code)
        and re.fullmatch(rb"[0-9a-f]{64}\n", binary),
        "producer",
    )
    return dict(
        commit=code[:-1].decode(), binary=binary[:-1].decode(), pins=pins, seal=digest
    )


def _uint(n):
    return type(n) is int and 0 <= n < 2**64


def clock(observed, frames):
    order = 0
    delays = observed["late_us"]
    require(
        observed.keys() == OBSERVED
        and _uint(observed["period_us"])
        and observed["period_us"] == PERIOD
        and _uint(observed["wall_us"])
        and type(delays) is list
        and len(delays) == frames
        and all(_uint(observed[k]) and observed[k] <= frames for k in COUNTS)
        and observed["selected"] <= observed["detected"]
        and type(observed["clips"]) is list
        and len(observed["clips"]) <= frames,
        "acquisition",
    )
    for index, lag in enumerate(delays, 1):
        require(_uint(lag) and index * PERIOD + lag >= order, "late_us")
        order = index * PERIOD + lag
    require(observed["wall_us"] >= order, "wall_us")


def clips(raw, events):
    """Locate all kinds, even those later excluded from the acoustic analysis."""
    s16 = np.frombuffer(raw, dtype="<i2")
    require(s16.size > 0 and s16.size % FRAME == 0, "wave_frames")
    pcm = s16.astype("<f4") / np.float32(32768)
    drained = False
    for i, clip in enumerate(events):
        start, end = clip["start"], clip["end"]
        parent = clip["parent"]
        require(
            clip.keys() == CLIP
            and all(type(clip[k]) is bool for k in FLAGS)
            and (not drained or clip["after_snapshot"])
            and clip["interrupted"] is None
            and clip["capped"] is None
            and all(
                _uint(clip[k])
                for k in (
                    "ordinal",
                    "kind",
                    "start",
                    "end",
                    "samples",
                    "clipped_samples",
                )
            )
            and clip["ordinal"] == i
            and clip["kind"] in (1, 2, 3, 4, 5)
            and (
                parent is None
                or (
                    clip["has_parent"]
                    and _uint(parent)
                    and parent < i
                    and events[parent]["kind"] == 1
                )
            )
            and start < end <= s16.size
            and start % FRAME == end % FRAME == 0
            and end - start == clip["samples"]
            and (clip["kind"] != 2 or clip["samples"] <= MAX_CLIP * FRAME)
            and clip["pcm_sha256"]
            == sha(pcm[start:end].astype("<f4", copy=False).tobytes())
            and clip["clipped_samples"]
            == int(np.count_nonzero(np.abs(s16[start:end].astype(np.int32)) >= 32441)),
            "invalid_clip",
        )
        grid.unique(raw, clip)
        drained = clip["after_snapshot"]
    return pcm


def batch(events, batch_id, current, selected):
    require(list(events) == list(current) and len(events) == bank.TOTAL, "wave_order")
    for i, (key, row) in enumerate(events.items()):
        source = current[key]
        require(
            row.keys() == ROW
            and row["schema"] == "nexa-synthetic-ambient-v1"
            and row["id"] == key
            and row["sha256"] == source["sha256"]
            and all(_uint(row[k]) for k in ("frames", "index", "batch", "batches"))
            and row["frames"] == source["frames"]
            and row["index"] == i
            and row["batch"] == batch_id
            and row["batches"] == BATCHES,
            "ambient_manifest",
        )
        obs = row["observation"]
        if i * BATCHES // bank.TOTAL != batch_id:
            require(obs is None, "foreign_observation")
            continue
        require(type(obs) is dict and key not in selected, "unobserved_or_repeated")
        clock(obs, source["frames"])
        selected[key] = obs


def acquire(folder, producer, current, key):
    selected = {}
    for i in range(BATCHES):
        base = f"{i:02}.jsonl"
        aux = base + ".cache.json"
        pins = producer["pins"]
        side = parse(read(folder / aux, pins[aux]))
        require(side["capture_sha256"] == pins[base], "batch_sidecar")
        # The shared cache spans all 360 waves. Only the 30 active cases per batch
        # have their own enqueue clock, verified in batch() above.
        renewal.sidecar(side, current, key, pins[base])
        batch(rows(read(folder / base, pins[base])), i, current, selected)
    require(list(selected) == list(current), "incomplete_batches")
    return selected


def audio(folder, case):
    data = read(folder / (case["id"] + ".wav"), case["sha256"])
    with wave.open(io.BytesIO(data), "rb") as handle:
        require(
            (
                handle.getnchannels(),
                handle.getsampwidth(),
                handle.getframerate(),
                handle.getnframes(),
            )
            == (1, 2, 16000, case["samples"]),
            "wave_header",
        )
        raw = handle.readframes(case["samples"])
    require(
        len(raw) == 2 * case["samples"] and not len(raw) % (2 * FRAME), "truncated_wav"
    )
    return raw


@dataclass
class Inputs:
    cases: dict
    labels: dict
    streams: dict
    sides: dict
    records: list
    observations: dict
    pc3_summary: dict
    pc3_rows: list
    pins: dict


def load(root, folder, seal):
    producer = inventory(folder, seal)
    base = root / "rc27pairs1"
    cases = rows(read(base / "manifest.jsonl", grid.MANIFEST))
    labels = rows(read(base / "zones.jsonl", grid.ZONES))
    streams, sides = {}, {}
    for arm, (name, capture, auxiliary) in OLD.items():
        file = name + ".jsonl"
        streams[arm] = rows(read(root / "rc34rapace2" / file, capture))
        side = parse(read(root / "rc34rapace2" / (file + ".cache.json"), auxiliary))
        require(side["capture_sha256"] == capture, "historical_sidecar")
        sides[arm] = side
    key = sides["current"]["stored"]
    saved = parse(read(root / "rc27flow1/scores.json", history.CACHE[PAIRS]))
    old = renewal.authenticated(saved, history.CACHE[PAIRS])
    require(old["key"] == key, "cache_key")
    records = old["waves"]
    summary, links = pc3.evaluate(
        PAIRS,
        cases,
        streams,
        sides,
        records,
        lambda k: audio(base, cases[k]),
        labels=labels,
        paced=True,
    )
    fresh = renewal.authenticated(
        parse(read(root / renewal.ARCHIVE, renewal.FRESH)), renewal.FRESH
    )
    comparison, events = renewal.compare(old, fresh)
    observed = acquire(folder, producer, events, fresh["key"])
    pins = dict(
        producer=producer,
        manifest=grid.MANIFEST,
        zones=grid.ZONES,
        previous=OLD,
        archive=history.CACHE[PAIRS],
        cache_comparison=comparison,
        pc3_sha256=sha(encode(links)),
    )
    return Inputs(
        cases, labels, streams, sides, records, observed, summary, links, pins
    )


def recheck(root, folder, inputs):
    """Check every input, including WAVs without ambient delivery, again."""
    pins = inputs.pins["producer"]
    require(inventory(folder, pins["seal"]) == pins, "batch_change")
    for file, digest in pins["pins"].items():
        read(folder / file, digest)
    for name, capture, auxiliary in OLD.values():
        path = root / "rc34rapace2" / (name + ".jsonl")
        read(path, capture)
        read(path.with_name(path.name + ".cache.json"), auxiliary)
    read(root / "rc27flow1/scores.json", history.CACHE[PAIRS])
    read(root / renewal.ARCHIVE, renewal.FRESH)
    base = root / "rc27pairs1"
    read(base / "manifest.jsonl", grid.MANIFEST)
    read(base / "zones.jsonl", grid.ZONES)
    for case in inputs.cases.values():
        read(base / (case["id"] + ".wav"), case["sha256"])

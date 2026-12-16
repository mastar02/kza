"""SI1: bind single synthetic waves to historical captures and causal islands."""

from __future__ import annotations

import math
import re
import wave
from pathlib import Path
from types import SimpleNamespace

import bridge_proof_inputs as proof
import causal_cover_cache as cache
import experiment as exp
import flow_pairs_inputs as pairs
import guard_pressure as guard
import light_losses
import light_losses_inputs as ll
import name_cover
import phase_repeat_inputs as strict
import rebind_reads as binder
import recognize
import speech_islands
import speech_islands_stream as online
from experiment import Invalid, require
from rebind_reads import same

# The native capture and its write report accompany guard.CACHES[split].
# These anchors are independent of the cache IDs carried by LL1.
NATIVE = {
    "tune": (
        "7cf447934f954af64b531a2fcf765573011c8206cd046e12a3d866876afb2e9f",
        "a16af60014eb7a6e69020ed32d3b43b877ba40d74c063cf0868d521ec384fee8",
    ),
    "guard": (
        "916d4d2c9d61176072a6c3de2c2d9b941759740e3b900cf77a6166b8c16d66cd",
        "7f94e012454287460a70fb1f97266c3063b1f05a1974aa780e1b372653b659f0",
    ),
    "holdout": (
        "166a59a3c5dc6df585dfbc465ee95ed1946bd10092c7a31f429c6e5243b6db56",
        "8bec5d76e8b8dccd2ffa273adc48004f1b757554579e204a812423df8b856203",
    ),
}
SPLITS = tuple(NATIVE)
SCORES = {"primary", "bank", "probe", "vad", "native_wake_ms"}


def _stamps(paths):
    return exp.stamps({path: path for path in paths})


def _check(pins):
    require(
        all(
            exp.outside(path) == path and path.is_file() and path.stat().st_nlink == 1
            for path in pins
        ),
        "si1_location",
    )
    stamps = _stamps(pins)
    require(len({s[:2] for s in stamps.values()}) == len(pins), "si1_alias")
    proof.check_pins(pins)
    require(_stamps(pins) == stamps, "si1_input_changed")
    return stamps


def _lines(path):
    with path.open(encoding="utf8") as source:
        for line in source:
            yield strict.parse(line)


def _inventory(root, split):
    directory = root / split
    manifest = directory / "manifest.jsonl"
    folder = root / f"rc24b-cache-{split}"
    archive = folder / "inference.json"
    native = folder / "native.jsonl"
    side = folder / "native.jsonl.cache.json"
    pins = {manifest: binder.BANKS[split]}
    for mode in ll.MODES:
        slot = f"{mode}-{split}"
        pins[root / ll.BATCH / slot / "input.pins"] = ll.INPUT[slot]
    original = _check(pins)
    pins[archive] = guard.CACHES[split]
    pins[native], pins[side] = NATIVE[split]
    # Listing paths are compared as data. Only names built here can be opened.
    bases = set()
    for mode in ll.MODES:
        slot = f"{mode}-{split}"
        index = root / ll.BATCH / slot / "input.pins"
        bound, prefix = ll.listing(index, ll.inputs(slot), absolute=True)
        bases.update(prefix)
        pins.update({root / name: sha for name, sha in bound.items()})
    require(len(bases) == 1, "si1_mixed_roots")
    names = {"manifest.jsonl"}
    for case in _lines(manifest):
        key = case["id"]
        require(
            case["split"] == split
            and key.startswith(split + "-")
            and recognize.ID.fullmatch(key)
            and key + ".wav" not in names,
            "si1_case",
        )
        names.add(key + ".wav")
        pins[directory / (key + ".wav")] = case["sha256"]
    require(
        len(names) == ll.BANKS[split] + 1
        and {p.name for p in directory.iterdir()} == names,
        "si1_grid",
    )
    stamps = _check(pins)
    require(_stamps(original) == original, "si1_index_changed")
    return pins, stamps, archive, native, side


def _events(path, cases):
    rows = list(_lines(path))
    require([r["id"] for r in rows] == list(cases), "si1_wave_order")
    return dict(zip(cases, rows, strict=True))


def _run(root, split, mode, cases, info, pins):
    data, capture, record = (root / p for p in ll.inputs(f"{mode}-{split}"))
    events = _events(capture, cases)
    proof.validate_events(events, cases)
    reads = {}
    grid = (
        (k, i, clip)
        for k, event in events.items()
        for i, clip in enumerate(event["clips"])
    )
    for (key, i, clip), row in zip(grid, _lines(data), strict=True):
        require(
            row["id"] == key and type(row["clip"]) is int and row["clip"] == i,
            "si1_read_order",
        )
        ll.check_read(cases[key], clip, row)
        reads[key, i] = row
    link = strict.parse(record.read_bytes())
    hashes = dict(reads_sha256=pins[data], capture_sha256=pins[capture])
    ll.check_rebind(link, info, mode, events, reads, hashes)
    return SimpleNamespace(events=events, reads=reads, link=link)


def _sidecar(side, native, cases, runs, pins, archive):
    report = strict.parse(side.read_bytes())
    key = report["stored"]
    cur, h90 = (runs[m].link for m in ll.MODES)
    models = cur["models"]
    require(
        same(models, {k: v for k, v in h90["models"].items() if k != "probe"})
        and same(cur["decoder_packages"], h90["decoder_packages"]),
        "si1_models",
    )
    expected = dict(
        format=binder.CACHE,
        manifest=cur["reference"]["bank"]["manifest_sha256"],
        adapter=key["adapter"],
        arch="x86_64",
        ort=models["onnxruntime"]["sha256"],
        rate=16000,
        frame=proof.FRAME,
        vad=models["vad"]["sha256"],
        primary=binder.PRIMARY,
        bank=True,
        probe=binder.PROBE,
    )
    require(
        report.keys() == guard.SIDECAR
        and report["mode"] == "write"
        and report["schema"] == binder.CACHE
        and report["parakeet"] == "live"
        and report["cache_sha256"] == pins[archive]
        and report["capture_sha256"] == pins[native]
        and same(report["requested"], key)
        and same(key, expected)
        and type(key["adapter"]) is list
        and len(key["adapter"]) == 3
        and all(re.fullmatch("[a-f0-9]{64}", v) for v in key["adapter"])
        and same(
            report["policy"],
            dict(threshold=binder.THRESHOLD, probe_min=binder.PROBE_MIN, settle_ms=0),
        )
        and same(report["cases"], len(cases))
        and same(
            report["frames"], sum(c["samples"] // proof.FRAME for c in cases.values())
        )
        and report["trace_wake_timing"] == "native_ms"
        and report["replay_lookup_sum_ms"] is None
        and binder.timing(report["pipeline_wall_sum_ms"])
        and binder.timing(report["recorded_wake_sum_ms"]),
        "si1_native_report",
    )
    original = _events(native, cases)
    # This older schema lacks command_tail. Use the explicitly unknown
    # state in a disposable copy only for the shared structural validator.
    adapted = {}
    for k, event in original.items():
        clips = event["clips"]
        require(
            type(clips) is list
            and all(c.keys() == proof.CLIP - {"command_tail"} for c in clips),
            "si1_native_capture",
        )
        adapted[k] = event | {"clips": [c | {"command_tail": "unknown"} for c in clips]}
    proof.validate_events(adapted, cases)
    elapsed = math.fsum(
        name_cover.native_score(t[2]) for e in original.values() for t in e["trace"]
    )
    require(
        math.isclose(elapsed, report["recorded_wake_sum_ms"], rel_tol=1e-9),
        "si1_native_time",
    )
    return report, original


def _segment(path, item, original, cur, h90):
    signal = item["signal"]
    require(
        item.keys() == {"signal", "scores"}
        and signal.keys() == {"id", "wav", "pcm", "frames"}
        and len(item["scores"]) == len(signal["frames"]) == cur["frames"],
        "si1_archive_wave",
    )
    # observe verifies each PCM frame, full PCM, WAV, original primary and
    # bank scores, the merged H90 secondary and the raw VAD probability.
    acoustic = cache.observe(path, item, cur, h90)
    for scores, old, a, b in zip(
        item["scores"], original["trace"], cur["trace"], h90["trace"], strict=True
    ):
        require(
            scores.keys() == SCORES
            and type(scores["native_wake_ms"]) is int
            and scores["native_wake_ms"]
            == cache.U32.unpack(name_cover.F32.pack(old[2]))[0]
            and a[0] == b[0]
            and (a[1] == b[1] or b[1] > a[1] and b[1] >= binder.PROBE_MIN)
            and name_cover.native_score(old[0]) == name_cover.native_score(a[0])
            and name_cover.native_score(old[1]) == name_cover.native_score(b[1]),
            "si1_trace",
        )
    with wave.open(str(path), "rb") as source:
        pcm = source.readframes(source.getnframes())
    for event in (original, cur, h90):
        for clip in event["clips"]:
            column = 0 if clip["kind"] == 1 else 1
            require(
                clip["end"] % (proof.FRAME // 2) == 0
                and clip["score"]
                >= (binder.THRESHOLD if column == 0 else name_cover.BANK_MIN)
                and any(t[column] == clip["score"] for t in event["trace"]),
                "si1_clip",
            )
            pairs.unique(pcm, clip)
    result, _ = speech_islands.segment(
        [online.Acoustic(v, r) for v, r in acoustic], item["scores"]
    )
    return result


def _load(root, split):
    require(type(split) is str and split in SPLITS, "si1_split")
    require(
        isinstance(root, Path) and root.is_absolute() and exp.outside(root) == root,
        "si1_root",
    )
    pins, stamps, archive, native, side = _inventory(root, split)
    cases, info = light_losses.bank(root, split)
    runs = {m: _run(root, split, m, cases, info, pins) for m in ll.MODES}
    report, original = _sidecar(side, native, cases, runs, pins, archive)
    records = cache.envelope(archive, report)
    decisions = {}
    for key, record in zip(cases, records, strict=True):
        decisions[key] = _segment(
            root / split / (key + ".wav"),
            record,
            original[key],
            runs["cur"].events[key],
            runs["h90"].events[key],
        )
    require(
        _check(pins) == stamps
        and set((root / split).iterdir())
        == {p for p in pins if p.parent == root / split},
        "si1_inputs_changed",
    )
    return cases, runs, decisions


def load(root: Path, split: str):
    """Return every registered ID, including empty captures and empty decisions."""
    try:
        return _load(root, split)
    except Invalid:
        raise
    except Exception:
        raise Invalid("si1_input") from None

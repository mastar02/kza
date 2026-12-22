"""FP192-A. Recover the original RC27 pair VAD, independently of both zones.

Unlike BA8-C's report, this adapter also verifies the historical score archive
and every synthetic WAV. No inference, selection by publication or re-timing.
"""

import struct
import wave
from pathlib import Path

import ambient_contrast_cache as cache
import ambient_contrast_inputs as pcm
import bridge_continuous_inputs as ba8
import flow_pairs_bank as bank
import rearm_proof_inputs as proof
import rebind_reads as binder
from experiment import Invalid, outside, require

_ARCHIVE = "rc27flow1/scores.json"
_CURRENT = "rc27flow1/cur.jsonl.cache.json"
_Zone = tuple[int, int, bool]
_Row = tuple[str, tuple[float, ...], int, tuple[_Zone, _Zone]]


def _trace(event):
    # BA8-C has authenticated the whole publication. Only coordinates are
    # needed by the aligned uniqueness check. Omit every shadow transcript.
    return {k: event[k] for k in ("id", "sha256", "frames", "trace")} | {
        "clips": [{"start": c["start"], "end": c["end"]} for c in event["clips"]]
    }


def _scores(root, cases, streams):
    pin = proof.CACHE[proof.PAIRS]
    archive = cache.authenticated(pcm.parse(pcm.read(root / _ARCHIVE, pin)), pin)
    side = pcm.parse(ba8._read(root, _CURRENT))
    require(binder.same(archive["key"], side["stored"]), "cache_key")
    records = archive["waves"]
    require(type(records) is list and len(records) == len(cases), "cache_size")
    scores = {}
    seen = set()
    for i, (key, record) in enumerate(zip(cases, records, strict=True)):
        pair, variant = divmod(i, len(bank.GAPS))
        require(key == f"tune-90-{pair:03}-{variant}", "pair_order")
        raw = pcm.audio(root / "rc27pairs1", cases[key])
        # wave binds the frame bits, original timing and both traces to S16.
        events = dict(
            current=_trace(streams["cur"][key]),
            subordinate=_trace(streams["sub"][key]),
        )
        ticks = proof.wave(key, events, record, raw, None)
        digest = record["signal"]["pcm"]
        require(digest not in seen, "duplicate_pair_pcm")
        seen.add(digest)
        scores[key] = tuple(tick.vad for tick in ticks)
    return scores


def _zone(raw, zone):
    start, end = zone["onset"], zone["end"]
    body = raw[bank.WIDTH * start : bank.WIDTH * end]
    require(bank.digest(body) == zone["body_sha256"], "zone_pcm")
    return start, end, zone["request"]


def inventory(root: Path) -> tuple[_Row, ...]:
    """Return every sealed pair in acquisition order, including silent frames.

    VAD values are original binary32 probabilities per 1280 samples. The gap
    is in whole frames and the two half-open scoring intervals are in samples.
    """
    try:
        require(root == outside(root) and root.is_dir(), "pair_root")
        cases, streams = ba8.load(root)
        scores = _scores(root, cases, streams)
        # Only now open the positional annotations. Re-authenticate each WAV
        # while verifying its exact, potentially unaligned, two body slices.
        labels = ba8.labels(root, cases)
        rows = []
        for key, case in cases.items():
            raw = pcm.audio(root / "rc27pairs1", case)
            a, b = labels[key]["zones"]
            zones = (_zone(raw, a), _zone(raw, b))
            rows.append((key, scores[key], labels[key]["gap_frames"], zones))
        for name in ba8.PINS:
            ba8._read(root, name)
        pcm.read(root / _ARCHIVE, proof.CACHE[proof.PAIRS])
        return tuple(rows)
    except (
        AttributeError,
        EOFError,
        IndexError,
        KeyError,
        OSError,
        OverflowError,
        TypeError,
        ValueError,
        struct.error,
        wave.Error,
    ):
        raise Invalid("pair_evidence") from None

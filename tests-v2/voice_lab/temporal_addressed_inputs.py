"""HX877. Bind BA15 synthetic PCM, P12 clocks and ordinary publication history."""

from pathlib import Path
import re
import struct

import addressed_inputs as ba
import addressed_run as acquisition
from experiment import Invalid, require
from hybrid_run import sha
import rearm_proof_inputs as evidence
from rebind_reads import PROBE_MIN

REPLAY = "d34572bde6409f910d731030455588c00a03543d54c7c7b5aceeda2c82bb3bdb"
CACHE = "ff3e79cdf014ed208e81896783df4c7ebf6ea6348c5d4f80a8b106b095084167"


def _current(root):
    # BA15 checks both full banks, the native signal and both replay orders.
    # Release the other arms before reopening the single pinned archive.
    cases, runs, info = ba.load(root, acquisition.NATIVE, acquisition._spec(REPLAY))
    seals = info["seals"]
    require(seals["manifest"] == ba.MANIFEST and seals["cache"] == CACHE, "hx877_seals")
    repeat = info["comparison"]["repeat"]["current"]["waves"]
    require(type(repeat) is int and repeat == 0, "hx877_repeat")
    current = runs["current"]
    require(
        list(cases) == list(current) and len(cases) == ba.CASES,
        "hx877_order",
    )
    return cases, current


def _read(root, exposures):
    cases, current = _current(root)
    records = ba.cache._archive(root / ba.NATIVE, ba.BANK + ".json", CACHE)["waves"]
    require(len(records) == len(cases), "hx877_count")
    waves, facts, seen = {}, {}, set()
    frames = 0
    for (key, case), record in zip(cases.items(), records, strict=True):
        event = current[key]
        require(
            event["id"] == case["id"] == key
            and event["sha256"] == case["sha256"]
            and type(event["frames"]) is int
            and event["frames"] * evidence.FRAME == case["samples"],
            "hx877_case",
        )
        # The pinned WAV has a canonical 44-byte header. BA15 already has
        # whole frames, so this digest covers the entire S16 signal as stored.
        wav = ba.cache.read(root / ba.BANK, key + ".wav", case["sha256"])
        raw = wav[44:]
        pcm = sha(raw)
        require(pcm not in exposures, "hx877_exposure")
        require(pcm not in seen, "hx877_duplicate")
        seen.add(pcm)
        # Rebind current against every native frame, even after the first hit.
        # Its trace contains primary, bank and timing, never the P12 score.
        ticks, _ = evidence.signal(record, event, raw)
        # Measured resets OpenWakeWord per wave. The native cache stores
        # to_bits() before any policy, so P12 emits +0.0 until embedding 12.
        require(
            all(row["probe"] == 0 for row in record["scores"][:11]),
            "hx877_warmup",
        )
        first = next((i for i, t in enumerate(ticks, 1) if t.probe >= PROBE_MIN), None)
        waves[key] = raw
        facts[key] = dict(pcm=pcm, p12=first, published=bool(event["clips"]))
        frames += len(ticks)
    require(frames == ba.FRAMES, "hx877_frames")
    return cases, waves, facts


def load(root: Path, exposures: set[str]):
    """Use KS840 training digests, including their frame-padded variants."""
    require(
        isinstance(root, Path)
        and type(exposures) is set
        and exposures
        and all(type(p) is str and re.fullmatch("[0-9a-f]{64}", p) for p in exposures),
        "hx877_input",
    )
    try:
        return _read(root, exposures)
    except (
        AttributeError,
        IndexError,
        KeyError,
        OSError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
        struct.error,
    ):
        raise Invalid("hx877_inputs") from None

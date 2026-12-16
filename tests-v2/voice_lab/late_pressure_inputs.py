"""Build LP1 from the registered synthetic WAVs and archived model outputs only."""

import hashlib
import json
import math
import struct
import wave
from dataclasses import dataclass

import bridge_proof_inputs as proof
import causal_cover_cache as cache
import experiment as exp
import guard_pressure as guard
import rebind_reads as binder
from experiment import require
from name_cover import F32, FRAME, native_score

SCHEMA = "nexa-synthetic-late-pressure-v1"
SPLITS = {"tune": 348, "guard": 576, "holdout": 280}
BASE = "d9a27d2399ae999f82eb2236aa19d4531610d47f"
PREFIX = 60
HISTORY = 24
GAPS = range(31, 36)
ORIGINS = ("prefix", "wav")
PAIR = struct.Struct("<II")
PRE = F32.pack(0.001) * (FRAME * PREFIX)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bits(x):
    return cache.U32.unpack(F32.pack(x))[0]


@dataclass(frozen=True, slots=True)
class Tick:
    vad: int
    score: int
    rms: float


def served(ticks, pulse=None):
    return sha(
        b"".join(
            PAIR.pack(t.vad, bits(0.99) if i == pulse else t.score)
            for i, t in enumerate(ticks)
        )
    )


def position(ticks, onset, first, gap):
    if first is None:
        return dict(gap=gap, why="no_crossing", p=None, served=None)
    stop = PREFIX + first
    p = stop - gap
    require(p >= HISTORY and stop < len(ticks), "bad_distance")
    history = ticks[p - HISTORY : p + 1]
    peak_vad = max(cache.probability(t.vad) for t in history)
    peak_rms = max(t.rms for t in history)
    inside = (p + 1 - PREFIX) * FRAME > onset
    if inside:
        why = "after_onset"
    elif peak_vad >= native_score(0.1):
        why = "prior_vad"
    elif peak_rms > native_score(0.002):
        why = "prior_energy"
    else:
        why = "prefix" if p < PREFIX else "wav"
    # The target and natural crossing are both excluded here.
    between = [cache.probability(t.vad) for t in ticks[p + 1 : stop]]
    return dict(
        gap=gap,
        p=p,
        why=why,
        served=served(ticks, p) if why in ORIGINS else None,
        original=ticks[p].score,
        vad=ticks[p].vad,
        rms=bits(ticks[p].rms),
        prior_max_vad=bits(peak_vad),
        prior_max_rms=bits(peak_rms),
        prior35=sum(v >= native_score(0.35) for v in between),
        prior50=sum(v >= 0.5 for v in between),
        near35=sum(v >= native_score(0.35) for v in between[-2:]),
        near50=sum(v >= 0.5 for v in between[-2:]),
    )


def describe(case, pcm, ticks):
    require(
        len(ticks) * FRAME * 4 == len(pcm)
        and len(ticks) * FRAME == case["samples"]
        and 0 <= case["onset"] < case["end"] <= case["samples"],
        "input_size",
    )
    first = next(
        (
            i
            for i, t in enumerate(ticks)
            if cache.probability(t.score) >= binder.THRESHOLD
        ),
        None,
    )
    extended = PRE + pcm
    ticks = [Tick(0, 0, native_score(0.001))] * PREFIX + ticks
    row = {
        **{
            k: case[k]
            for k in ("id", "split", "onset", "end", "request", "action", "named")
        },
        "wav": case["sha256"],
        "pcm": sha(pcm),
        "extended": sha(extended),
        "frames": len(ticks) - PREFIX,
        "natural": served(ticks),
        "first": first,
        "first_score": ticks[PREFIX + first].score if first is not None else None,
        "slots": [position(ticks, case["onset"], first, d) for d in GAPS],
    }
    return row, extended, ticks


def read_wave(path, case, record):
    signal = record["signal"]
    require(
        record.keys() == {"signal", "scores"}
        and signal.keys() == {"id", "wav", "pcm", "frames"}
        and signal["id"] == case["id"]
        and signal["wav"] == case["sha256"] == exp.digest(path)
        and len(record["scores"]) == len(signal["frames"]) == case["samples"] // FRAME,
        "cache_wave",
    )
    pcm, ticks = bytearray(), []
    with wave.open(str(path), "rb") as f:
        require(
            (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes())
            == (1, 2, 16000, case["samples"]),
            "wave_format",
        )
        for pin, scores in zip(signal["frames"], record["scores"], strict=True):
            samples = cache.S16.unpack(f.readframes(FRAME))
            block = cache.PCM.pack(*(x / 32768 for x in samples))
            require(sha(block) == pin, "cache_frame")
            pcm.extend(block)
            rms = native_score(math.sqrt(sum(x * x for x in samples) / FRAME) / 32768)
            require(
                scores.keys() == {"vad", "primary", "bank", "probe", "native_wake_ms"},
                "cache_fields",
            )
            for key in ("vad", "primary", "bank", "probe"):
                cache.probability(scores[key])
            ticks.append(Tick(scores["vad"], scores["primary"], rms))
        require(not f.readframes(1) and sha(pcm) == signal["pcm"], "cache_pcm")
    require(not path.is_symlink() and exp.digest(path) == signal["wav"], "wave_changed")
    return describe(case, pcm, ticks)


def archive(path, split):
    proof.check_pins({path: guard.CACHES[split]})
    # Check the original Rust envelope once. The external SHA pins all
    # unconsumed channels, timings, adapters and native model fingerprints.
    with path.open(encoding="utf8") as f:
        raw = json.load(f, object_pairs_hook=guard.unique)
    bank = raw["bank"]
    key = bank["key"]
    require(
        raw.keys() == {"bank", "sha256"}
        and bank.keys() == {"key", "waves"}
        and sha(
            json.dumps(
                bank, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode()
        )
        == raw["sha256"]
        and key["format"] == binder.CACHE
        and key["manifest"] == binder.BANKS[split]
        and key["primary"] == binder.PRIMARY
        and key["probe"] == binder.PROBE
        and key["bank"] is True
        and key["rate"] == 16000
        and key["frame"] == FRAME
        and len(bank["waves"]) == SPLITS[split],
        "cache_envelope",
    )
    return bank["waves"]


def inputs(root):
    for split, count in SPLITS.items():
        directory = root / split
        path = root / f"rc24b-cache-{split}" / "inference.json"
        require(not path.parent.is_symlink(), "symlink_cache")
        cases, _ = proof.bank(directory)
        require(len(cases) == count, "wrong_grid")
        records = archive(path, split)
        for case, record in zip(cases.values(), records, strict=True):
            yield read_wave(directory / (case["id"] + ".wav"), case, record)
        proof.check_pins(
            {
                path: guard.CACHES[split],
                directory / "manifest.jsonl": binder.BANKS[split],
            }
        )


def arms(row):
    control = {"gap": 0, "p": None, "served": row["natural"]}
    return [control, *(s for s in row["slots"] if s["why"] in ORIGINS), control]

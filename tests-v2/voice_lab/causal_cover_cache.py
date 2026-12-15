"""Authenticate the optional H90 archive and derive only per-frame VAD and RMS."""

import hashlib
import json
import math
import struct
import wave
from pathlib import Path

import experiment as exp
import name_cover as base
import rebind_reads as binder
from experiment import require

S16 = struct.Struct(f"<{base.FRAME}h")
PCM = struct.Struct(f"<{base.FRAME}f")
U32 = struct.Struct("<I")


def probability(bits):
    require(type(bits) is int and 0 <= bits < 1 << 32, "cache_bits")
    value = base.F32.unpack(U32.pack(bits))[0]
    require(0.0 <= value <= 1.0, "cache_probability")
    return value


def envelope(path, sidecar):
    data = exp.read_json(path)
    archive = data["bank"]
    # Archive::encode hashes the compact Rust struct in field order. No float
    # literals occur here. The exact bytes are separately pinned by rebind.
    encoded = json.dumps(
        archive, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    require(
        data.keys() == {"sha256", "bank"}
        and archive.keys() == {"key", "waves"}
        and hashlib.sha256(encoded.encode()).hexdigest() == data["sha256"]
        and binder.same(archive["key"], sidecar["stored"])
        and archive["key"]["probe"] == binder.PROBE,
        "cache_envelope",
    )
    return archive["waves"]


def observe(wav, item, cur, h90):
    # exp.validate_bank has already verified the registered manifest, voice,
    # WAV format, exact hash and frame count for this non-private fixture.
    signal = item["signal"]
    require(
        signal["wav"] == cur["sha256"] == h90["sha256"]
        and exp.digest(wav) == signal["wav"]
        and cur["id"] == h90["id"] == signal["id"],
        "cache_wave",
    )
    result = []
    digest = hashlib.sha256()
    with wave.open(str(wav), "rb") as audio:
        for sha, scores, (p, b, _), (_, merged, _) in zip(
            signal["frames"], item["scores"], cur["trace"], h90["trace"], strict=True
        ):
            samples = S16.unpack(audio.readframes(base.FRAME))
            pcm = PCM.pack(*(x / 32768 for x in samples))
            require(hashlib.sha256(pcm).hexdigest() == sha, "cache_frame")
            digest.update(pcm)
            # The integral energy of 1280 signed 16-bit samples is below 2**53.
            rms = base.native_score(
                math.sqrt(sum(x * x for x in samples) / base.FRAME) / 32768
            )
            primary, bank, probe, vad = (
                probability(scores[k]) for k in ("primary", "bank", "probe", "vad")
            )
            require(
                primary == base.native_score(p)
                and bank == base.native_score(b)
                and max(bank, probe if probe >= binder.PROBE_MIN else 0.0)
                == base.native_score(merged),
                "cache_trace",
            )
            result.append((vad, rms))
        require(
            not audio.readframes(1) and digest.hexdigest() == signal["pcm"], "cache_pcm"
        )
    return result


def load(cache, bank, cur, h90):
    path, pin = cache
    require(not Path(path).is_symlink(), "symlink_input")
    path = exp.outside(Path(path))
    require(pin == h90.link["cache_sha256"], "unbound_cache")
    base.check_pin(path, pin)
    sidecar = exp.read_json(Path(str(h90.capture) + ".cache.json"))
    records = envelope(path, sidecar)
    rows = {}
    for key, item in zip(cur.events, records, strict=True):
        rows[key] = observe(
            bank / (key + ".wav"), item, cur.events[key], h90.events[key]
        )
    base.check_pin(path, pin)
    return rows

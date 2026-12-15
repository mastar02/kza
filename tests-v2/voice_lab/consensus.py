"""Congelar controles sintéticos completos para la casa simulada de Nexa."""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import io
import json
import math
import os
import platform
import re
import sys
import tempfile
import wave
from array import array
from dataclasses import dataclass
from pathlib import Path

import corpus
import experiment as exp
import measure
import name_controls
import recognize
from experiment import Invalid, require

SUITE = "consensus-v1"
# This exact published pair predates the room-tone reader. Keep the original
# generator signature only for these bytes. New freezes sign the actual files.
FROZEN_V1 = (
    "28ca950307500086359e9c414d99386a2adfb85e19acb378a7eebc402abe7085",
    "64d892235759e789b937e0d105213969c4e96cf4a1e1b0184da6e36c3d39f80e",
)
FROZEN_GENERATOR = "29de08bc98d6e095b623afc8b6dac7c069b92f67b56076c4de982fcf9bc436d0"
VOICES = tuple(corpus.VOICES["tune"])
COMPETITORS = tuple(n for n in name_controls.NAMES if n != "Nexa") + (
    "Nesa",
    "Dexa",
    "Lexa",
)
PAUSES = (0, 640, 1120, 1760, 2400)
ACTIONS = (
    ("on", "prendé la luz", "no prendas la luz"),
    ("off", "apagá la luz", "no apagues la luz"),
    ("room_on", "prendé el escritorio", "no prendas el escritorio"),
    ("room_off", "apagá el escritorio", "no apagues el escritorio"),
)
MAX_WAV = 1_048_576
SEED = 432_000


def encoded(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def key(v, effect, variant, p=0):
    # Keep the existing transport and its signed readers intact. The normal
    # tune grid cannot contain any 8xx index and rejects this separate suite.
    return f"tune-{v}-{800 + 20 * effect + variant:03}-{p}"


@dataclass(frozen=True)
class Sentence:
    id: str
    voice: int
    family: str
    parts: tuple[str, ...]
    text: str
    pause_ms: int
    seed: int
    paired_id: str | None
    expected: str


def grid():
    for v in range(len(VOICES)):
        for i, (effect, command, prohibition) in enumerate(ACTIONS):
            seed = SEED + v * 101 + i
            original = f"Nexa, {command}"
            positive = key(v, i, 0)
            yield Sentence(
                positive, v, "direct", (original,), original, 0, seed, None, effect
            )
            for j, name in enumerate(COMPETITORS, 1):
                text = f"{name}, {command}"
                yield Sentence(
                    key(v, i, j),
                    v,
                    "competitor",
                    (text,),
                    text,
                    0,
                    seed,
                    positive,
                    "none",
                )
            for p, gap in enumerate(PAUSES):
                paused = key(v, i, 13, p)
                yield Sentence(
                    paused,
                    v,
                    "address_pause",
                    ("Nexa", command),
                    original,
                    gap,
                    seed,
                    None,
                    effect,
                )
                # Every negative retains the entirety of both clauses.
                for variant, family, parts, text, pair in (
                    (
                        14,
                        "quote_before",
                        ("En la tele se escuchó", original),
                        f"En la tele se escuchó «{original}»",
                        positive,
                    ),
                    (
                        15,
                        "negation_before",
                        ("No le dije", original),
                        f"No le dije «{original}»",
                        positive,
                    ),
                    (
                        16,
                        "prohibition",
                        ("Nexa", prohibition),
                        f"Nexa, {prohibition}",
                        paused,
                    ),
                    (
                        17,
                        "quote_after",
                        (original, "es un ejemplo que estoy leyendo"),
                        f"«{original}» es un ejemplo que estoy leyendo",
                        positive,
                    ),
                ):
                    yield Sentence(
                        key(v, i, variant, p),
                        v,
                        family,
                        parts,
                        text,
                        gap,
                        seed,
                        pair,
                        "none",
                    )
            p = (2 * i + v) % len(PAUSES)
            yield Sentence(
                key(v, i, 18, p),
                v,
                "reordered",
                (command, "es lo que nunca le pediría a Nexa"),
                f"«{command}» es lo que nunca le pediría a Nexa",
                PAUSES[p],
                seed,
                key(v, i, 13, p),
                "none",
            )


def plan():
    rows = list(grid())
    catalog = {s.id: s for s in rows}
    require(
        0 < len(rows) == len(catalog) <= 478 and len(COMPETITORS) == 12, "invalid_grid"
    )
    for s in rows:
        if s.paired_id is None:
            require(
                s.expected in corpus.EFFECTS and s.text.startswith("Nexa, "),
                "invalid_positive",
            )
        else:
            partner = catalog[s.paired_id]
            require(
                s.expected == "none"
                and partner.voice == s.voice
                and partner.expected in corpus.EFFECTS,
                "invalid_pair",
            )
    return rows


def generator_source():
    return {
        name: exp.digest(exp.LAB / name)
        for name in ("consensus.py", "corpus.py", "name_controls.py")
    }


def check_piece(raw):
    require(
        isinstance(raw, bytes)
        and 640 <= len(raw) // 2 <= 12 * corpus.HZ
        and len(raw) % 2 == 0,
        "invalid_piece",
    )
    samples = array("h", raw)
    if sys.byteorder != "little":
        samples.byteswap()
    require(
        -32767 < min(samples) < -32 and 32 < max(samples) < 32767,
        "silent_or_clipped_piece",
    )


def assemble(s, chunks, provenance):
    """Do not crop any segment. Align the shared request on the same frame phase."""
    require(len(chunks) == len(s.parts), "wrong_part_count")
    gap = s.pause_ms * (corpus.HZ // 1000)
    phase = (s.seed % 4) * 320
    if s.family in ("quote_before", "negation_before"):
        phase = (phase - len(chunks[0]) // 2 - gap) % corpus.FRAME
    onset = 30 * corpus.FRAME + phase
    signal = bytearray(2 * onset)
    parts = []
    for i, (text, raw) in enumerate(zip(s.parts, chunks, strict=True)):
        if i:
            signal.extend(bytes(2 * gap))
        start = len(signal) // 2
        signal.extend(raw)
        parts.append(
            {
                "text": text,
                "start": start,
                "end": len(signal) // 2,
                "pcm16_sha256": sha(raw),
            }
        )
    end = len(signal) // 2
    total = (math.ceil(end / corpus.FRAME) + 66) * corpus.FRAME
    signal.extend(bytes(2 * (total - end)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, corpus.HZ, 0, "NONE", "not compressed"))
        wav.writeframes(signal)
    wav = buf.getvalue()
    require(len(wav) <= MAX_WAV, "oversized_wave")
    name, speaker, speed = VOICES[s.voice]
    row = {
        "schema": "nexa-synthetic-v1",
        "id": s.id,
        "split": "tune",
        "suite": SUITE,
        "provenance_sha256": provenance,
        "family": s.family,
        "paired_id": s.paired_id,
        "text": s.text,
        "expected": s.expected,
        "request": s.expected != "none",
        "action": s.expected in corpus.EFFECTS,
        "named": measure.words(s.text)[:1] == ["nexa"],
        "room": "escritorio",
        "profile": "pause" if s.pause_ms else "near",
        "voice": name,
        "speaker": speaker,
        "length_scale": speed,
        "voice_sha256": corpus.VOICE_HASHES[name],
        "voice_config_sha256": name_controls.CONFIG[name],
        "seed": s.seed,
        "pause_ms": s.pause_ms,
        "parts": parts,
        "onset": onset,
        "end": end,
        "samples": total,
        "clipped": 0,
        "sha256": sha(wav),
    }
    measure.check_case(s.id, row)
    return row, wav


def write_bank(root, metadata, load):
    """Freeze each complete phrase once per speaker, sharing literal clauses."""
    provenance = encoded(metadata)
    with (root / "provenance.json").open("xb") as out:
        out.write(provenance)
    previous = None
    with (root / "manifest.jsonl").open("xb") as manifest:
        for s in plan():
            if previous != s.voice:
                synth = load(s.voice)
                previous = s.voice
                pieces = {}
            for text in s.parts:
                if text not in pieces:
                    raw = synth(text)
                    check_piece(raw)
                    require(raw == synth(text), "nondeterministic_synthesis")
                    pieces[text] = raw
            row, wav = assemble(s, [pieces[t] for t in s.parts], sha(provenance))
            with (root / (s.id + ".wav")).open("xb") as f:
                f.write(wav)
            manifest.write(encoded(row))
    return exp.digest(root / "manifest.jsonl")


def read_bytes(path, limit):
    require(
        path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= limit,
        "invalid_file",
    )
    return path.read_bytes()


def check_v1(meta, pin, stamp):
    sources = generator_source()
    if (pin, stamp) == FROZEN_V1:
        sources["consensus.py"] = FROZEN_GENERATOR
    runtime = meta["runtime"]
    require(
        meta["suite"] == SUITE
        and meta["sources"] == sources
        and meta["voices"] == name_controls.voice_hashes()
        and re.fullmatch("[a-f0-9]{40}", meta["git"])
        and meta["synthetic_only"] is True
        and re.fullmatch("[a-f0-9]{64}", runtime["piper_module_sha256"])
        and all(
            isinstance(runtime[k], str) and runtime[k]
            for k in ("python", "machine", "numpy", "scipy", "onnxruntime")
        ),
        "invalid_provenance",
    )


def validate(root, pin):
    """Only an externally pinned, complete bank can enter the native runner."""
    require(
        root.name == "consensus"
        and not root.is_symlink()
        and re.fullmatch("[0-9a-f]{64}", pin),
        "consensus_required",
    )
    rows = plan()
    expected = {"manifest.jsonl", "provenance.json", *(s.id + ".wav" for s in rows)}
    require({p.name for p in root.iterdir()} == expected, "unexpected_inventory")
    manifest = root / "manifest.jsonl"
    raw = read_bytes(manifest, 2_000_000)
    require(sha(raw) == pin, "consensus_sha256")
    provenance = read_bytes(root / "provenance.json", 32_000)
    meta = json.loads(provenance)
    stamp = sha(provenance)
    recipe = None
    if "variant" in meta:
        import consensus_room

        recipe = consensus_room.Recipe(meta, provenance)
    else:
        check_v1(meta, pin, stamp)
    cases = recognize.indexed(manifest)
    require(list(cases) == [s.id for s in rows], "incomplete_or_reordered_grid")
    seen = {}
    for s in rows:
        row = cases[s.id]
        wav = read_bytes(root / (s.id + ".wav"), MAX_WAV)
        require(sha(wav) == row["sha256"], "changed_wave")
        with wave.open(io.BytesIO(wav), "rb") as f:
            require(
                (f.getframerate(), f.getnchannels(), f.getsampwidth())
                == (corpus.HZ, 1, 2),
                "wave_format",
            )
            signal = f.readframes(f.getnframes())
        chunks = []
        for text, part in zip(s.parts, row["parts"], strict=True):
            start, end = part["start"], part["end"]
            require(
                type(start) is int
                and type(end) is int
                and 0 <= start < end <= len(signal) // 2,
                "invalid_bounds",
            )
            piece = signal[2 * start : 2 * end]
            value = sha(piece)
            k = (s.voice, text)
            if k not in seen:
                check_piece(piece)
                seen[k] = value
            require(seen[k] == value, "changed_shared_piece")
            chunks.append(piece)
        descriptor, rebuilt = assemble(
            s, chunks, recipe.parent_stamp if recipe else stamp
        )
        if recipe:
            descriptor, rebuilt = recipe.apply(descriptor, rebuilt)
        require(
            encoded(descriptor) == encoded(row) and wav == rebuilt, "invalid_recipe"
        )
    require(
        exp.digest(manifest) == pin and exp.digest(root / "provenance.json") == stamp,
        "changed_inputs",
    )
    return cases, {
        "split": "tune",
        "suite": SUITE,
        "cases": len(cases),
        "manifest_sha256": pin,
        "provenance_sha256": stamp,
        **(recipe.finish(pin) if recipe else {}),
    }


def freeze(voices, root):
    import numpy as np
    import onnxruntime as ort
    from piper_tts import PiperVoice, SynthesisConfig
    from scipy.signal import resample_poly

    ort.disable_telemetry_events()
    source = exp.source()
    pins = name_controls.voice_hashes()
    paths = {name: voices / name for name in pins}
    for name, path in paths.items():
        require(
            path.resolve() == path and exp.digest(path) == pins[name], "unknown_voice"
        )
    before = exp.stamps(paths)
    metadata = {
        "suite": SUITE,
        "synthetic_only": True,
        "git": source["git"],
        "sources": generator_source(),
        "voices": pins,
        "runtime": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "piper_module_sha256": exp.digest(Path(inspect.getfile(PiperVoice))),
            "onnxruntime": ort.__version__,
            **{k: importlib.metadata.version(k) for k in ("numpy", "scipy")},
        },
    }

    def load(v):
        name, speaker, speed = VOICES[v]
        voice = PiperVoice.load(paths[name + ".onnx"])
        config = SynthesisConfig(
            speaker_id=speaker, length_scale=speed, noise_scale=0, noise_w_scale=0
        )
        rate = voice.config.sample_rate
        factor = math.gcd(rate, corpus.HZ)

        def synth(text):
            chunks = [
                c.audio_float_array for c in voice.synthesize(text, syn_config=config)
            ]
            require(chunks, "empty_synthesis")
            # Retain even the quietest prefix. Add the requested gap only
            # after the complete segment, including the TTS engine's pauses.
            speech = np.concatenate(chunks)
            require(
                speech.ndim == 1 and len(speech) and np.isfinite(speech).all(),
                "invalid_synthesis",
            )
            pcm = resample_poly(speech, corpus.HZ // factor, rate // factor)
            peak = np.max(abs(pcm))
            require(np.isfinite(pcm).all() and peak > 0.002, "empty_synthesis")
            gain = min(0.055 / max(0.0001, np.sqrt(np.mean(pcm**2))), 0.82 / peak)
            return np.rint(pcm * (32768 * gain)).astype("<i2").tobytes()

        return synth

    pin = write_bank(root, metadata, load)
    require(
        before == exp.stamps(paths) and source == exp.source(), "changed_during_freeze"
    )
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("voices", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    old = os.umask(0o077)
    try:
        voices = exp.outside(args.voices)
        root = exp.outside(args.output)
        require(
            not args.output.is_symlink()
            and not root.is_relative_to(voices)
            and root.name == "consensus",
            "invalid_output",
        )
        root.mkdir(mode=0o700)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "consensus"
            stage.mkdir(mode=0o700)
            pin = freeze(voices, stage)
            _, info = validate(stage, pin)
            for item in stage.iterdir():
                item.rename(root / item.name)
        validate(root, pin)
        print(json.dumps(info, sort_keys=True))
        return 0
    except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001 - never echo paths or decoder errors.
        print(
            str(error) if isinstance(error, Invalid) else "invalid_consensus_bank",
            file=sys.stderr,
        )
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    sys.exit(main())

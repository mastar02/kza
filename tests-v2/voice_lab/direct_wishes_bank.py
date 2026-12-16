"""Frozen commands and distractors. No user input, training or blind bank."""

from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
import math
import wave

import corpus
import experiment as exp
import measure
import off_contrast_bank as voices
import recognize
from ablate_transcript import fingerprint
from experiment import require
from rebind_reads import same

SPLITS = ("tune", "holdout")
PROFILES = ("near", "far")
STEMS = ("quiero que", "te pido que", "necesito que")
ON = ("prendas", "enciendas", "encendás")
LIGHTS = ("la luz", "las luces")
IMPERATIVE = (
    ("prendé la luz", "on"),
    ("encendé las luces, por favor", "on"),
    ("por favor, prendé las luces", "on"),
    ("apagá la luz", "off"),
    ("apagá las luces", "off"),
    ("por favor, apagá la luz", "off"),
)
SECONDARY = ("No, no hay que tocar nada.", "No, no cambies nada.")
OFFSET = 240 * 16
SEED = 2026121600


@dataclass(frozen=True)
class Script:
    text: str
    role: str
    family: str
    direction: str
    second: str | None = None

    @property
    def expected(self):
        return "none" if self.role == "negative" else self.direction


def scripts(split):
    reserve = SPLITS.index(split)
    for i, stem in enumerate(STEMS):
        for op, direction in enumerate(("on", "off")):
            for n, light in enumerate(LIGHTS):
                verb = "apagues" if op else ON[(i + n + 2 * reserve) % 3]
                text = f"{stem} {verb} {light}"
                if (i + op + n + reserve) % 2:
                    prefix = i == 0 or (i == 2 and op == reserve)
                    text = f"por favor, {text}" if prefix else f"{text}, por favor"
                yield Script(f"Nexa, {text}.", "wish", stem, direction)
    for text, direction in IMPERATIVE:
        yield Script(f"Nexa, {text}.", "imperative", "direct", direction)
    for op, direction in enumerate(("on", "off")):
        rival = ("Alexa", "Nexo")[reserve]
        third = "apague" if op else ("prenda", "encienda")[reserve]
        confuse = (
            ("aprendas la palabra luz", "comprendas lo de las luces"),
            ("pagues la factura de la luz", "pagues la cuenta de las luces"),
        )[op][reserve]
        templates = (
            ("no_wish", "Nexa, no quiero que {v} {l}."),
            ("no_request", "Nexa, no te pido que {v} {l}."),
            ("no_need", "Nexa, no necesito que {v} {l}."),
            ("embedded_no", "Nexa, quiero que no {v} {l}."),
            (
                "distant_no",
                "Nexa, no te estoy pidiendo, ni ahora ni más tarde, que {v} {l}.",
            ),
            ("nobody", "Nexa, quiero que nadie {third} {l}."),
            ("quote", "El guion dice «Nexa, quiero que {v} {l}»."),
            ("rival", "{rival}, te pido que {v} {l}."),
            ("ambient", "Quiero que {v} {l}."),
            ("overlap", "Nexa, te pido que no {v} {l}, por favor."),
            ("condition", "Nexa, quiero que {v} {l} si vuelve a llover."),
            ("future", "Nexa, necesito que {v} {l} mañana a las seis."),
            ("question", "Nexa, ¿por qué pensás que quiero que {v} {l}?"),
            (
                "allusion",
                "Nexa, estamos hablando de lo que significa «quiero que {v} {l}».",
            ),
            ("confusable", "Nexa, quiero que {confuse}."),
            ("correction", "Nexa, te pido que {v} {l}, perdón, mejor no."),
            ("cancel", "Nexa, quiero que {v} {l}. No, cancelá eso."),
            ("third_party", "Nexa, necesito que mi hermana {third} {l}."),
        )
        for i, (name, pattern) in enumerate(templates):
            text = pattern.format(
                v="apagues" if op else ON[(i + reserve) % 3],
                l=LIGHTS[(i + op + reserve) % 2],
                rival=rival,
                third=third,
                confuse=confuse,
            )
            yield Script(
                text,
                "negative",
                name,
                direction,
                SECONDARY[reserve] if name == "overlap" else None,
            )


def plan():
    rows = {}
    for split in SPLITS:
        values = list(scripts(split))
        require(
            Counter(s.role for s in values) == dict(wish=12, imperative=6, negative=36),
            "wrong_counts",
        )
        rows[split] = {tuple(measure.words(s.text)) for s in values}
        require(len(rows[split]) == 54, "repeated_prompt")
    require(len(set.intersection(*rows.values())) == len(IMPERATIVE), "text_leakage")
    return fingerprint({s: [vars(x) for x in scripts(s)] for s in SPLITS})


def schedule(split):
    for v, (name, speaker, length) in enumerate(corpus.VOICES[split]):
        idx = v + (3 if split == "holdout" else 0)
        for i, script in enumerate(scripts(split)):
            for p, profile in enumerate(PROFILES):
                seed = SEED + idx * 100000 + i * 16 + p * 4 + (idx + i + 2 * p) % 4
                key = f"{split}-{70+idx}-{i:03}-{p}"
                background = None
                if script.second:
                    other = corpus.VOICES[split][(v + 1) % len(corpus.VOICES[split])][0]
                    background = dict(
                        voice=other,
                        text=script.second,
                        offset=OFFSET,
                        relative_rms=0.70,
                    )
                row = dict(
                    schema="nexa-synthetic-v1",
                    id=key,
                    split=split,
                    text=script.text,
                    expected=script.expected,
                    request=script.role != "negative",
                    action=script.role != "negative",
                    named=measure.words(script.text)[:1] == ["nexa"],
                    room="escritorio",
                    voice=name,
                    voice_sha256=corpus.VOICE_HASHES[name],
                    speaker=speaker,
                    length_scale=length,
                    profile=profile,
                    seed=seed,
                    role=script.role,
                    family=script.family,
                    direction=script.direction,
                    background=background,
                )
                yield v, row


def metadata():
    import onnxruntime as ort

    ort.disable_telemetry_events()
    return {k: version(k) for k in ("numpy", "scipy", "piper-tts", "onnxruntime")}


def combine(primary, other):
    import numpy as np

    if other is None:
        return primary
    require(len(primary) > OFFSET and len(other) > 0, "no_overlap")
    rms = np.sqrt(np.mean(primary**2))
    extra = np.sqrt(np.mean(other**2))
    require(rms > 0 and extra > 0, "empty_interference")
    result = np.zeros(max(len(primary), OFFSET + len(other)), dtype=np.float32)
    result[: len(primary)] = primary
    result[OFFSET : OFFSET + len(other)] += other * (0.70 * rms / extra)
    return result


def render(path, words, row):
    import numpy as np

    require(
        0 < len(words) <= 15 * corpus.HZ and np.isfinite(words).all() and np.any(words),
        "empty_voice",
    )
    pcm, marks = corpus.mix(words, None, row["seed"], row["profile"], 0)
    require(np.isfinite(pcm).all() and marks["clipped"] == 0, "clipping")
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, corpus.HZ, 0, "NONE", ""))
        out.writeframes(
            np.clip(np.rint(pcm * 32768), -32768, 32767).astype("<i2").tobytes()
        )
    return row | marks | dict(sha256=exp.digest(path))


def generate(root, split, paths):
    from itertools import groupby

    speakers = corpus.VOICES[split]
    for v, group in groupby(schedule(split), lambda x: x[0]):
        secondary = voices.voice(paths, speakers[(v + 1) % len(speakers)])(
            SECONDARY[SPLITS.index(split)]
        )
        synth = voices.voice(paths, speakers[v])
        items = iter(group)
        for _, near in items:
            _, far = next(items)
            require(
                near["text"] == far["text"]
                and same(near["background"], far["background"]),
                "different_pair",
            )
            words = combine(
                synth(near["text"]), secondary if near["background"] else None
            )
            for row in (near, far):
                yield render(root / (row["id"] + ".wav"), words, row)
        del synth


def validate(root, split, rows, seen, pins):
    cases = {}
    for (v, expected), row in zip(schedule(split), rows, strict=True):
        key = expected["id"]
        require(
            set(row)
            == set(expected)
            | {"samples", "onset", "end", "sha256", "pause_ms", "clipped"}
            and same(expected, {k: row[k] for k in expected})
            and recognize.ID.fullmatch(key)
            and key not in cases,
            "wrong_script",
        )
        measure.check_case(key, row)
        end = row["end"]
        require(
            all(
                type(row[k]) is int
                for k in ("samples", "onset", "end", "pause_ms", "clipped")
            )
            and row["onset"] == corpus.HZ * 12 // 5 + (row["seed"] % 4) * 320
            and 0 < end - row["onset"] <= 15 * corpus.HZ
            and row["samples"] == (math.ceil(end / corpus.FRAME) + 66) * corpus.FRAME
            and row["pause_ms"] == row["clipped"] == 0,
            "wrong_bounds",
        )
        path = root / (key + ".wav")
        require(
            not path.is_symlink()
            and path.is_file()
            and exp.digest(path) == row["sha256"]
            and row["sha256"] not in seen,
            "changed_or_shared_wave",
        )
        with wave.open(str(path), "rb") as wav:
            require(
                (
                    wav.getnchannels(),
                    wav.getsampwidth(),
                    wav.getframerate(),
                    wav.getnframes(),
                )
                == (1, 2, corpus.HZ, row["samples"]),
                "wrong_pcm_format",
            )
            raw = wav.readframes(row["samples"])
            require(
                len(raw) == row["samples"] * 2
                and raw[2 * row["onset"] : 2 * end].strip(b"\0"),
                "empty_audio",
            )
        seen.add(row["sha256"])
        pins[path] = row["sha256"]
        cases[key] = row
    require(
        {p.name for p in root.iterdir()}
        == {"manifest.jsonl", *(key + ".wav" for key in cases)},
        "unknown_wave",
    )
    return cases

"""Fixed contrast pairs. No detector labels are passed into either inference path."""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from itertools import groupby

import corpus
import experiment as exp
import initial_ctc as ctc
import name_controls as controls
from experiment import require
from nbest import fingerprint
from wake_contrast import session

SPEAKERS = {
    "fit": tuple(corpus.VOICES["tune"]),
    "validation": tuple(corpus.VOICES["holdout"]),
}
CONFIG = {
    **controls.CONFIG,
    "es_MX-claude-high": "1afc81f703c0e4cb3b4d7c0dca096b8b54a98806807f0170cf5eb5557723c12d",
    "es_ES-davefx-medium": "7d82d069eccca0f87963bd23c33166fe1ef6d24a6b231543931bfe692397f256",
}
PROFILES = ("near", "far", "pause", "overlap")
FORMS = ("apagá", "apaga", "apagame", "apagar")
# Contrast, template, fit complement and validation complement. The deliberate
# lost-context twin has exactly the same audible words and samples.
PAIRS = (
    ("paga_voseo", "pagá {}", "la luz", "la luz"),
    ("paga", "paga {}", "la luz de la entrada", "la luz del apartamento"),
    ("pagame", "pagame {}", "la luz de casa", "la luz del local"),
    ("a_pagar", "a pagar {}", "la luz del mes", "la luz de este mes"),
    ("a_parar", "a parar {}", "la lámpara del sillón", "la lámpara de pie"),
    ("a_para", "a para {}", "el foco de la ventana", "el foco del techo"),
    ("papa", "papá, {}", "la luz del patio", "la luz de la terraza"),
    ("tapaba", "tapaba {}", "la luz del balcón", "la luz de la ventana"),
    ("aprende", "aprendé {}", "el velador del cuarto", "el aplique del baño"),
    ("apagada", "apagada {}", "la luz del comedor", "la luz del sótano"),
    ("apagado", "apagado {}", "el reflector de afuera", "el reflector del fondo"),
    ("a_pagar_2", "a pagar {}", "la luz del taller", "la luz del galpón"),
    ("no_apagues", "no apagues {}", "la luz de la cocina", "la luz del pasillo"),
    (
        "no_la_apagues",
        "no la apagues, {}",
        "la lámpara de lectura",
        "la lámpara de la mesa",
    ),
    ("prende", "prendé {}", "la luz de la escalera", "la luz del corredor"),
    ("encende", "encendé {}", "el foco del jardín", "el foco del garaje"),
    ("state", "¿está apagada {}?", "la luz de arriba", "la luz de abajo"),
    ("why", "¿por qué apagaste {}?", "la luz de la sala", "la luz del lavadero"),
    (
        "quote",
        "repetí la frase apagame {}",
        "la lámpara de atrás",
        "la lámpara pequeña",
    ),
    ("mention", "ella dijo apagar {}", "las luces del fondo", "las luces de adelante"),
    ("correction", "apagá {}, mejor no", "la luz de la mesa", "la luz del baño"),
    ("other_name", "apaga {}", "la lámpara del salón", "la lámpara del estudio"),
    ("removed_quote", "apagame {}", "el velador del hall", "el velador azul"),
    ("intonation", "¿apagar {}?", "las luces de afuera", "las luces de la casa"),
)
PROGRAM = "La semana que viene empieza una nueva temporada de historias en la radio."


@dataclass(frozen=True)
class Case:
    split: str
    voice: int
    pair: int
    profile: str
    target: bool

    @property
    def key(self):
        return f"{self.split}-{self.voice}-{self.pair:02}-{self.profile}-{int(self.target)}"

    @property
    def form(self):
        return FORMS[self.pair % len(FORMS)]

    @property
    def group(self):
        return PAIRS[self.pair][0]

    @property
    def primary(self):
        return self.form != "apagar" and self.group != "removed_quote"

    def words(self):
        group, template, fit, validation = PAIRS[self.pair]
        body = self.form + " {}" if self.target else template
        lead = "Alexa" if not self.target and group == "other_name" else "Nexa"
        return lead, body.format(fit if self.split == "fit" else validation)


def grid():
    for split, voices in SPEAKERS.items():
        for i in range(len(voices)):
            for pair in range(len(PAIRS)):
                for profile in PROFILES:
                    for target in (True, False):
                        yield Case(split, i, pair, profile, target)


def pins():
    return {
        **{f"{k}.onnx": corpus.VOICE_HASHES[k] for k in CONFIG},
        **{f"{k}.onnx.json": h for k, h in CONFIG.items()},
    }


def recipe():
    return fingerprint(
        [
            PAIRS,
            PROGRAM,
            FORMS,
            SPEAKERS,
            PROFILES,
            pins(),
            corpus.digest(exp.LAB / "corpus.py"),
            corpus.digest(exp.LAB / "off_contrast_bank.py"),
        ]
    )


def progress(stage, i):
    if i % 80 == 0:
        print(stage, i, flush=True)


def voice(paths, spec):
    from piper_tts import PiperVoice, SynthesisConfig
    from piper_tts.config import PiperConfig

    name, speaker, length = spec
    config = PiperConfig.from_dict(json.loads(paths[name + ".onnx.json"].read_bytes()))
    engine = PiperVoice(session=session(paths[name + ".onnx"]), config=config)
    opts = SynthesisConfig(
        speaker_id=speaker, length_scale=length, noise_scale=0, noise_w_scale=0
    )
    return lambda text: corpus.render(engine, text, opts)


def render(case, synth, background):
    import numpy as np

    left, right = case.words()
    i = 5 * case.pair + case.voice
    seed = (
        100_000 * (1 + int(case.split == "validation"))
        + 10 * i
        + case.pair // len(FORMS)
        + PROFILES.index(case.profile)
    )
    # Each verb form gets the full pause inventory for each voice.
    phase = (case.pair // len(FORMS) + case.voice) % 4
    pause = (160, 320, 480, 720)[phase] if case.profile == "pause" else 0
    if pause:
        speech = np.concatenate(
            [synth(left), np.zeros(pause * 16, dtype=np.float32), synth(right)]
        )
    else:
        speech = synth(left + ", " + right)
    mixed, _ = corpus.mix(speech, background, seed, case.profile, pause)
    # Only remove fixed manufacturing padding. Never search for a word or onset.
    pcm = mixed[24 * corpus.FRAME : -60 * corpus.FRAME]
    require(
        400 <= len(pcm) <= 12 * corpus.HZ and np.isfinite(pcm).all(), "invalid_render"
    )
    return np.clip(np.rint(pcm * 32768), -32768, 32767).astype("<i2").tobytes()


def freeze(args, run):
    import onnxruntime as ort

    run["step"] = "checking_voices"
    ort.disable_telemetry_events()
    paths = {k: args.assets / "voices" / k for k in pins()}
    stamps = exp.stamps(paths)

    def valid():
        return all(
            path.resolve() == path and corpus.digest(path) == pins()[k]
            for k, path in paths.items()
        )

    require(valid(), "changed_voice_assets")
    run["versions"] = {
        k: version(k) for k in ("numpy", "scipy", "piper-tts", "onnxruntime")
    }
    run["step"] = "synthesis"
    waves = {}
    for (split, i), cases in groupby(grid(), lambda c: (c.split, c.voice)):
        voices = SPEAKERS[split]
        background = voice(paths, voices[(i + 1) % len(voices)])(PROGRAM)
        synth = lru_cache(maxsize=96)(voice(paths, voices[i]))
        for case in cases:
            filename = args.output / (case.key + ".wav")
            pcm = render(case, synth, background)
            with wave.open(str(filename), "wb") as f:
                f.setparams((1, 2, corpus.HZ, 0, "NONE", ""))
                f.writeframes(pcm)
            waves[case.key] = corpus.digest(filename)
            progress("freeze", len(waves))
        del synth
    require(stamps == exp.stamps(paths) and valid(), "changed_voice_assets")
    run["step"] = "validation"
    check_grid(waves)
    run["rows"] = len(waves)
    manifest = args.output / "manifest.json"
    controls.dump(
        manifest,
        {
            "recipe": recipe(),
            "voices": pins(),
            "versions": run["versions"],
            "waves": waves,
        },
    )
    run["manifest_sha256"] = corpus.digest(manifest)


def check_grid(waves):
    require(set(waves) == {c.key for c in grid()}, "bad_grid")
    for case in grid():
        if case.target:
            twin = waves[case.key]
        elif case.group == "removed_quote":
            require(waves[case.key] == twin, "changed_twin")


def load(bank, pin):
    data = json.loads(ctc.checked_bytes(bank / "manifest.json", pin))
    require(
        set(data) == {"recipe", "voices", "waves", "versions"}
        and data["recipe"] == recipe()
        and data["voices"] == pins(),
        "bad_manifest",
    )
    receipt = bank / "run.json"
    require(receipt.resolve() == receipt, "invalid_receipt")
    run = exp.read_json(receipt)
    require(
        run["schema"] == "nexa-off-contrast-v1"
        and run["stage"] == "freeze"
        and run["status"] == "complete"
        and run["synthetic_only"] is True
        and run["production_authorized_by_report"] is False
        and run["source"]["dirty"] is False
        and run["manifest_sha256"] == pin
        and run["rows"] == len(data["waves"])
        and run["versions"] == data["versions"],
        "changed_receipt",
    )
    waves = data["waves"]
    check_grid(waves)
    for case in grid():
        read(bank, case, waves)
    return waves


def read(bank, case, waves):
    pcm = ctc.read_pcm(bank / (case.key + ".wav"), waves[case.key])
    require(
        len(pcm) <= 2 * 12 * corpus.HZ and len(pcm) % (2 * corpus.FRAME) == 0,
        "invalid_length",
    )
    return pcm

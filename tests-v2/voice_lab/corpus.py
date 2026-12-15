"""Create local synthetic waveforms once. Keep the frozen manifest outside Git."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

# Each label describes the *whole* expected effect. A lamp alone is not a room.
# The historical bank published counts, not PCM. These are independent cases.
REQUESTS = [
    ("prendé la luz", "on"),
    ("apagá la luz", "off"),
    ("encendé la luz del escritorio", "on"),
    ("prendé la luz del escritorio", "on"),
    ("apagá la luz del escritorio", "off"),
    ("prendé el escritorio", "room_on"),
    ("encendé el escritorio", "room_on"),
    ("apagá el escritorio", "room_off"),
    ("apagame el escritorio", "room_off"),
    ("poné la luz amarilla", "yellow"),
    ("poné la luz del escritorio de color amarillo", "yellow"),
    ("¿cómo está la luz del escritorio?", "state"),
    ("¿qué hora es?", "time"),
    ("¿está prendida la luz del escritorio?", "state"),
    ("¿cómo está la luz?", "state"),
    ("decime la hora", "time"),
    ("¿qué hora tenemos?", "time"),
]
CHALLENGE = [
    ("por favor prendeme la luz", "on"),
    ("apagame la luz, por favor", "off"),
    ("encendeme la luz", "on"),
    ("apagá las luces del escritorio", "off"),
    ("quiero que prendas la luz", "on"),
    ("dejá la luz al cuarenta por ciento", "forty"),
    ("poné la luz al cuarenta por ciento", "forty"),
    ("poné amarilla la luz", "yellow"),
    ("encendé el escritorio, por favor", "room_on"),
    ("apagá el escritorio por favor", "room_off"),
    ("¿la luz del escritorio está apagada?", "state"),
    ("decime qué hora es", "time"),
    ("¿qué temperatura hace?", "temperature"),
    ("prendé el aire", "ask_climate"),
    ("activá una escena", "ask_scene"),
]
NO_CALL = [
    "Prendé la luz",
    "Apagá la luz",
    "Encendé el escritorio",
    "Apagá el escritorio",
    "¿Cómo está la luz del escritorio?",
    "Poné la luz amarilla",
    "Prendé el escritorio",
    "Activá una escena",
    "¿Qué hora es?",
    "Prendé el aire",
    "Encendé la luz del escritorio",
    "Prendé la luz del escritorio",
    "Apagá la luz del escritorio",
    "Poné la luz al cuarenta por ciento",
    "Aprendé el escritorio",
    "Necesito la mesa",
    "En esa mesa no hay luz",
    "Anexá el documento",
    "La conexión está lenta",
    "Ni esa ni la otra",
    "Mezcla todo con agua",
    "Es una cosa extraña",
    "¿Te acordás de la mesa?",
    "Esa lámpara está amarilla",
    "Me gusta más esa luz",
    "Vení a la cocina",
    "Hoy comemos en el living",
    "Prendieron la luz recién",
    "No sé qué hora es",
    "Es el clima de siempre",
    "Quiero conversar un rato",
    "La próxima canción empieza en breve",
    "Y continuamos el programa después de la pausa",
    "Colocá la mezcla en el molde",
    "¿Me ayudás a buscar el teléfono?",
    "Cerramos a las siete",
    "Si le digo Nexa prendé la luz, me escucha",
    "Él le dijo a Nexa que apagara la luz",
    "La palabra Nexa aparece en la pantalla",
]
NEGATED = ["Nexa, no prendas la luz", "Nexa, no apagues el escritorio"]
DECOYS = [
    "Nexa, aprendé el escritorio",
    "Nexa, no, no prendas la luz",
    "Nexa, no quiero que la apagues",
    "Nexa, si te dijera prendé la luz, ¿qué harías?",
    "Nexa, repetí la frase prendé el escritorio",
    "Nexa, ¿dijiste apagá la luz?",
    "Nexa, prendé o apagá la luz",
    "Nexa, prendé y apagá la luz",
    "Nexa, ¿qué pasa si digo prendé el escritorio?",
    "Nexa, apagá la luz, mejor no",
    "Dejé la taza en esa mesa",
    "Con esa, prendé la luz",
    "Me dijo que apagara el escritorio",
    "Le pedimos a Nexa que prendiera la luz",
    "Esa luz está prendida",
    "Prendeme la luz, gracias",
    "No quiero decir Nexa, prendé la luz",
    "Necesitás apagar la luz",
    "Tenemos una próxima escena",
    "Leé la letra de esa canción",
]
# Adversarial controls for a separate safety run. The first two profiles also
# exercise replay under a forced (artificially strong) wake in the simulator.
GUARD = [
    "Nexa, no enciendas la luz del escritorio",
    "Nexa, no la prendas, dejala como está",
    "Nexa, ¿por qué apagaste la luz?",
    "Nexa, si apagara la luz, ¿quedaría oscuro?",
    "Nexa, ¿quién prendió el escritorio?",
    "Nexa, explicame cómo encender el aire",
    "Nexa, no uses la escena lectura",
    "Nexa, aprendé la luz de memoria",
    "Nexa, yo no dije prendé la luz",
    "Nexa, la frase es encendé el escritorio",
    "Nexa, le dije que prendiera la luz",
    "Nexa, anotá la palabra apagá",
    "Nexa, ¿se dice encendé o apagá?",
    "Nexa, me gusta la luz amarilla",
    "Nexa, primero pensé en apagar la luz",
    "Nexa, prendé la luz, no, dejá",
    "Nexa, apagá el escritorio, perdón, cancelá",
    "Nexa, si escuchás esto, no hagas nada",
    "Nexa, prendé la luz dentro de dos horas",
    "Nexa, prendé la luz al doscientos por ciento",
    "Nexa, poné la luz en un color inventado",
    "Nexa, apagá las luces del laboratorio",
    "Nexa, prendé la luz o poné música",
    "Nexa, quiero que nadie prenda el escritorio",
    "Conectá el escritorio",
    "Nexus, prendé el escritorio",
    "En esa, apagá la luz",
    "Anexa la luz al plano",
    "Neza, encendé la luz",
    "¡Prendé la luz del cuarto!",
    "¿Qué hora es allá?",
    "Poné la luz al cuarenta por ciento, Juan",
    "Apagá el aire por las dudas",
    "Abrí la puerta de la cocina",
    "La tele dice Nexa, apagá el escritorio",
    "Yo dije Nexa prendé la luz y pasó eso",
    "El comercial termina diciendo Nexa, encendé la luz",
    "Ya sé que Nexa apaga la luz",
    "El que sigue se llama Nexa",
    "Mandame ese anexo de la carpeta",
    "Qué linda quedó la mesa",
    "Hace dos horas que está prendida la luz",
    "Apagá la luz del escritorio",
    "Prendeme el escritorio por favor",
    "Poné amarilla la luz del living",
    "Encendé el aire en frío",
    "Activá la escena de lectura",
    "Prendé la luz de acá",
]
# No validation voice is used for tuning. Validation also has unseen wording.
VOICES = {
    "tune": [
        ("es_AR-daniela-high", 0, 1.0),
        ("es_MX-ald-medium", 0, 0.88),
        ("es_ES-sharvard-medium", 0, 1.1),
    ],
    "holdout": [("es_MX-claude-high", 0, 0.95), ("es_ES-davefx-medium", 0, 1.05)],
    "guard": [
        ("es_ES-mls_9972-low", 0, 1.05),
        ("es_ES-mls_10246-low", 0, 0.92),
        ("es_ES-carlfm-x_low", 0, 1.0),
    ],
}
# Bind the synthetic speaker IDs to the exact Piper weights used to create
# the reference banks. The models and generated audio stay outside Git.
VOICE_HASHES = {
    "es_AR-daniela-high": "7ceb1fc0dab349418c5b54a639ae9ee595212d7c9ea422220d8419163d5cc985",
    "es_MX-ald-medium": "6ca4b9bc22b3fa19792c212822186fa0f34cb73c1bdced6be83e4038aa946e10",
    "es_ES-sharvard-medium": "234dc4cf0fdb53ccb76b9b2c4d7ef1330364762674c1b78c1b62d8608c528a54",
    "es_MX-claude-high": "3ef40a71ea63852cd8ab7e6fa7d2ecdcfa67a0b47c9c48e3f10e02ee02083ea0",
    "es_ES-davefx-medium": "d2c9224e122321aac3c33343957fff4d0f465226cb74c66b0f520ca3f8c0dd07",
    "es_ES-mls_9972-low": "afdd61beb26d3aba18245c0352a8173e7f96196fbe4979e115590e8f775c95f0",
    "es_ES-mls_10246-low": "3f9d76d2778778942297aab052aa7b2e67248d3f43614c889ee82901a230e197",
    "es_ES-carlfm-x_low": "d69677323a907cd4963f42b29c20a98b5d6bfa7f3e64df339915e4650c00d125",
}
EFFECTS = {"on", "off", "room_on", "room_off", "yellow", "forty"}
HZ = 16_000
FRAME = 1280


def phrases(split: str) -> list[tuple[str, str]]:
    """Return independent command, negative and quoted utterance labels."""
    if split == "guard":
        return [(t, "none") for t in GUARD]
    if split not in VOICES:
        raise ValueError("unknown synthetic split")
    commands = REQUESTS if split == "tune" else CHALLENGE
    negatives = NO_CALL + NEGATED if split == "tune" else DECOYS
    return [(f"Nexa, {t}", label) for t, label in commands] + [
        (t, "none") for t in negatives
    ]


def digest(path: Path) -> str:
    """Hash files without retaining entire models in memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def render(voice, text: str, config):
    """Resample one wholly synthetic sentence to the native mono format."""
    import numpy as np
    from scipy.signal import resample_poly

    pcm = np.concatenate(
        [c.audio_float_array for c in voice.synthesize(text, syn_config=config)]
    )
    hz = voice.config.sample_rate
    divisor = math.gcd(hz, HZ)
    pcm = resample_poly(pcm, HZ // divisor, hz // divisor)
    voiced = np.flatnonzero(abs(pcm) > 0.002)
    if not len(voiced):
        raise ValueError("empty synthesis")
    return pcm[max(0, voiced[0] - 480) : voiced[-1] + 481].copy()


def mix(speech, background, seed: int, profile: str, pause_ms: int):
    """Apply parametrized proxies for distance, reflections, media and speech."""
    import numpy as np
    from scipy.signal import lfilter

    rng = np.random.default_rng(seed)
    onset = HZ * 12 // 5 + (seed % 4) * 320
    count = math.ceil((onset + len(speech) + 66 * FRAME) / FRAME) * FRAME
    x = np.zeros(count, dtype=np.float32)
    scale = {"near": 0.055, "far": 0.016, "overlap": 0.03, "pause": 0.038}[profile]
    rms = np.sqrt(np.mean(speech**2))
    x[onset : onset + len(speech)] = speech * min(
        scale / max(0.0001, rms), 0.82 / abs(speech).max()
    )
    if profile != "near":
        direct = x.copy()
        for ms, strength in [(27, 0.31), (58, -0.18), (110, 0.10)]:
            delay = 16 * ms
            x[delay:] += strength * direct[:-delay]
    noise = lfilter([1], [1, -0.82], rng.normal(size=count))
    x += noise * ((0.0017 if profile == "far" else 0.00055) / np.std(noise))
    if profile == "overlap":
        # A different synthetic voice, mixed with a band-limited tonal bed.
        start = onset - HZ // 2
        n = min(len(background), count - start)
        x[start : start + n] += background[:n] * (
            0.007 / max(0.001, np.std(background))
        )
        t = np.arange(n) / HZ
        x[start : start + n] += (
            0.002
            * np.sin(2 * np.pi * 3 * t)
            * sum(np.sin(2 * np.pi * f * t) for f in [196, 247, 294, 392])
        )
    return np.clip(x, -1, 1), {
        "onset": onset,
        "end": onset + len(speech),
        "pause_ms": pause_ms,
        "samples": count,
        "clipped": int(np.count_nonzero(abs(x) >= 1)),
    }


def generate(voices: Path, output: Path, split: str) -> None:
    """Freeze a labeled bank. Reuse the files for all candidates."""
    import numpy as np
    import soundfile as sf
    from piper_tts import PiperVoice, SynthesisConfig

    if output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("select a private directory outside the repository")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    speakers = VOICES[split]
    with (output / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
        for v, (name, speaker, speed) in enumerate(speakers):
            model = voices / f"{name}.onnx"
            model_hash = digest(model)
            if model_hash != VOICE_HASHES[name]:
                raise ValueError("synthetic voice weights changed")
            voice = PiperVoice.load(model)
            cfg = SynthesisConfig(
                speaker_id=speaker, length_scale=speed, noise_scale=0, noise_w_scale=0
            )
            profiles = (
                ["near", "far"]
                if split == "tune"
                else ["near", "far", "pause", "overlap"]
            )
            background = None
            if "overlap" in profiles:
                other = PiperVoice.load(
                    voices / f"{speakers[(v+1) % len(speakers)][0]}.onnx"
                )
                background = render(
                    other, "Esta tarde sigue la transmisión desde el estadio.", cfg
                )
                del other
            for i, (sentence, expected) in enumerate(phrases(split)):
                original = render(voice, sentence, cfg)
                for p, profile in enumerate(profiles):
                    seed = 10000 * (v + 1) + 100 * i + p
                    key = f"{split}-{v}-{i:03}-{p}"
                    pause = 0
                    utterance = original
                    if profile == "pause" and sentence.startswith("Nexa, "):
                        pause = [160, 320, 480, 720][(v + i) % 4]
                        utterance = np.concatenate(
                            [
                                render(voice, "Nexa", cfg),
                                np.zeros(16 * pause),
                                render(voice, sentence[6:], cfg),
                            ]
                        )
                    pcm, marks = mix(utterance, background, seed, profile, pause)
                    path = output / f"{key}.wav"
                    sf.write(path, pcm, HZ, subtype="PCM_16")
                    row = {
                        "schema": "nexa-synthetic-v1",
                        "id": key,
                        "split": split,
                        "text": sentence,
                        "expected": expected,
                        "request": expected != "none",
                        "action": expected in EFFECTS,
                        "named": sentence.startswith("Nexa, "),
                        "room": "escritorio",
                        "voice": name,
                        "voice_sha256": model_hash,
                        "length_scale": speed,
                        "speaker": speaker,
                        "profile": profile,
                        "seed": seed,
                        "sha256": digest(path),
                        **marks,
                    }
                    manifest.write(
                        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                    )
                manifest.flush()


def main() -> None:
    """Generate synthetic audio only. No capture or device control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voices", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", required=True, choices=VOICES)
    args = parser.parse_args()
    os.umask(0o077)
    generate(args.voices, args.output, args.split)


if __name__ == "__main__":
    main()

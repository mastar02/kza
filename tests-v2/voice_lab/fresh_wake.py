"""HF2. Pure generation of matched synthetic utterances, with no bank I/O."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from experiment import require

HZ, FRAME = 16000, 1280
SCHEMA = "nexa-fresh-wake-v1"
VOICES = (
    ("es_ES-mls_9972-low", 0, 1.05),
    ("es_ES-mls_10246-low", 0, 0.92),
    ("es_ES-carlfm-x_low", 0, 1.00),
    ("es_ES-davefx-medium", 0, 1.05),
)
# Scale of the base duration, target RMS, noise RMS.
_SETTINGS = {
    "brisk": (0.91, 0.043, 0.00065),
    "quiet_room": (1.08, 0.012, 0.0022),
    "pause_echo": (1.00, 0.024, 0.0013),
    "tv_mix": (0.96, 0.026, 0.0018),
}
PROFILES = tuple(_SETTINGS)
PAUSES = (200, 360, 520, 680)
ECHOES = ((19, 0.30), (61, -0.16), (137, 0.09))
FIR = (1.0, 0.73, 0.41, 0.20)
SEED = (20261216, 2)
LEAD, TAIL = 32, 40
EDGE = 0.002
BACKGROUND = "Quedan diez minutos y la visita busca el empate antes de los descuentos."

# Each rival receives its paired command verbatim, including punctuation.
_CALLS = (
    ("off", "Nexo", ", apagá el velador de la cómoda."),
    ("off", "Néxar", " apagame las luces junto al sillón."),
    ("off", "Alexa", ", apagá la luz del parrillero."),
    ("off", "Nexaí", ", ¿me apagás el foco del alero?"),
    ("on", "Nexas", ", prendé el aplique de la barra."),
    ("on", "Nesa", " prendeme la luz del rincón."),
    ("on", "Nexia", ", encendé las luces de la pérgola."),
    ("on", "Neca", ", ¿me prendés el farol de la vereda?"),
    ("time", "Nexus", ", ¿qué hora va siendo?"),
    ("temperature", "Anexa", ", ¿cuántos grados hay en el comedor?"),
    ("state", "Neza", ", ¿quedó prendida la lámpara del fondo?"),
    ("state", "Nixa", ", ¿cómo está la luz de la mesita?"),
)
_NONORDERS = (
    ", no me prendas el foco del alero, que el gurí duerme.",
    ", no apagues el velador de la cómoda, ¿ta?",
    ", dijimos que la luz de la pérgola queda como está.",
    ", ese pedido de prender el farol ya lo cancelé.",
)
_MENTIONS = (
    ("En la etiqueta decía", " con letra chiquita."),
    ("El gurí escribió", " en la tapa del cuaderno."),
    ("Ayer ensayamos la frase", " apagá la luz del parrillero."),
    ("Recién leí el ejemplo", " prendeme la luz del rincón."),
)


@dataclass(frozen=True)
class _Prompt:
    group: str
    intent: str
    lead: str
    rest: str
    prefix: str = ""

    @property
    def text(self):
        return (self.prefix + " " if self.prefix else "") + self.lead + self.rest

    def parts(self, paused):
        body = self.rest.lstrip(", ")
        if self.prefix:
            return self.prefix, self.lead, body
        return (self.lead, body) if paused else (self.text,)


_ITEMS = (
    *(_Prompt("request", intent, "Nexa", rest) for intent, _, rest in _CALLS),
    *(_Prompt("phonetic", "none", rival, rest) for _, rival, rest in _CALLS),
    *(_Prompt("named_nonorder", "none", "Nexa", rest) for rest in _NONORDERS),
    *(_Prompt("mention", "none", "Nexa", rest, prefix) for prefix, rest in _MENTIONS),
)


@dataclass(frozen=True)
class Case:
    voice: int
    item: int
    profile: str

    def __post_init__(self):
        require(
            type(self.voice) is int
            and 0 <= self.voice < len(VOICES)
            and type(self.item) is int
            and 0 <= self.item < len(_ITEMS)
            and type(self.profile) is str
            and self.profile in PROFILES,
            "hf2_case",
        )

    @property
    def key(self):
        return f"hf2-{self.voice}-{self.item:02d}-{PROFILES.index(self.profile)}"

    @property
    def pair(self):
        return self.item - len(_CALLS) if self.group == "phonetic" else self.item

    @property
    def group(self):
        return _ITEMS[self.item].group

    @property
    def intent(self):
        return _ITEMS[self.item].intent


def grid():
    for voice in range(len(VOICES)):
        for item in range(len(_ITEMS)):
            for profile in PROFILES:
                yield Case(voice, item, profile)


def recipe():
    """JSON-native, including every exact callback string and its order."""
    return {
        "schema": SCHEMA,
        "synthetic_only": True,
        "hz": HZ,
        "frame": FRAME,
        "voices": [list(v) for v in VOICES],
        "profiles": [
            dict(name=name, length_factor=rate, target_rms=rms, noise_rms=noise)
            for name, (rate, rms, noise) in _SETTINGS.items()
        ],
        "items": [
            dict(
                text=p.text,
                group=p.group,
                intent=p.intent,
                continuous=list(p.parts(False)),
                paused=list(p.parts(True)),
            )
            for p in _ITEMS
        ],
        "lead_frames": LEAD,
        "tail_frames": TAIL,
        "edge": EDGE,
        "echoes_ms": [list(e) for e in ECHOES],
        "pauses_ms": list(PAUSES),
        "seed": list(SEED),
        "fir": list(FIR),
        "background": BACKGROUND,
        "background_lead_ms": 400,
        "background_rms": 0.009,
        "direct_limit": 0.65,
        "background_limit": 0.20,
        "mix_limit": 0.94,
    }


def _source(synth, voice, text, scale):
    pcm = synth(voice, text, scale)
    require(
        type(pcm) is np.ndarray
        and pcm.ndim == 1
        and pcm.size >= 320
        and pcm.dtype in (np.dtype("f4"), np.dtype("f8"))
        and np.isfinite(pcm).all(),
        "hf2_synthesis",
    )
    # A callback may reuse its own scratch buffer on the next invocation.
    return pcm.astype(np.float64, copy=True)


def _edges(pcm):
    active = np.flatnonzero(np.abs(pcm) > EDGE)
    require(active.size > 0, "hf2_empty")
    return int(active[0]), int(active[-1]) + 1


def _gain(parts, rms, limit):
    peak = max(float(np.abs(part).max()) for part in parts)
    # Ignore only the artificial gap when setting the scale. The original
    # silence, punctuation and boundaries remain part of the waveform.
    energy = math.fsum(float(np.sum((part / peak) ** 2)) for part in parts)
    relative = math.sqrt(energy / sum(len(part) for part in parts))
    return min(rms / relative, limit) / peak


def _target(case, synth, onset, scale, rms, pause_ms):
    prompt = _ITEMS[case.item]
    parts = [
        _source(synth, case.voice, text, scale) for text in prompt.parts(pause_ms > 0)
    ]
    edges = [_edges(part) for part in parts]
    start = onset - edges[0][0]
    require(start >= 0, "hf2_lead")
    speech = np.concatenate((*parts[:-1], np.zeros(16 * pause_ms), parts[-1]))
    stop = start + len(speech)
    end = stop - len(parts[-1]) + edges[-1][1]
    name_onset = name_end = None
    if prompt.prefix:
        name_onset = start + len(parts[0]) + edges[1][0]
        name_end = start + len(parts[0]) + edges[1][1]
    elif case.group != "phonetic":
        name_onset = onset
        if pause_ms:
            name_end = start + edges[0][1]
    info = dict(
        source_start=start,
        source_end=stop,
        onset=onset,
        end=end,
        name_onset=name_onset,
        name_end=name_end,
        direct_gain=_gain(parts, rms, 0.65),
        length_scale=scale,
        pause_ms=pause_ms,
    )
    return speech, info


def _background(case, synth, target, info):
    other = (case.voice + 1) % len(VOICES)
    source = _source(synth, other, BACKGROUND, VOICES[other][2])
    first, _ = _edges(source)
    onset = info["onset"] - 400 * 16
    start = onset - first
    stop = start + len(source)
    left = max(start, info["source_start"])
    right = min(stop, info["source_end"])
    require(start >= 0 and right > left, "hf2_background_extent")
    speech = target[left - info["source_start"] : right - info["source_start"]]
    ambient = source[left - start : right - start]
    overlap = int(np.count_nonzero((np.abs(speech) > EDGE) & (np.abs(ambient) > EDGE)))
    require(overlap > 0, "hf2_no_overlap")
    info.update(
        background_voice=other,
        background_onset=onset,
        background_start=start,
        background_end=stop,
        background_gain=_gain([source], 0.009, 0.20),
        overlap_samples=overlap,
    )
    return source


def _noise(seed, n, rms):
    rng = np.random.Generator(np.random.PCG64(seed))
    norm = math.sqrt(math.fsum(x * x for x in FIR))
    return np.convolve(rng.standard_normal(n), FIR)[:n] * (rms / norm)


def render(case, synth):
    """Return JSON-ready metadata and headerless mono S16LE for one synthetic case."""
    require(type(case) is Case and callable(synth), "hf2_arguments")
    profile = PROFILES.index(case.profile)
    phase = (113 + 71 * case.voice + 43 * case.pair + 320 * profile) % FRAME
    rate, rms, noise_rms = _SETTINGS[case.profile]
    scale = round(VOICES[case.voice][2] * rate, 6)
    pause = PAUSES[(case.voice + case.pair) % 4] if case.profile == "pause_echo" else 0
    target, info = _target(case, synth, LEAD * FRAME + phase, scale, rms, pause)
    background = (
        _background(case, synth, target, info) if case.profile == "tv_mix" else None
    )
    room = () if case.profile == "brisk" else ECHOES
    start, stop = info["source_start"], info["source_end"]
    room_end = stop + (16 * room[-1][0] if room else 0)
    mix_end = max(room_end, info.get("background_end", 0))
    n = ((mix_end + FRAME - 1) // FRAME + TAIL) * FRAME
    seed = [*SEED, case.voice, case.pair, profile]
    mixed = _noise(seed, n, noise_rms)
    direct = target * info["direct_gain"]
    mixed[start:stop] += direct
    for delay, coefficient in room:
        shift = delay * 16
        mixed[start + shift : stop + shift] += coefficient * direct
    if background is not None:
        mixed[info["background_start"] : info["background_end"]] += (
            background * info["background_gain"]
        )
    peak = float(np.max(np.abs(mixed)))
    require(math.isfinite(peak) and peak > 0, "hf2_bad_mix")
    gain = min(1.0, 0.94 / peak)
    units = np.rint(mixed * gain * 32768)
    require(np.max(np.abs(units)) <= 32767, "hf2_saturation")
    pcm = units.astype("<i2").tobytes()
    return {
        "schema": SCHEMA,
        "id": case.key,
        "voice": case.voice,
        "item": case.item,
        "pair": case.pair,
        "profile": case.profile,
        "group": case.group,
        "intent": case.intent,
        "text": _ITEMS[case.item].text,
        "request": case.group == "request",
        "named": case.group in ("request", "named_nonorder"),
        "seed": seed,
        "phase": phase,
        "samples": n,
        **info,
        "room_end": room_end,
        "mix_end": mix_end,
        "mix_gain": gain,
        "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
    }, pcm

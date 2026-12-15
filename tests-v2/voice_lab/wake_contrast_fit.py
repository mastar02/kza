"""Speaker-held-out calibration on generated hard pairs only. No evaluation input."""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass

import corpus
import measure
from corpus import FRAME, HZ
from experiment import require

WINDOW = 12
WIDTH = 96
STEPS = 76
GATE = 0.90
SEED = 20261216
VOICES = tuple(corpus.VOICES["tune"])
PROFILES = ("direct", "reflected", "media")
RIVALS = (
    "Nexo",
    "Nexas",
    "Nexus",
    "Alexa",
    "Nexia",
    "Neza",
    "Next",
    "Anexa",
    "Neta",
    "Néstor",
    "Nexaí",
    "Nexos",
)
# Unique training continuations, including sibilant and vowel onsets.
TAILS = (
    "encendé el farol de mimbre",
    "apagá el velador de nogal",
    "prendé la guirnalda de papel",
    "dejá el aplique de la galería en azul",
    "subí la cortina de bambú",
    "silenciá el reloj de la repisa",
    "sumá membrillo al pedido",
    "sacá el arroz de la lista",
    "seleccioná la escena de lectura tranquila",
    "seguí con el disco de candombe",
    "avisame cuando hierva la polenta",
    "indicame cuánto falta para el ferry",
    "qué humedad hay en el invernadero",
    "qué día cae la feria de artesanos",
    "agendá la reunión del taller de barro",
    "programá tres minutos para el mate",
    "poné una alarma para el reparto de pan",
    "bajá un poco la música del parrillero",
    "traeme la receta del guiso de lentejas",
    "convertí nueve millas a kilómetros",
    "cuántos minutos quedan para el bizcochuelo",
    "mostrame el pronóstico del puerto",
    "pasá a la siguiente pista de tango",
    "hacé una lista para el campamento",
    "recordame la clase de cerámica",
    "no cambies la hora del despertador azul",
    "no borres el aviso del miércoles",
    "te puedo pedir una adivinanza",
    "me leés la agenda de la tarde",
    "buscá un cuento de ballenas",
    "decime la hora de Lisboa",
    "cómo quedó la iluminación del altillo",
)
MENTIONS = (
    "Dije Nexa cuando leí el cartel",
    "No es Nexa la marca de esa caja",
    "Anotó Nexa en el formulario",
    "La palabra Nexa aparecía en la revista",
    "Ayer nombró a Nexa por el parlante",
    "No digas Nexa en la grabación",
    "Sobre Nexa escribió una columna",
    "Con Nexa llegó el catálogo",
    "Según Nexa quedan doce figuritas",
    "Para Nexa elegimos una etiqueta roja",
    "Pusieron Nexa de título al dibujo",
    "Sin llamar a Nexa podemos contar el resto",
)
AMBIENT = (
    "Mezclá la harina en esa fuente",
    "El anexo quedó en el estante",
    "En esa esquina pasa el ómnibus",
    "Necesito seis cajas de cartón",
    "La conexión del teléfono mejoró",
    "No exactamente en ese lugar",
    "La mesa del balcón se mueve",
    "Tenés acceso al salón del fondo",
    "Me extraña que no cierre la ventana",
    "Nunca se anexa la copia sin firma",
    "El ensayo termina después de cenar",
    "En esta sección guardo las postales",
    "Prendé el calentador de toallas",
    "Apagá el faro de la bicicleta antes de entrar",
    "Qué hora marca el reloj del andén",
    "Ponele otra pila al control gris",
    "Subí el vidrio del asiento de atrás",
    "Abrí la persiana que da al jardín",
    "Se escucha la previa del partido",
    "Exacto el martes viene la mudanza",
)


@dataclass(frozen=True)
class Utterance:
    role: str
    text: str
    pair: int


@dataclass(frozen=True)
class Track:
    voice: int
    item: int
    role: str
    profile: str
    onset: int
    rate: float


def inventory():
    """Keep lexical continuations and rendering conditions matched across classes."""
    items = []
    for index, text in enumerate(TAILS):
        for style, joiner in enumerate((", ", " ")):
            pair = 2 * index + style
            rival = RIVALS[(index + 5 * style) % len(RIVALS)]
            items.append(Utterance("initial", "Nexa" + joiner + text, pair))
            items.append(Utterance("rival", rival + joiner + text, pair))
    for group, phrases in (
        ("isolated", RIVALS),
        ("mention", MENTIONS),
        ("ambient", AMBIENT),
    ):
        for text in phrases:
            items.append(Utterance(group, text, len(items)))
    return items


def recipe():
    """Bind every fixed training string, pairing, seed, and architecture."""
    payload = [vars(item) for item in inventory()]
    return {
        "inventory_sha256": hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest(),
        "utterances": len(payload),
        "voices": [v[0] for v in VOICES],
        "profiles": list(PROFILES),
        "seed": SEED,
        "steps": STEPS,
        "window": WINDOW,
        "width": WIDTH,
        "threshold": GATE,
        "calibration": {"pooled_pct": 97, "per_speaker_pct": 94},
    }


def onset_index(audio):
    """Find a stable onset in clean synthesis, ignoring isolated clicks and lead-in."""
    import numpy as np

    require(
        audio.ndim == 1 and len(audio) >= 480 and np.isfinite(audio).all(),
        "bad_synthesis",
    )
    frames = audio[: len(audio) // 160 * 160].reshape(-1, 160)
    power = np.mean(np.square(frames, dtype=np.float64), axis=1)
    active = power >= max(0.0015**2, power.max() * 0.035**2)
    stable = np.flatnonzero(active[:-2] & (active[1:-1] | active[2:]))
    require(len(stable), "missing_speech")
    return int(stable[0]) * 160


def augment(raw, source_rate, voice, pair, profile):
    """Identical tempo, position and noise seeds for both members of a pair."""
    import numpy as np
    from scipy.signal import lfilter, resample_poly

    rng = np.random.default_rng([SEED, voice, pair, profile])
    rate = (91, 100, 109)[(voice + pair + profile) % 3]
    pcm = resample_poly(raw, rate, 100) if rate != 100 else raw
    start = onset_index(pcm)
    onset = 30 * FRAME + int(rng.integers(FRAME))
    pre = min(start, 480)
    offset = onset - pre
    signal = np.zeros(STEPS * FRAME, dtype=np.float32)
    pcm = pcm[start - pre :][: len(signal) - offset]
    level = (0.053, 0.016, 0.029)[profile] * rng.uniform(0.8, 1.2)
    signal[offset : offset + len(pcm)] = pcm * min(
        level / max(0.0001, np.std(pcm)), 0.82 / np.max(np.abs(pcm))
    )
    if profile:
        direct = signal.copy()
        for center, gain in ((400, 0.29), (860, -0.20), (1780, 0.11)):
            delay = int(rng.integers(center - 100, center + 100))
            signal[delay:] += gain * rng.uniform(0.76, 1.24) * direct[:-delay]
    noise = lfilter([1], [1, -rng.uniform(0.55, 0.95)], rng.normal(size=len(signal)))
    signal += noise * ((0.00055, 0.0018, 0.0012)[profile] / np.std(noise))
    if profile == 2:
        t = np.arange(len(signal)) / HZ
        tone = sum(np.sin(2 * np.pi * f * t) for f in (165, 220, 262, 330))
        signal += 0.0021 * tone * np.sin(2 * np.pi * rng.uniform(1.8, 4.2) * t)
    signal = np.rint(np.clip(signal, -1, 32767 / 32768) * 32768) / 32768
    return signal.astype(np.float32), onset, source_rate * rate / 100


def training_set(paths, session, frontend):
    """Only the fixed Piper inventory is reachable here. No WAV reader or glob."""
    import numpy as np
    from piper_tts import PiperVoice, SynthesisConfig
    from piper_tts.config import PiperConfig

    items = inventory()
    count = len(items) * len(VOICES) * len(PROFILES)
    x = np.empty((count, STEPS, WIDTH), dtype=np.float32)
    tracks, pcm_hash = [], hashlib.sha256()
    for voice, (name, speaker, _) in enumerate(VOICES):
        config = PiperConfig.from_dict(
            json.loads(paths[name + ".onnx.json"].read_bytes())
        )
        tts = PiperVoice(session=session(paths[name + ".onnx"]), config=config)
        for i, item in enumerate(items):
            rate = (0.93, 1.0, 1.07)[(voice + item.pair // 3) % 3]
            options = SynthesisConfig(
                speaker_id=speaker, length_scale=rate, noise_scale=0, noise_w_scale=0
            )
            raw = corpus.render(tts, item.text, options)
            for profile, label in enumerate(PROFILES):
                pcm, onset, duration = augment(raw, rate, voice, item.pair, profile)
                pcm_hash.update(pcm.astype("<f4", copy=False))
                x[len(tracks)] = frontend(pcm)
                tracks.append(Track(voice, i, item.role, label, onset, duration))
        del tts
        print("síntesis", voice + 1, len(VOICES), len(tracks), flush=True)
    return x, tracks, pcm_hash.hexdigest()


def folds(tracks):
    """Disjoint speaker folds, retaining all augmentations of an utterance together."""
    voices = sorted({row.voice for row in tracks})
    require(voices == list(range(len(VOICES))), "missing_speaker")
    for voice in voices:
        fit = [i for i, row in enumerate(tracks) if row.voice != voice]
        test = [i for i, row in enumerate(tracks) if row.voice == voice]
        yield fit, test


def windows(x):
    """Return a view [track, end - 12, 12, 96] without copying overlapping windows."""
    import numpy as np

    require(
        x.ndim == 3 and x.shape[1:] == (STEPS, WIDTH) and np.isfinite(x).all(),
        "bad_vectors",
    )
    return np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=1).swapaxes(2, 3)


def examples(track, scores=None):
    """Select causal end frames. Ambiguous positive transitions have no label."""
    initial = track.role == "initial"
    valid = []
    for end in range(WINDOW, STEPS + 1):
        elapsed = (end * FRAME - track.onset) / HZ
        if initial and 0.56 * track.rate <= elapsed <= 1.04 * track.rate:
            valid.append(end - WINDOW)
        elif (not initial or elapsed <= 0.16 or elapsed >= 1.75 * track.rate) and (
            end + track.item // 2
        ) % 3 == 0:
            yield end - WINDOW, False, 1.0
    if initial:
        require(len(valid) >= 3, "invalid_positive_support")
        if scores is None:
            for frame in valid:
                yield frame, True, 1.0
        else:
            best = max(valid, key=scores.__getitem__)
            for frame in range(best - 1, best + 2):
                yield frame, True, 2.0
    elif scores is not None:
        # Make the most confusing causal occurrence costly while retaining
        # negative prefixes, tails and background from the first pass.
        worst = max(range(len(scores)), key=scores.__getitem__)
        yield worst, False, 2.5


def predict(view, head):
    import numpy as np

    w, b = head
    return np.einsum("ntij,ij->nt", view, w.reshape(WINDOW, WIDTH)) + b


def logistic(view, tracks, scores):
    """Fit normalization and coefficients on this fold's examples only."""
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rows = [
        (i, step, y, weight)
        for i, track in enumerate(tracks)
        for step, y, weight in examples(track, None if scores is None else scores[i])
    ]
    i, step, labels, weights = zip(*rows, strict=True)
    matrix = view[np.asarray(i), np.asarray(step)].reshape(len(rows), -1)
    scale = StandardScaler(copy=False)
    matrix = scale.fit_transform(matrix)
    # Keep the penalty per unit of sample weight constant across fold sizes.
    model = LogisticRegression(
        alpha=0.015 * sum(weights),
        solver="lbfgs",
        max_iter=700,
        tol=1e-5,
        random_state=SEED,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(matrix, np.asarray(labels), sample_weight=np.asarray(weights))
    w = model.coef_[0] / scale.scale_
    b = float(model.intercept_[0] - w @ scale.mean_)
    require(np.isfinite(w).all() and math.isfinite(b), "fit_nonfinite")
    return (w, b), {
        "examples": len(rows),
        "positive_frames": sum(labels),
        "iterations": int(model.n_iter_.max()),
    }


def estimate(vectors, tracks):
    view = windows(vectors)
    coarse, first = logistic(view, tracks, None)
    refined, second = logistic(view, tracks, predict(view, coarse))
    return tuple((a + b) / 2 for a, b in zip(coarse, refined, strict=True)), [
        first,
        second,
    ]


def cutoff(tracks, peaks):
    """Largest raw logit compatible with the preregistered empirical recall floors."""
    require(
        len(tracks) == len(peaks) and all(math.isfinite(p) for p in peaks), "bad_peaks"
    )

    def limit(voice, pct):
        scores = sorted(
            float(peak)
            for t, peak in zip(tracks, peaks, strict=True)
            if t.role == "initial" and (voice is None or t.voice == voice)
        )
        require(scores, "missing_calibration_positives")
        return scores[len(scores) * (100 - pct) // 100]

    return min(limit(None, 97), *(limit(i, 94) for i in range(len(VOICES))))


def calibrate(vectors, tracks):
    import numpy as np

    require(len(vectors) == len(tracks), "tracks_misaligned")
    peaks = np.full(len(tracks), np.nan)
    fits = []
    for train, test in folds(tracks):
        head, summary = estimate(vectors[train], [tracks[i] for i in train])
        peaks[test] = predict(windows(vectors[test]), head).max(axis=1)
        fits.append(
            {
                "held_out": tracks[test[0]].voice,
                "training_tracks": len(train),
                "passes": summary,
            }
        )
    cut = cutoff(tracks, peaks)
    for fit in fits:
        rates = {}
        for role in sorted({t.role for t in tracks}):
            selected = [
                i
                for i, t in enumerate(tracks)
                if t.voice == fit["held_out"] and t.role == role
            ]
            rates[role] = measure.rate(int(sum(peaks[selected] >= cut)), len(selected))
        fit["calibration_crossings"] = rates
    (w, b), final = estimate(vectors, tracks)
    shift = math.log(GATE / (1 - GATE)) - cut
    return (w, b + shift), {
        "folds": fits,
        "final_passes": final,
        "held_out_logit_cut": cut,
        "intercept_shift": shift,
        "calibration_tracks": len(peaks),
    }

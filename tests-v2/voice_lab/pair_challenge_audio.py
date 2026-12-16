"""QC1 synthetic PCM assembly, without capture, recognition or device access."""

from __future__ import annotations

import hashlib
import io
import json
import wave

import numpy as np

import corpus
import pair_challenge_plan as plan
from experiment import require

FRAME_BYTES = 2 * corpus.FRAME
BLANK = bytes(FRAME_BYTES)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def synthesize(paths):
    """Load only one pinned CPU voice at a time and reuse each entire segment."""
    from piper_tts import PiperVoice, SynthesisConfig
    from piper_tts.config import PiperConfig

    from wake_contrast import session

    needed = {key for t in plan.grid() for key in t.pieces() if key[1]}
    inventory = {}
    for v, (name, speaker, rate) in enumerate(plan.VOICES):
        config = PiperConfig.from_dict(
            json.loads(paths[name + ".onnx.json"].read_bytes())
        )
        engine = PiperVoice(session=session(paths[name + ".onnx"]), config=config)
        options = SynthesisConfig(
            speaker_id=speaker, length_scale=rate, noise_scale=0, noise_w_scale=0
        )
        for index, text in sorted(needed):
            if index == v:
                inventory[v, text] = corpus.render(engine, text, options)
        del engine
    return inventory


def _segment(pcm, far):
    x = np.asarray(pcm, dtype=np.float64)
    require(x.ndim == 1 and 640 <= len(x) <= 8 * corpus.HZ, "piece_size")
    require(np.isfinite(x).all(), "invalid_synthesis")
    peak = np.max(np.abs(x))
    require(0.002 < peak < 4, "invalid_synthesis")
    target = 0.016 if far else 0.055
    return x * min(target / np.sqrt(np.mean(x**2)), 0.50 / peak)


def _background(trial, n):
    # Equal length and a single draw for both members. The shorter member
    # must not cause a different random process or a different normalizer.
    rng = np.random.Generator(np.random.PCG64(trial.seed))
    noise = np.convolve(rng.standard_normal(n), 0.82 ** np.arange(32))[:n]
    return noise * ((0.0017 if trial.profile else 0.00055) / np.std(noise))


def _wav(raw):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, corpus.HZ, 0, "NONE", "not compressed"))
        out.writeframes(raw)
    return buf.getvalue()


def assemble(trial, inventory):
    far = bool(trial.profile)
    pieces = [
        _segment(inventory[key], far) if key[1] else None for key in trial.pieces()
    ]
    lengths = tuple(len(x) if x is not None else 0 for x in pieces)
    spans = plan.layout(trial, lengths)
    noise = _background(trial, spans.samples)
    waves = []
    for role, change in enumerate(spans.contrasts):
        direct = np.zeros_like(noise)
        direct[slice(*spans.shared)] = pieces[0]
        if change:
            direct[slice(*change)] = pieces[role + 1]
        mixed = direct + noise
        if far:
            for ms, factor in ((27, 0.31), (58, -0.18), (110, 0.10)):
                delay = ms * (corpus.HZ // 1000)
                mixed[delay:] += factor * direct[:-delay]
        quantized = np.rint(mixed * 32768)
        require(np.max(np.abs(quantized)) < 32767, "clipped")
        waves.append(_wav(quantized.astype("<i2").tobytes()))
    return spans, waves


def _pcm(wav, samples):
    raw = wav[44:]
    require(len(raw) == samples * 2 and wav == _wav(raw), "invalid_wave")
    pcm = np.frombuffer(raw, dtype="<i2")
    require(pcm.min() > -32767 and pcm.max() < 32767, "clipped")
    frames = [raw[i : i + FRAME_BYTES] for i in range(0, len(raw), FRAME_BYTES)]
    require(len(set(frames) - {BLANK}) == len(frames), "blank_or_repeated_frame")
    return raw


def labels(trial, spans, waves):
    """Check on final S16, including the full union of changed speech and echoes."""
    first, second = (_pcm(wav, spans.samples) for wav in waves)
    intervals = [zone for zone in spans.contrasts if zone]
    start = 2 * min(z[0] for z in intervals)
    end = 2 * max(z[1] for z in intervals)
    tail = end + (2 * 110 * (corpus.HZ // 1000) if trial.profile else 0)
    require(first[start:end] != second[start:end], "missing_contrast")
    require(
        first[:start] == second[:start] and first[tail:] == second[tail:],
        "changed_ambience",
    )
    body = slice(2 * spans.shared[0], 2 * spans.shared[1])
    require(first[body] == second[body], "changed_shared_pcm")
    shared_hash = digest(first[body])
    return [
        plan.label(trial, role, spans, digest(wav), shared_hash)
        for role, wav in enumerate(waves)
    ]

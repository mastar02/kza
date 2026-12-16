"""OF8-P. Observe the graph, leave Piper and the original render unchanged."""

from __future__ import annotations

import io
import math
from types import SimpleNamespace

import numpy as np

import corpus
from experiment import require
from hybrid_run import sha
from voice_synthesis import _Probe

CONDITIONS = ("original", "body", "split240", "period")
GAP = 240 * 16
NAME = "Nexa"


def alternatives(sentence):
    body = sentence.removeprefix(NAME + ", ")
    period = NAME + ". " + body if body != sentence else sentence
    return dict(original=sentence, body=body, split240=sentence, period=period)


def parts(sentences):
    texts = [*sentences, NAME]
    for sentence in sentences:
        views = alternatives(sentence)
        texts.extend((views["body"], views["period"]))
    return tuple(dict.fromkeys(texts))


def _chunk(chunk, call, cfg):
    submitted, scales, speaker, native = call
    a = chunk.audio_float_array
    require(
        a.ndim == 1
        and a.size > 0
        and np.isfinite(a).all()
        and chunk.sample_rate == cfg.sample_rate
        and chunk.sample_channels == 1
        and chunk.sample_width == 2,
        "of8_chunk",
    )
    phones = list(chunk.phonemes)
    ids = list(map(int, chunk.phoneme_ids))
    mapping = cfg.phoneme_id_map
    active = np.flatnonzero(np.abs(a) > 0.002)
    return dict(
        phonemes=phones,
        ids=ids,
        effective_ids=list(submitted),
        ids_agree=tuple(ids) == submitted,
        unmapped=[i for i, p in enumerate(phones) if p not in mapping],
        empty_mapping=[
            i for i, p in enumerate(phones) if p in mapping and not mapping[p]
        ],
        stress=[i for i, p in enumerate(phones) if p in ("ˈ", "ˌ")],
        pause=[i for i, p in enumerate(phones) if p in (",", ".", ";", ":", "!", "?")],
        spaces=[i for i, p in enumerate(phones) if p.isspace()],
        scales=list(scales),
        speaker_input=speaker,
        graph_samples=native,
        samples=len(a),
        active=[int(active[0]), int(active[-1] + 1)] if len(active) else None,
        pcm=sha(a.astype("<f4", copy=False)),
    )


def render(model, probe, options, text):
    # Use the actual chunks consumed by corpus.render. No second phonemization.
    probe.calls.clear()
    chunks = []

    def stream(value, syn_config):
        for chunk in model.synthesize(value, syn_config=syn_config):
            chunks.append(chunk)
            yield chunk

    wrapper = SimpleNamespace(config=model.config, synthesize=stream)
    speech = corpus.render(wrapper, text, options)
    require(
        speech.ndim == 1
        and speech.dtype == np.float32
        and np.isfinite(speech).all()
        and 0 < len(speech) <= 30 * corpus.HZ
        and chunks
        and len(chunks) == len(probe.calls),
        "of8_render",
    )
    seen = [
        _chunk(c, call, model.config)
        for c, call in zip(chunks, probe.calls, strict=True)
    ]
    at = np.flatnonzero(np.abs(speech) > 0.002)
    require(len(at), "of8_empty")
    return speech, dict(
        chunks=seen,
        samples=len(speech),
        active=[int(at[0]), int(at[-1] + 1)],
        pcm=sha(speech),
    )


def synthesize(model_path, recipe, texts):
    from piper_tts import PiperVoice, SynthesisConfig

    _, speaker, speed = recipe
    loaded = PiperVoice.load(model_path)
    require(loaded.session.get_providers() == ["CPUExecutionProvider"], "of8_provider")
    probe = _Probe(loaded.session)
    model = PiperVoice(session=probe, config=loaded.config)
    options = SynthesisConfig(
        speaker_id=speaker, length_scale=speed, noise_scale=0, noise_w_scale=0
    )
    require(
        options.normalize_audio is True
        and options.sentence_silence == 0
        and options.volume == 1,
        "of8_piper",
    )
    pcm, receipts = {}, {}
    for text in texts:
        pcm[text], receipts[text] = render(model, probe, options, text)
    return pcm, dict(hz=model.config.sample_rate, parts=receipts)


def wave_data(signal):
    import soundfile as sf

    output = io.BytesIO()
    sf.write(output, signal, corpus.HZ, format="WAV", subtype="PCM_16")
    return output.getvalue()


def count(end):
    return math.ceil((end + 66 * corpus.FRAME) / corpus.FRAME) * corpus.FRAME


def variants(pcm, text):
    views = alternatives(text)
    signals = {k: pcm[t] for k, t in views.items()}
    if text != views["body"]:
        signals["split240"] = np.concatenate(
            (pcm[NAME], np.zeros(GAP, dtype=np.float32), signals["body"])
        )
    return signals


def paired_mix(signals, case):
    """One gain and one coherent noise prefix, even when a control lasts longer."""
    from scipy.signal import lfilter

    seed = case["seed"]
    reference = signals["original"]
    orig, meta = corpus.mix(reference, None, seed, "near", 0)
    require(
        case["profile"] == "near" and {k: case[k] for k in meta} == meta,
        "of8_original_marks",
    )
    onset = meta["onset"]
    sizes = [count(onset + len(a)) for a in signals.values()]
    ref_len = meta["samples"]
    gain = min(
        0.055 / max(0.0001, np.sqrt(np.mean(reference**2))), 0.82 / abs(reference).max()
    )
    # corpus.mix normalizes the noise using the original duration. Do not
    # re-normalize when extending or shortening a different condition.
    z = lfilter([1], [1, -0.82], np.random.default_rng(seed).normal(size=max(sizes)))
    noise_gain = 0.00055 / np.std(z[:ref_len])
    noise = z * noise_gain
    require(np.isfinite(noise).all() and np.isfinite(gain) and gain > 0, "of8_noise")
    rendered, clipped = {}, {}
    for (arm, a), n in zip(signals.items(), sizes, strict=True):
        x = np.zeros(n, dtype=np.float32)
        x[onset : onset + len(a)] = a * gain
        x += noise[:n]
        x = np.clip(x, -1, 1)
        if arm == "original":
            require(x.tobytes() == orig.tobytes(), "of8_near_drift")
        clipped[arm] = int(np.count_nonzero(np.abs(x) >= 1))
        rendered[arm] = wave_data(x)
    return rendered, dict(
        seed=seed,
        gain=float(gain),
        noise_gain=float(noise_gain),
        noise_samples=max(sizes),
        noise_f64=sha(noise.astype("<f8", copy=False)),
        common_samples=min(sizes),
        common_f64=sha(noise[: min(sizes)].astype("<f8", copy=False)),
        clipped=clipped,
    )

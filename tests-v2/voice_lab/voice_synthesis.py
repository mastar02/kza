"""VQ2. Observe Piper and the unchanged EA2 rendering path on fixed synthetic parts."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from statistics import median, pstdev
from types import SimpleNamespace

import numpy as np

import boundary_bank as ea
import corpus
import experiment as exp
import voice_duration as vq
from experiment import require
from hybrid_run import encode
from wake_contrast import session

PLAN = "0ea539824d4de528cb6826c8df9eb06696824165f9ff4d053e823b0b954fd038"
PARTS = tuple(dict.fromkeys(text for row in ea.ITEMS for text in row[:2]))
BODIES = tuple(PARTS.index(row[1]) for row in ea.ITEMS[:6])
ARMS = (
    "historical",
    "unit",
    "short",
    "long",
    "latent",
    "duration_a",
    "duration_b",
    "duration_c",
)
SEEDS = (None, 20261216, 20261216, 20261216, 20261216, 20261216, 20261217, 20261218)


def _scales(index, raw, arm):
    """The ONNX order is latent noise, length and duration noise."""
    duration = {"historical": ea.fw.VOICES[index][2], "short": 0.8, "long": 1.2}.get(
        arm, 1.0
    )
    return (
        raw["inference"]["noise_scale"] if arm == "latent" else 0,
        duration,
        raw["inference"]["noise_w"] if arm.startswith("duration_") else 0,
    )


@dataclass(frozen=True, repr=False)
class _Observation:
    metrics: dict
    phonemes: tuple
    ids: tuple
    chunk_digest: bytes


class _Probe:
    """Forward exactly one call per request. Keep no graph waveforms."""

    def __init__(self, engine):
        self.engine = engine
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def run(self, *args, **kwargs):
        feed = args[1] if len(args) > 1 else kwargs["input_feed"]
        ids, lengths, scales = (feed[k] for k in ("input", "input_lengths", "scales"))
        require(
            ids.ndim == 2
            and ids.shape[0] == 1
            and ids.shape[1] > 0
            and ids.dtype == np.int64
            and lengths.shape == (1,)
            and lengths.dtype == np.int64
            and lengths[0] == ids.shape[1]
            and scales.shape == (3,)
            and np.isfinite(scales).all(),
            "vq2_inputs",
        )
        submitted = tuple(ids[0].tolist()), tuple(scales.tolist()), "sid" in feed
        result = self.engine.run(*args, **kwargs)
        x = result[0]
        require(
            x.ndim >= 1
            and x.size == x.shape[-1]
            and x.size > 0
            and np.isfinite(x).all(),
            "vq2_audio",
        )
        self.calls.append((*submitted, x.size))
        return result


def _stats(chunks, calls, hz, phoneme_map, rendered, direct):
    require(chunks and len(chunks) == len(calls), "vq2_chunks")
    phones = tuple(tuple(c.phonemes) for c in chunks)
    ids = tuple(call[0] for call in calls)
    native = sum(c[3] for c in calls)
    frames = 0
    between = tail = 0
    digest = hashlib.sha256()
    for i, chunk in enumerate(chunks):
        a = chunk.audio_float_array
        require(
            a.ndim == 1
            and a.size > 0
            and np.isfinite(a).all()
            and chunk.sample_rate == hz
            and chunk.sample_channels == 1
            and chunk.sample_width == 2,
            "vq2_chunk_format",
        )
        frames += len(a)
        digest.update(a.astype("<f4", copy=False).tobytes())
        left, right = ea.fw._edges(a)
        if i:
            between += tail + left
        tail = len(a) - right
    at_16k = (frames * 16000 + hz - 1) // hz
    info = vq._features((direct,))
    symbols = sum(map(len, ids))
    metrics = dict(
        chunks=len(chunks),
        phonemes=sum(map(len, phones)),
        unmapped=sum(p not in phoneme_map for seq in phones for p in seq),
        symbols=symbols,
        graph_ms=1000 * native / hz,
        graph_ms_symbol=1000 * native / hz / symbols,
        piper_ms=1000 * frames / hz,
        inter_chunk_ms=1000 * between / hz,
        resampled_ms=at_16k / 16,
        render_trim_ms=(at_16k - len(rendered)) / 16,
        boundary_trim_ms=(len(rendered) - len(direct)) / 16,
        direct_ms=len(direct) / 16,
        **{
            k: info[k]
            for k in (
                "active60_ms",
                "inside60_ms",
                "edge60_ms",
                "active48_ms",
                "inside48_ms",
                "edge48_ms",
            )
        },
    )
    require(at_16k >= len(rendered) >= len(direct) > 0, "vq2_trim")
    return _Observation(metrics, phones, ids, digest.digest())


def _speak(model, probe, cfg, index, text):
    # The original synthesizer supplies the actual chunks consumed by corpus.render.
    probe.calls.clear()
    chunks = []

    def stream(value, syn_config):
        for chunk in model.synthesize(value, syn_config=syn_config):
            chunks.append(chunk)
            yield chunk

    wrapper = SimpleNamespace(config=model.config, synthesize=stream)
    rendered = corpus.render(wrapper, text, cfg)
    direct = ea._part(lambda *_: rendered, index, text)
    result = _stats(
        chunks,
        probe.calls,
        model.config.sample_rate,
        model.config.phoneme_id_map,
        rendered,
        direct,
    )
    ids_differ = sum(
        tuple(c.phoneme_ids) != ids for c, ids in zip(chunks, result.ids, strict=True)
    )
    return result, rendered, ids_differ


def _med(values):
    return round(float(median(values)), 4)


def _summary(values):
    return {k: _med([v.metrics[k] for v in values]) for k in values[0].metrics}


def _compare(observed, reference):
    paired = list(zip(observed, reference, strict=True))
    return dict(
        n=len(paired),
        same_phones=sum(a.phonemes == b.phonemes for a, b in paired),
        same_ids=sum(a.ids == b.ids for a, b in paired),
        same_pcm=sum(a.chunk_digest == b.chunk_digest for a, b in paired),
        same_duration=sum(
            a.metrics["graph_ms"] == b.metrics["graph_ms"] for a, b in paired
        ),
        median_ratio={
            k: _med([a.metrics[k] / b.metrics[k] for a, b in paired])
            for k in ("graph_ms", "graph_ms_symbol", "symbols", "direct_ms")
        },
        name_graph_ratio=round(
            observed[0].metrics["graph_ms"] / reference[0].metrics["graph_ms"], 4
        ),
    )


def _spread(results):
    groups = list(zip(*(results[name] for name in ARMS[-3:]), strict=True))
    durations = [[x.metrics["graph_ms"] for x in g] for g in groups]
    spans = [max(row) - min(row) for row in durations]
    return dict(
        n=len(groups),
        pcm_changed=sum(len({x.chunk_digest for x in g}) > 1 for g in groups),
        duration_changed=sum(span > 0 for span in spans),
        span_median_ms=_med(spans),
        span_max_ms=round(max(spans), 4),
        std_median_ms=_med([pstdev(row) for row in durations]),
        name_span_ms=round(spans[0], 4),
    )


def _factory(paths):
    import onnxruntime as ort
    import scipy
    from piper_tts import PiperVoice, SynthesisConfig
    from piper_tts.config import PiperConfig

    ort.disable_telemetry_events()
    versions = dict(
        numpy=np.__version__,
        onnxruntime=ort.__version__,
        scipy=scipy.__version__,
        piper_sha256=corpus.digest(Path(inspect.getfile(PiperVoice))),
    )

    def open_model(index, raw, scales, seed):
        if seed is not None:
            ort.set_seed(seed)
        name, speaker, _ = ea.fw.VOICES[index]
        config = PiperConfig.from_dict(raw)
        probe = _Probe(session(paths[name + ".onnx"]))
        model = PiperVoice(session=probe, config=config)
        options = SynthesisConfig(
            speaker_id=speaker,
            noise_scale=scales[0],
            length_scale=scales[1],
            noise_w_scale=scales[2],
        )
        return model, probe, options

    return open_model, versions


def _arm(factory, index, raw, name, seed, cache):
    scales = _scales(index, raw, name)
    model, probe, options = factory(index, raw, scales, seed)
    require(
        model.config.sample_rate == raw["audio"]["sample_rate"]
        and options.speaker_id == 0
        and options.sentence_silence == 0
        and options.normalize_audio is True
        and options.volume == 1,
        "vq2_settings",
    )
    results = []
    observed = set()
    sid = misses = different_ids = 0
    for text in PARTS:
        result, rendered, changed = _speak(model, probe, options, index, text)
        results.append(result)
        different_ids += changed
        for _, effective, present, _ in probe.calls:
            observed.add(effective)
            sid += present
            misses += not np.array_equal(
                effective, np.asarray(scales, dtype=np.float32)
            )
        if name == "historical":
            cache[index, text] = rendered.copy()
    return results, dict(
        n=len(results),
        seed=seed,
        requested=list(scales),
        effective=[list(s) for s in sorted(observed)],
        chunks=sum(r.metrics["chunks"] for r in results),
        sid_inputs=sid,
        scales_different=misses,
        ids_different=different_ids,
        changed_length=sum(
            r.metrics["graph_ms"] != r.metrics["piper_ms"] for r in results
        ),
        with_boundaries=sum(r.metrics["chunks"] > 1 for r in results),
        inter_chunk_total_ms=round(
            sum(r.metrics["inter_chunk_ms"] for r in results), 4
        ),
        inter_chunk_max_ms=round(max(r.metrics["inter_chunk_ms"] for r in results), 4),
        unmapped_total=sum(r.metrics["unmapped"] for r in results),
        median=_summary(results),
        name=_summary(results[:1]),
        bodies=_summary([results[i] for i in BODIES]),
    )


def _profile(raw):
    return dict(
        native_hz=raw["audio"]["sample_rate"],
        speakers=raw["num_speakers"],
        symbols=raw["num_symbols"],
        espeak_es=raw["espeak"]["voice"] == "es",
        explicit_phoneme_type="phoneme_type" in raw,
        defaults={
            k: raw["inference"][k] for k in ("length_scale", "noise_scale", "noise_w")
        },
    )


def _historical(cache):
    digest = hashlib.sha256()
    for row, _ in ea.waves(lambda index, text, scale: cache[index, text]):
        digest.update(encode(row))
    return digest.hexdigest()


def run(root):
    require(root == exp.outside(root) and root.is_dir(), "vq2_root")
    require(
        corpus.digest(exp.LAB / "VOICE_SYNTHESIS.md") == PLAN
        and len(PARTS) == 15
        and len(BODIES) == 6
        and PARTS[0] == "Nexa",
        "vq2_protocol",
    )
    state = ea._inputs(root)
    paths = state[0]
    factory, versions = _factory(paths)
    records = [{} for _ in ea.fw.VOICES]
    voices = {}
    cache = {}
    for arm, seed in zip(ARMS, SEEDS, strict=True):
        for v, (name, _, _) in enumerate(ea.fw.VOICES):
            raw = json.loads(paths[name + ".onnx.json"].read_bytes())
            if arm == "historical":
                voices[str(v)] = dict(profile=_profile(raw), arms={})
            rows, stats = _arm(factory, v, raw, arm, seed, cache)
            records[v][arm] = rows
            voices[str(v)]["arms"][arm] = stats
    for v, values in enumerate(records):
        report = voices[str(v)]
        report["duration_seeds"] = _spread(values)
        for arm, items in values.items():
            summary = report["arms"][arm]
            summary["vs_unit"] = _compare(items, values["unit"])
            if v:
                summary["voice0_vs_this"] = _compare(records[0][arm], items)
    historical = _historical(cache)
    require(len(cache) == 60 and state == ea._inputs(root), "vq2_drift")
    return dict(
        schema="nexa-synthetic-voice-synthesis-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        uses_asr=False,
        protocol=PLAN,
        source=corpus.digest(Path(__file__)),
        git=state[3]["git"],
        versions=versions,
        renders=sum(len(arm) for voice in records for arm in voice.values()),
        ea2_sha256=historical,
        ea2_match=historical == vq.PINS["ea2"],
        voices=voices,
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        with (
            open(os.devnull, "w", encoding="utf8") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            data = encode(run(args.root))
        print(data.decode().rstrip())
    except Exception:
        print("vq2_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

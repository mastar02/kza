"""WN3-A. In-memory duration taps, exclusively on the sealed synthetic WN2 bank."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import redirect_stdout
from importlib.metadata import version
from itertools import groupby
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import experiment as exp
import followup_duration as duration
import followup_phones_signal as signal
from experiment import Invalid, require
from hybrid_run import encode, sha
import polarity_corpus as vp
import wake_alignment_map as mapping
import wake_sequence_fit as fit
import wake_sequence_pairs as pairs
import whisper_contrast_text as text

PLAN = "7d52b8456c5f1b967549bd2d3b62090ad50fcf9e85d1498b1043ee8db0ec9e2f"
ROLES = text.ROLES + pairs.ROLES
PILOT = 4
Span = tuple[int, int, int]


def _instrument(path, pin):
    """Reuse OF9's unique duration node, with the single-threaded WLA2 options."""
    import onnx
    import onnxruntime as ort

    data = duration.read(path, 512 << 20)
    require(sha(data) == pin, "wn3a_voice")
    model = onnx.load_model_from_string(data)
    del data
    tap = duration._tap(model.graph)
    model.graph.output.append(
        onnx.helper.make_tensor_value_info(tap, onnx.TensorProto.FLOAT, [1, 1, None])
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.log_severity_level = 4
    opts.enable_profiling = False
    session = ort.InferenceSession(
        model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    require(session.get_providers() == ["CPUExecutionProvider"], "wn3a_cpu")
    return session


class _Observed:
    def __init__(self, original, extra):
        self.original = original
        self.extra = extra
        self.rows = []

    def __getattr__(self, name):
        return getattr(self.original, name)

    def run(self, *args, **kwargs):
        feed = args[1] if len(args) > 1 else kwargs["input_feed"]
        original = self.original.run(*args, **kwargs)
        measured, counts = self.extra.run(None, feed)
        try:
            row = duration._frames(
                counts, original[0], measured, feed["input"].shape[1]
            )
        except Invalid as e:
            cause = e.args[0]
            if cause not in ("of9_changed_audio", "of9_duration", "of9_extent"):
                raise
            row = cause
        self.rows.append(row)
        # The tapped output never enters the synthetic mixing path.
        return original


def _voice(paths, index):
    from piper_tts import PiperVoice, SynthesisConfig
    from piper_tts.config import PiperConfig

    name, speaker, speed = text.VOICES[index]
    cfg_path = paths[name + ".onnx.json"]
    config = PiperConfig.from_dict(json.loads(cfg_path.read_bytes()))
    path = paths[name + ".onnx"]
    observed = _Observed(
        vp.contrast.session(path),
        _instrument(path, vp.name_controls.voice_hashes()[name + ".onnx"]),
    )
    probe = signal._Probe(observed)
    engine = PiperVoice(session=probe, config=config)
    options = SynthesisConfig(
        speaker_id=speaker,
        length_scale=speed,
        noise_scale=0,
        noise_w_scale=0,
    )
    require(
        options.normalize_audio is True
        and options.sentence_silence == 0
        and options.volume == 1,
        "wn3a_options",
    )
    return _Voice(engine, probe, observed, options)


def _trim(native, hz, speech):
    """Locate the original crop without a substring search or duration scaling."""
    from scipy.signal import resample_poly

    divisor = math.gcd(hz, vp.HZ)
    whole = resample_poly(np.concatenate(native), vp.HZ // divisor, hz // divisor)
    active = np.flatnonzero(np.abs(whole) > 0.002)
    require(len(active) > 0, "wn3a_silent")
    first = max(0, int(active[0]) - 480)
    retained = whole[first : int(active[-1]) + 481]
    require(
        retained.dtype == speech.dtype == np.float32
        and retained.shape == speech.shape
        and retained.tobytes() == speech.tobytes(),
        "wn3a_trim",
    )
    return first


class _Voice:
    def __init__(self, engine, probe, observed, options):
        self.engine = engine
        self.probe = probe
        self.observed = observed
        self.options = options

    def render(self, phrase):
        self.observed.rows.clear()
        native = []

        def stream(value, syn_config):
            for chunk in self.engine.synthesize(value, syn_config=syn_config):
                native.append(chunk.audio_float_array)
                yield chunk

        cfg = self.engine.config
        # Use the exact chunks already consumed by corpus.render, including
        # normalization and the actual phoneme IDs seen on the ORT boundary.
        wrapper = SimpleNamespace(config=cfg, synthesize=stream)
        pcm, meta = signal.render(wrapper, self.probe, self.options, phrase)
        trim = _trim(native, cfg.sample_rate, pcm)
        try:
            for row in self.observed.rows:
                if type(row) is str:
                    raise mapping.Unaligned(row)
            part = mapping.part(
                phrase,
                meta["chunks"],
                self.observed.rows,
                cfg.phoneme_id_map,
                cfg.sample_rate,
                trim,
                len(pcm),
            )
        except mapping.Unaligned as failure:
            part = mapping.Part(len(pcm), (), failure.args[0])
        return pcm, part

    def line(self, e):
        parts = []

        def record(phrase):
            pcm, info = self.render(phrase)
            parts.append(info)
            return pcm

        spoken = vp.speech(e.line, e.pause_ms, record)
        try:
            spans = mapping.spans(e, parts, len(spoken) + 2 * vp.MARGIN)
        except mapping.Unaligned as failure:
            return spoken, None, failure.args[0]
        return spoken, spans, None


def _key(entry):
    _, (e, _) = entry
    return (
        int(e.line.role in pairs.ROLES),
        e.voice,
        e.line.group,
        ROLES.index(e.line.role),
        text.PROFILES.index(e.profile),
    )


def _totals(rows):
    causes = Counter(cause for _, _, cause in rows if cause is not None)
    return dict(
        count=len(rows),
        pcm_equal=len(rows),
        aligned=len(rows) - sum(causes.values()),
        causes=dict(sorted(causes.items())),
    )


def _evaluate(bank, paths, groups, progress):
    """Restore the original per-voice synthesis order, then undo that permutation."""
    selected = [r for r in enumerate(bank) if r[1][0].line.group < groups]
    require(len(selected) == groups * 54, "wn3a_count")
    ordered = sorted(selected, key=_key)
    entries = {}
    for (source, v), items in groupby(ordered, key=lambda r: _key(r)[:2]):
        if progress:
            print("WN3A", source, v, file=sys.stderr, flush=True)
        voice = _voice(paths, v)
        for _, matched in groupby(items, key=lambda r: _key(r)[:4]):
            profiles = list(matched)
            near = profiles[0][1][0]
            require(
                tuple(e.profile for _, (e, _) in profiles) == text.PROFILES
                and all(
                    e.pause_ms == near.pause_ms and e.line == near.line
                    for _, (e, _) in profiles
                ),
                "wn3a_profiles",
            )
            spoken, spans, cause = voice.line(near)
            for index, (example, raw) in profiles:
                require(vp.mix(example, spoken) == raw, "wn3a_pcm")
                if spans is not None:
                    require(
                        tuple(s[0] for s in spans) == mapping.decode.labels(example)
                        and spans[-1][2] <= len(raw) // 2 - vp.MARGIN,
                        "wn3a_spans",
                    )
                entries[index] = (None if spans is None else list(spans), cause)
        del voice

    observations = [(i, e, entries[i][1]) for i, (e, _) in selected]
    by_role, by_voice = defaultdict(list), defaultdict(list)
    for row in observations:
        by_role[row[1].line.role].append(row)
        by_voice[str(row[1].voice)].append(row)
    spans = [entries[i][0] for i, _, _ in observations]
    evidence = [
        (i, e.key, sha(raw), entries[i][0], entries[i][1]) for i, (e, raw) in selected
    ]
    report = dict(
        **_totals(observations),
        by_role={key: _totals(rows) for key, rows in by_role.items()},
        by_voice={key: _totals(rows) for key, rows in by_voice.items()},
        unaligned=[
            dict(index=i, role=e.line.role, voice=e.voice, cause=cause)
            for i, e, cause in observations
            if cause is not None
        ],
        evidence_sha256=sha(encode(evidence)),
    )
    return spans, report


def _run(root: Path, *, pilot: bool, progress: bool):
    require(
        exp.digest(exp.LAB / "WAKE_ALIGNMENT.md") == PLAN
        and vp.MARGIN == 3840
        and vp.HZ == 16000
        and duration.STEP == 256,
        "wn3a_plan",
    )
    with pairs.base._offline(), redirect_stdout(None):
        import onnxruntime as ort

        ort.disable_telemetry_events()
        producer = vp.producer()
        vp.check_producer(producer)
        bank = fit.bank(root)
        raw = pairs.stage.locked(
            root / pairs.base.OUTPUTS[0] / pairs.base.REPORT, pairs.WLA2
        )
        baseline = pairs.stage.record(raw, "wn3a_history")["producer"]["versions"]
        require(producer["versions"] == baseline, "wn3a_versions")
        voices = root / "assets/voices"
        paths, stamps = pairs.base._assets(voices)
        spans, report = _evaluate(
            bank, paths, PILOT if pilot else len(text.DESTINATIONS), progress
        )
        require(
            (paths, stamps) == pairs.base._assets(voices)
            and producer == vp.producer()
            and exp.digest(exp.LAB / "WAKE_ALIGNMENT.md") == PLAN,
            "wn3a_drift",
        )
    report.update(
        schema="nexa-synthetic-wake-alignment-v1",
        training_only=True,
        production_authorized_by_report=False,
        pilot=pilot,
        protocol_sha256=PLAN,
        producer=producer,
        onnx=version("onnx"),
        wla2_sha256=pairs.WLA2,
        wn2_sha256=fit.PCM,
        voices=vp.name_controls.voice_hashes(),
    )
    return spans, report


def align(root: Path) -> tuple[list[list[Span] | None], dict]:
    """Full training bank order. None means an entire example was unalignable."""
    return _run(root, pilot=False, progress=False)


def main():
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    try:
        _, report = _run(args.root, pilot=args.pilot, progress=True)
        sys.stdout.buffer.write(encode(report))
    except Invalid as e:
        reason = e.args[0] if len(e.args) == 1 else None
        trusted = {
            "wn3a_voice",
            "wn3a_cpu",
            "wn3a_options",
            "wn3a_silent",
            "wn3a_trim",
            "wn3a_count",
            "wn3a_profiles",
            "wn3a_pcm",
            "wn3a_spans",
            "wn3a_plan",
            "wn3a_history",
            "wn3a_versions",
            "wn3a_drift",
            "wn2_invalid",
            "of9_topology",
            "dirty_checkout",
            "unexpected_producer",
            "wrong_voice",
            "wn2_rows",
            "wla2_changed",
            "wla2_producer",
            "wn2_changed",
            "wn2_reports",
        }
        print(
            "WN3A",
            reason if type(reason) is str and reason in trusted else "invalid",
            file=sys.stderr,
        )
        return 1
    except (Exception, SystemExit) as e:
        print("WN3A", type(e).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

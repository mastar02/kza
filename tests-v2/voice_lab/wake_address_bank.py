"""WN4-V. Generate two private synthetic replicas or verify a held pair offline."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path
import re
import signal
import sys

import corpus
import experiment as exp
import fresh_bank as hf2
import fresh_wake as fw
import polarity_corpus as vp
import profile_stage as stage
import wake_address_bank_signal as acoustic
import whisper_contrast_bank as wla
from experiment import Invalid, require
from hybrid_run import encode, sha

Case = acoustic.Case
ORDER = "4fb3fdcbc8a84c51a59c3db832e0aada916fe2a59d3934a4b78455b066843ee0"
OUTPUTS = ("wn4-held1", "wn4-held2")
MANIFEST = "manifest.json"
MODULES = (
    "wake_address_bank",
    "wake_address_bank_signal",
    "fresh_bank",
    "fresh_wake",
    "corpus",
    "off_contrast_bank",
    "wake_contrast",
    "polarity_corpus",
    "whisper_contrast_bank",
    "whisper_contrast_text",
    "wake_sequence_pairs",
    "addressed_bank",
    "measure",
    "hybrid_run",
    "experiment",
    "profile_stage",
    "phase_repeat_inputs",
    "boundary_audit",
    "speaker_reads",
)
INVENTORY = dict(
    texts=48,
    normalized_sha256="8bcf2904446786b1ca34f2293e5d2b066cbd8b842df5c242909a155dea91682d",
    excluded=763,
    excluded_sha256="403e8176f6f5be1f28afb5b2dbb24c5194f236a3c7484d4f90ada201af95772f",
)


def _source():
    paths = {name + ".py": exp.LAB / (name + ".py") for name in MODULES}
    require(
        all(p.resolve() == p and p.is_file() for p in paths.values()), "wn4_runners"
    )
    return dict(
        plan_sha256=acoustic.PLAN,
        hf2_recipe=hf2.RECIPE,
        runners={name: exp.digest(path) for name, path in paths.items()},
    )


def _voices():
    require(
        len(fw.VOICES) == 4
        and tuple(v[0] for v in fw.VOICES) == tuple(hf2.CONFIG)
        and sha(encode(fw.recipe()).rstrip(b"\n")) == hf2.RECIPE,
        "wn4_voices",
    )
    return {
        **{name + ".onnx": corpus.VOICE_HASHES[name] for name in hf2.CONFIG},
        **{name + ".onnx.json": pin for name, pin in hf2.CONFIG.items()},
    }


def _inputs():
    prompts, inventory = acoustic.grid()
    require(inventory == INVENTORY, "wn4_checks")
    return prompts, dict(
        schema="nexa-wn4-held-address-v1",
        synthetic_only=True,
        training_allowed=False,
        physical_actions_measured=False,
        independent_validation=False,
        order_sha256=ORDER,
        production_authorized_by_report=False,
        source=_source(),
        speakers=fw.VOICES,
        voices=_voices(),
        inventory=inventory,
        signal=dict(
            encoding="S16LE",
            channels=1,
            hz=acoustic.HZ,
            samples=acoustic.SAMPLES,
            frame=acoustic.FRAME,
        ),
        synthesis=dict(
            provider="CPUExecutionProvider",
            intra=1,
            inter=1,
            noise_scale=0,
            noise_w_scale=0,
            calls=288,
        ),
    )


def _one_voice(folder, paths, prompts, v):
    spec = fw.VOICES[v]
    engine = vp.contrast.voice(paths, spec)

    def synth(index, text, scale):
        require(index == v and scale == spec[2], "wn4_speaker")
        return engine(text)

    for c in prompts:
        if c.v == v:
            stage.publish(folder / (c.key + ".s16le"), acoustic.dry(c, synth))


def _synthesize(folder, paths, prompts):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    for v in range(4):
        # One model at a time, deterministic order within each voice.
        _one_voice(folder, paths, prompts, v)


def _files(folders, prompts, sealed):
    expected = {c.key + ".s16le" for c in prompts}
    if sealed:
        expected.add(MANIFEST)
    paths = {}
    for i, folder in enumerate(folders):
        stage.private(folder, folder=True)
        vp.check_tree(folder, expected)
        paths[i] = folder
        for name in expected:
            path = folder / name
            stage.private(path)
            paths[i, name] = path
    return exp.stamps(paths)


def _rebuild(inputs, folders, meta, *, collect):
    prompts, header = inputs
    originals, rows, clips = [], [], []
    for c in prompts:
        name = c.key + ".s16le"
        raw = stage.read(folders[0] / name, 2 * acoustic.HIGH)
        require(
            all(stage.read(f / name, 2 * acoustic.HIGH) == raw for f in folders[1:]),
            "wn4_replica_pcm",
        )
        originals.append(
            dict(
                key=c.key,
                samples=len(raw) // 2,
                pcm_sha256=sha(raw),
                start=c.start,
                pause_ms=c.pause,
            )
        )
        for p in range(2):
            case, pcm = acoustic.signal(c, raw, p)
            require(len(pcm) == 2 * acoustic.SAMPLES, "wn4_pcm")
            rows.append(dict(**asdict(case), dry=c.key, pcm_sha256=sha(pcm)))
            if collect:
                clips.append((case, pcm))
    rows.sort(key=lambda row: row["key"])
    require(sha(encode([row["key"] for row in rows])) == ORDER, "wn4_order")
    require(
        len(originals) == len({r["pcm_sha256"] for r in originals}) == 192
        and len(rows)
        == len({r["key"] for r in rows})
        == len({r["pcm_sha256"] for r in rows})
        == 384,
        "wn4_duplicate",
    )
    manifest = encode(dict(header, producer=meta, originals=originals, waves=rows))
    return manifest, tuple(sorted(clips, key=lambda t: t[0].key))


def _read(inputs, folders, pin, producer, *, collect):
    before = _files(folders, inputs[0], True)
    raw = stage.locked(folders[0] / MANIFEST, pin)
    require(
        all(stage.locked(f / MANIFEST, pin) == raw for f in folders[1:]), "wn4_reports"
    )
    document = stage.record(raw, "wn4_manifest")
    meta = document["producer"]
    vp.check_producer(meta)
    require(meta["git"] == producer, "wn4_producer")
    originals, waves = document["originals"], document["waves"]
    require(
        type(originals) is list
        and len(originals) == 192
        and type(waves) is list
        and len(waves) == 384
        and raw
        == encode(dict(inputs[1], producer=meta, originals=originals, waves=waves)),
        "wn4_header",
    )
    expected, clips = _rebuild(inputs, folders, meta, collect=collect)
    require(
        expected == raw
        and before == _files(folders, inputs[0], True)
        and inputs == _inputs(),
        "wn4_drift",
    )
    return clips


def verified(root: Path, pin: str, producer: str) -> tuple[tuple[Case, bytes], ...]:
    """Verify both full manifests, originals and final waves before yielding any data."""
    try:
        require(
            isinstance(root, Path)
            and type(pin) is str
            and re.fullmatch("[0-9a-f]{64}", pin)
            and type(producer) is str
            and re.fullmatch("[0-9a-f]{40}", producer),
            "wn4_pin",
        )
        base = stage.private(root, folder=True)
        clips = _read(
            _inputs(), tuple(root / n for n in OUTPUTS), pin, producer, collect=True
        )
        current = stage.private(root, folder=True)
        require(
            (base.st_dev, base.st_ino) == (current.st_dev, current.st_ino),
            "wn4_root",
        )
        return clips
    except (
        OSError,
        ValueError,
        TypeError,
        LookupError,
        AttributeError,
        ArithmeticError,
        RuntimeError,
    ):
        raise Invalid("wn4_invalid") from None


def run(root: Path, replica: int) -> str:
    require(
        isinstance(root, Path) and type(replica) is int and replica in (1, 2),
        "wn4_replica",
    )
    out = root / OUTPUTS[replica - 1]
    voices = root / "assets" / "voices"
    with stage.pending(root, out) as work, wla._offline():
        inputs = _inputs()
        meta = vp.producer()
        vp.check_producer(meta)
        assets = hf2.freeze_inputs(voices)
        paths, pins, _, origin = assets
        require(
            pins == inputs[1]["voices"] and origin["git"] == meta["git"], "wn4_models"
        )
        with redirect_stdout(None), redirect_stderr(None):
            _synthesize(work, paths, inputs[0])
        before = _files((work,), inputs[0], False)
        raw, _ = _rebuild(inputs, (work,), meta, collect=False)
        require(before == _files((work,), inputs[0], False), "wn4_generation")
        pin = sha(raw)
        stage.publish(work / MANIFEST, raw)
        _read(inputs, (work,), pin, meta["git"], collect=False)
        require(
            assets == hf2.freeze_inputs(voices) and meta == vp.producer(), "wn4_changed"
        )
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--replica", type=int, choices=(1, 2))
    action.add_argument("--verify")
    parser.add_argument("--producer")
    args = parser.parse_args(argv)
    try:
        if args.replica is not None:
            require(args.producer is None, "wn4_arguments")
            pin = run(args.root, args.replica)
        else:
            verified(args.root, args.verify, args.producer)
            pin = args.verify
    except (Exception, KeyboardInterrupt, SystemExit):
        print("wn4_invalid", file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())

"""Freeze HF2 from pinned, local Piper models, with no detector in the loop."""

from __future__ import annotations

import inspect
import io
import json
import os
import sys
import tempfile
import wave
from importlib.metadata import version
from pathlib import Path

import corpus
import experiment as exp
import fresh_wake as fw
from experiment import Invalid, require
from hybrid_run import encode, sha

CONFIG = {
    "es_ES-mls_9972-low": "32234a0701c480bb6ba62d4f05d0c03a95369f2133aa655370db1c00b2193340",
    "es_ES-mls_10246-low": "a865944d7f6972af347263b0b8152466dabba3b78b8fe5a6985f7d3b19fd06a1",
    "es_ES-carlfm-x_low": "d9bdfa9ff01eb2bc9e62e7d2593939d1e4c4d8eb7cf75f972731539d12399966",
    "es_ES-davefx-medium": "7d82d069eccca0f87963bd23c33166fe1ef6d24a6b231543931bfe692397f256",
}
RECIPE = "e31da81800bdbe435ee3e6ca7d66b1069482296f469e2fb1936a2724e70fb7fd"
PROTOCOL = "ce1a340e4fc3433e974aa9a82af90c4c94acb3c26f2829e18cdb917d3e8a7439"


def publish(path, raw):
    """Only a complete, private, new output may appear under the final name."""
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        require(f.write(raw) == len(raw), "hf2_partial")
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def freeze_inputs(voices):
    require(voices == exp.outside(voices) and voices.is_dir(), "hf2_voice_location")
    require(
        tuple(CONFIG) == tuple(v[0] for v in fw.VOICES)
        and sha(encode(fw.recipe()).rstrip(b"\n")) == RECIPE,
        "hf2_voice_recipe",
    )
    hashes = {
        **{n + ".onnx": corpus.VOICE_HASHES[n] for n in CONFIG},
        **{n + ".onnx.json": s for n, s in CONFIG.items()},
    }
    paths = {key: voices / key for key in hashes}
    require(
        all(
            p.resolve() == p and p.is_file() and corpus.digest(p) == hashes[k]
            for k, p in paths.items()
        ),
        "hf2_voice_files",
    )
    source = exp.source()
    source["hf2"] = {
        n: corpus.digest(exp.LAB / n)
        for n in (
            "fresh_bank.py",
            "fresh_wake.py",
            "FRESH_WAKE.md",
            "wake_contrast.py",
            "hybrid_run.py",
            "corpus.py",
        )
    }
    require(source["hf2"]["FRESH_WAKE.md"] == PROTOCOL, "hf2_preregistration")
    return paths, hashes, exp.stamps(paths), source


def to_wave(data):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setparams((1, 2, fw.HZ, 0, "NONE", "none"))
        out.writeframes(data)
    return buffer.getvalue()


def verify_signal(case, row, data):
    require(
        row["schema"] == fw.SCHEMA
        and row["id"] == case.key
        and row["item"] == case.item
        and row["voice"] == case.voice
        and row["profile"] == case.profile
        and row["group"] == case.group
        and row["intent"] == case.intent,
        "hf2_identity",
    )
    n = row["samples"]
    require(
        type(data) is bytes
        and type(n) is int
        and n % fw.FRAME == 0
        and len(data) == 2 * n
        and sha(data) == row["pcm_sha256"]
        and 32 * fw.FRAME
        <= row["onset"]
        < row["end"]
        <= row["mix_end"]
        <= n - 40 * fw.FRAME,
        "hf2_shape",
    )


def freeze(voices, out):
    import onnxruntime as ort
    from piper_tts import PiperVoice, SynthesisConfig
    from piper_tts.config import PiperConfig
    from wake_contrast import session

    ort.disable_telemetry_events()
    require(
        out == exp.outside(out) and out.parent.is_dir() and not out.exists(),
        "hf2_output",
    )
    state = freeze_inputs(voices)
    paths, pins, _, source = state
    models = [
        PiperVoice(
            session=session(paths[name + ".onnx"]),
            config=PiperConfig.from_dict(
                json.loads(paths[name + ".onnx.json"].read_bytes())
            ),
        )
        for name in CONFIG
    ]
    calls = 0

    def synth(voice, text, length_scale):
        nonlocal calls
        calls += 1
        config = SynthesisConfig(
            speaker_id=fw.VOICES[voice][1],
            length_scale=length_scale,
            noise_scale=0,
            noise_w_scale=0,
        )
        return corpus.render(models[voice], text, config)

    out.mkdir(mode=0o700)
    rows = {}
    for case in fw.grid():
        row, pcm = fw.render(case, synth)
        verify_signal(case, row, pcm)
        data = to_wave(pcm)
        path = out / (case.key + ".wav")
        publish(path, data)
        require(corpus.digest(path) == sha(data), "hf2_wav")
        rows[case.key] = {"metadata": row, "sha256": sha(data)}
    require(
        len(rows) == 512 and calls == 880 and state == freeze_inputs(voices),
        "hf2_inputs_changed",
    )
    runtime = {name: version(name) for name in ("numpy", "scipy")}
    runtime.update(
        onnxruntime=ort.__version__,
        piper=corpus.digest(Path(inspect.getfile(PiperVoice))),
        threads=1,
        noise_scale=0,
        noise_w_scale=0,
    )
    raw = encode(
        dict(
            schema="nexa-fresh-bank-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            source=source,
            recipe=fw.recipe(),
            models=pins,
            runtime=runtime,
            calls=calls,
            waves=rows,
        )
    )
    publish(out / "manifest.json", raw)
    return sha(raw)


def main(argv=None):
    parser = exp.Parser(description=__doc__)
    parser.add_argument("--voices", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        print(freeze(args.voices, args.output))
    except (Invalid, ValueError, OSError, EOFError, RuntimeError):
        print("hf2_freeze_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

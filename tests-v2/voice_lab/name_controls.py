"""Controles sintéticos de confusión de nombres y pérdida de contexto previo."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import signal
import time
import wave
from datetime import UTC, datetime
from pathlib import Path

import corpus
import experiment
import initial_ctc as ctc
import measure
from experiment import Invalid, require

SCHEMA = "nexa-ctc-controls-v1"
SPEAKERS = tuple(corpus.VOICES["tune"])
# rhasspy/piper-voices at 58a8b9408e89ae616f72cdef2df05ebce43aa58d
CONFIG = {
    "es_AR-daniela-high": "aedbf69647e1d754c62ecf8e0366ca5f16af3e768e3c6b5329af6eb6bde3852b",
    "es_MX-ald-medium": "94bd0137c7736b2b13ec5c04943e4a0a121b2793ad4bf20c64d625365839edc9",
    "es_ES-sharvard-medium": "c3d92a576c2fb5ac5120c9feeb6dd09e6577a564e20c75b91981ee1ceb441a90",
}
NAMES = (
    "Nexa",
    "Alexa",
    "Nexo",
    "Nexus",
    "Nexas",
    "Next",
    "Neza",
    "Anexa",
    "Nexia",
    "Neta",
)
ENDINGS = (
    "prendé la luz del living",
    "apagá la lámpara de la mesa",
    "¿qué hora es ahora?",
    "dejá la luz como está",
)
CONTEXT = (
    ("negation", "No"),
    ("negation", "No le dije"),
    ("negation", "Me pidió que no dijera"),
    ("quote", "En la tele se escuchó"),
    ("quote", "La frase del ejemplo es"),
    ("quote", "Mi vecina dijo"),
)
LEAD_VIEWS = ("whole", "pause", "partial", "removed")
PAUSES = (640, 1120, 1760, 2400)
PAD = 320
CUT = 120
TAIL = 160
BYTES_MS = 32
POSITIVE = "Nexa-whole"


def grid():
    for v in range(len(SPEAKERS)):
        for t in range(len(ENDINGS)):
            yield v, t, f"controls-{v}-{t}-"


def layout():
    for name in NAMES:
        for view in ("whole", "clipped_name"):
            yield f"{name}-{view}", name, view
    for i, (group, _) in enumerate(CONTEXT):
        for view in LEAD_VIEWS:
            yield f"lead-{i}-{view}", group, view


def clipped_name(pcm):
    require(len(pcm) > (PAD + CUT + 640) * BYTES_MS, "short_name")
    return pcm[: PAD * BYTES_MS] + pcm[(PAD + CUT) * BYTES_MS :]


def pause(v, t, i):
    return PAUSES[(v + t + i) % len(PAUSES)]


def partial_start(length, gap):
    speech = length - (gap + PAD) * BYTES_MS
    require(speech > 0 and speech % 2 == 0, "invalid_leading_speech")
    tail = min(TAIL * BYTES_MS, (speech // 4) * 2)
    return length - gap * BYTES_MS - tail


def pack(v, t, synth):
    """Construct the counterfactuals before evaluating any detector."""
    ending = ENDINGS[t]
    data = {}
    for name in NAMES:
        pcm = synth(f"{name}, {ending}", 640)
        data[f"{name}-whole"] = pcm
        data[f"{name}-clipped_name"] = clipped_name(pcm)
    for i, (_, text) in enumerate(CONTEXT):
        gap = pause(v, t, i) - PAD
        lead = synth(text, gap)
        data[f"lead-{i}-whole"] = synth(f"{text} Nexa, {ending}", 640)
        data[f"lead-{i}-pause"] = lead + data[POSITIVE]
        data[f"lead-{i}-partial"] = (
            lead[partial_start(len(lead), gap) :] + data[POSITIVE]
        )
        data[f"lead-{i}-removed"] = data[POSITIVE]
    return data


def check_pack(v, t, data):
    for name in NAMES:
        require(
            data[f"{name}-clipped_name"] == clipped_name(data[f"{name}-whole"]),
            "incorrect_name_crop",
        )
    suffix = data[POSITIVE]
    for i in range(len(CONTEXT)):
        full = data[f"lead-{i}-pause"]
        start = partial_start(len(full) - len(suffix), pause(v, t, i) - PAD)
        require(
            full.endswith(suffix)
            and data[f"lead-{i}-partial"] == full[start:]
            and data[f"lead-{i}-removed"] == suffix,
            "incorrect_context_pair",
        )


def synthesizer(model, v, t):
    import numpy as np
    from piper_tts import SynthesisConfig

    _, speaker, speed = SPEAKERS[v]
    config = SynthesisConfig(
        speaker_id=speaker, length_scale=speed, noise_scale=0, noise_w_scale=0
    )
    rng = np.random.default_rng(230000 + 100 * v + t)

    def synth(text, post_ms):
        speech = corpus.render(model, text, config)
        require(len(speech) >= 320 and np.isfinite(speech).all(), "invalid_synthesis")
        signal = np.zeros(len(speech) + (PAD + post_ms) * 16)
        gain = min(
            0.055 / max(0.0001, np.sqrt(np.mean(speech**2))), 0.82 / abs(speech).max()
        )
        signal[PAD * 16 : PAD * 16 + len(speech)] = speech * gain
        signal += rng.normal(scale=0.00055, size=len(signal))
        require(np.max(abs(signal)) < 0.999, "clipped_synthesis")
        return np.rint(signal * 32768).astype("<i2").tobytes()

    return synth


def voice_hashes():
    return {
        **{n + ".onnx": corpus.VOICE_HASHES[n] for n in CONFIG},
        **{n + ".onnx.json": h for n, h in CONFIG.items()},
    }


def recipe():
    params = (SPEAKERS, NAMES, ENDINGS, CONTEXT, LEAD_VIEWS, PAUSES, PAD, CUT, TAIL)
    return hashlib.sha256(json.dumps(params).encode()).hexdigest()


def source():
    info = ctc.source()
    info["runners"]["tests-v2/voice_lab/name_controls.py"] = corpus.digest(
        Path(__file__)
    )
    return info


def dump(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)


def freeze(args, run):
    import onnxruntime as ort
    from piper_tts import PiperVoice

    ort.disable_telemetry_events()
    voices = experiment.outside(args.voices)
    run["stage"] = "voices"
    pins = voice_hashes()
    paths = {key: voices / key for key in pins}
    before = experiment.stamps(paths)
    for name, path in paths.items():
        require(
            path.resolve() == path and corpus.digest(path) == pins[name],
            "unknown_voice",
        )
    run["runtime"] = {
        name: importlib.metadata.version(name) for name in ("scipy", "numpy")
    }
    run["runtime"]["onnxruntime"] = ort.__version__
    run["runtime"]["piper_module_sha256"] = corpus.digest(
        Path(inspect.getfile(PiperVoice))
    )
    run["stage"] = "freeze"
    hashes = {}
    for v, t, stem in grid():
        if t == 0:
            model = PiperVoice.load(paths[SPEAKERS[v][0] + ".onnx"])
        data = pack(v, t, synthesizer(model, v, t))
        check_pack(v, t, data)
        for key, _, _ in layout():
            path = args.output / (stem + key + ".wav")
            with path.open("xb") as out, wave.open(out, "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(data[key])
            hashes[stem + key] = corpus.digest(path)
    require(
        before == experiment.stamps(paths) and run["source"] == source(),
        "changed_during_freeze",
    )
    manifest = args.output / "manifest.json"
    dump(
        manifest,
        {"schema": SCHEMA, "voices": pins, "recipe": recipe(), "waves": hashes},
    )
    run["manifest_sha256"] = corpus.digest(manifest)
    run["cases"] = len(hashes)


def load_bank(path, pin):
    manifest = json.loads(ctc.checked_bytes(path / "manifest.json", pin))
    expected = {stem + key for _, _, stem in grid() for key, _, _ in layout()}
    require(
        set(manifest) == {"schema", "voices", "waves", "recipe"}
        and manifest["schema"] == SCHEMA
        and manifest["recipe"] == recipe()
        and manifest["voices"] == voice_hashes()
        and manifest["waves"].keys() == expected,
        "invalid_control_grid",
    )
    return manifest["waves"]


def read_pack(path, hashes, v, t, stem):
    data = {
        k: ctc.read_pcm(path / (stem + k + ".wav"), hashes[stem + k])
        for k, _, _ in layout()
    }
    check_pack(v, t, data)
    return data


def check_fit(fit):
    model = fit["model"]
    require(
        fit["schema"] == "nexa-initial-ctc-v1"
        and fit["status"] == "completed"
        and fit["stage"] == "done"
        and fit["synthetic_only"] is True
        and model in ctc.PINS
        and fit["artifacts"] == ctc.PINS[model]
        and fit["source"]["dirty"] is False
        and fit["source"]["runners"]["tests-v2/voice_lab/initial_ctc.py"]
        == corpus.digest(Path(ctc.__file__))
        and fit["banks"]
        == {
            s: {"split": s, "cases": n, "manifest_sha256": ctc.BANKS[s]}
            for s, n in (("tune", 348), ("guard", 576))
        }
        and type(fit["runtime"]["threads"]) is int
        and fit["runtime"]["threads"] in (1, 2, 4),
        "unknown_fit",
    )
    sweep = fit["fit"]["sweep"]
    require(tuple(s["cutoff"] for s in sweep) == ctc.GRID, "changed_sweep")
    named, false = 114, 234
    for row in sweep:
        require(
            type(row["named_hits"]) is int
            and 0 <= row["named_hits"] <= named
            and type(row["false_hits"]) is int
            and 0 <= row["false_hits"] <= false,
            "invalid_sweep",
        )
        named, false = row["named_hits"], row["false_hits"]
    best = min(
        (r for r in sweep if r["named_hits"]),
        key=lambda r: (r["false_hits"], -r["named_hits"], -r["cutoff"]),
        default=None,
    )
    require(fit["fit"]["selected"] == best, "changed_selection")
    report = fit["results"]["tune"]["posterior"]
    if best:
        require(
            report["name_recall"] == measure.rate(best["named_hits"], 114)
            and report["false_initial_name"] == measure.rate(best["false_hits"], 234),
            "inconsistent_selection",
        )
    else:
        require(report is None, "inconsistent_selection")
    return best["cutoff"] if best else None


def summarize(rows, decision):
    def matches(group, view):
        return [
            hit for tag, condition, hit in records if condition == view and tag == group
        ]

    def rate(group, view):
        hits = matches(group, view)
        return measure.rate(sum(hits), len(hits))

    def newly_detected(group, view):
        # Each pack emits all four views in the same lead, voice and ending order.
        rejected_before_cut = [
            after
            for before, after in zip(
                matches(group, "pause"), matches(group, view), strict=True
            )
            if not before
        ]
        return measure.rate(sum(rejected_before_cut), len(rejected_before_cut))

    records = [(tag, view, decision(pair)) for tag, view, pair in rows]
    # Removed-context audio actually starts with Nexa. It represents lost
    # information and is excluded from ordinary false positive rates.
    intact = [
        hit
        for tag, view, hit in records
        if tag != "Nexa" and view in ("whole", "pause")
    ]
    return {
        "whole_name_recall": rate("Nexa", "whole"),
        "intact_false_initial_name": measure.rate(sum(intact), len(intact)),
        "names": {
            name: {view: rate(name, view) for view in ("whole", "clipped_name")}
            for name in NAMES
        },
        "context": {
            tag: {view: rate(tag, view) for view in LEAD_VIEWS}
            for tag in ("negation", "quote")
        },
        "newly_detected_after_cut": {
            tag: {view: newly_detected(tag, view) for view in ("partial", "removed")}
            for tag in ("negation", "quote")
        },
    }


def score(args, run):
    bank = experiment.outside(args.bank)
    assets = experiment.outside(args.assets)
    fit_path = experiment.outside(args.fit) / "run.json"
    run.update(
        stage="fit", manifest_sha256=args.manifest_sha256, fit_sha256=args.fit_sha256
    )
    fit = json.loads(ctc.checked_bytes(fit_path, args.fit_sha256))
    cutoff = check_fit(fit)
    model = fit["model"]
    run.update(stage="bank", model=model, artifacts=ctc.PINS[model], cutoff=cutoff)
    hashes = load_bank(bank, args.manifest_sha256)
    for v, t, stem in grid():
        read_pack(bank, hashes, v, t, stem)
    run["stage"] = "model"
    paths = {name: assets / model / name for name in ctc.PINS[model]}
    snapshot = experiment.stamps(paths)
    start = time.perf_counter()
    engine = ctc.Engine(model, paths, fit["runtime"]["threads"], run)
    require(run["runtime"] == fit["runtime"], "changed_runtime")
    run.update(load_ms=round(1000 * (time.perf_counter() - start), 2), stage="controls")
    rows, elapsed = [], []
    samples = 0
    for v, t, stem in grid():
        data = read_pack(bank, hashes, v, t, stem)
        pair = {}
        for key, tag, view in layout():
            pcm = data[key]
            samples += len(pcm) // 2
            start = time.perf_counter()
            prob, greedy = engine(pcm)
            elapsed.append(1000 * (time.perf_counter() - start))
            require(
                math.isfinite(prob) and 0 <= prob <= 1 and type(greedy) is bool,
                "invalid_result",
            )
            if view == "removed":
                ref, top = pair[POSITIVE]
                require(
                    top == greedy
                    and abs(ref - prob) < 1e-7
                    and (cutoff is None or (ref >= cutoff) == (prob >= cutoff)),
                    "different_identical_suffix",
                )
            pair[key] = (prob, greedy)
            rows.append((tag, view, pair[key]))
    require(
        run["source"] == source()
        and experiment.stamps(paths) == snapshot
        and corpus.digest(fit_path) == args.fit_sha256
        and load_bank(bank, args.manifest_sha256) == hashes
        and all(corpus.digest(bank / (k + ".wav")) == h for k, h in hashes.items()),
        "changed_during_run",
    )
    run["results"] = {
        "cases": len(rows),
        "unique_wavs": len(set(hashes.values())),
        "inference_ms": measure.percentiles(elapsed),
        "rtf": round(16 * sum(elapsed) / samples, 5),
        "greedy": summarize(rows, lambda r: r[1]),
        "posterior": summarize(rows, lambda r: r[0] >= cutoff)
        if cutoff is not None
        else None,
    }


def sha(value):
    if len(value) != 64 or any(s not in "0123456789abcdef" for s in value):
        raise argparse.ArgumentTypeError("invalid_digest")
    return value


def main(argv=None):
    parser = experiment.Parser(description=__doc__, allow_abbrev=False)
    subs = parser.add_subparsers(dest="mode", required=True)
    gen = subs.add_parser("freeze", allow_abbrev=False)
    gen.add_argument("voices", type=Path)
    gen.add_argument("output", type=Path)
    test = subs.add_parser("score", allow_abbrev=False)
    for name in ("bank", "assets", "fit", "output"):
        test.add_argument(name, type=Path)
    for name in ("manifest", "fit"):
        test.add_argument("--" + name + "-sha256", type=sha, required=True)
    args = parser.parse_args(argv)
    try:
        args.output = experiment.outside(args.output)
        inputs = (
            [args.voices]
            if args.mode == "freeze"
            else [args.bank, args.fit, *(args.assets / m for m in ctc.PINS)]
        )
        require(
            not any(args.output.is_relative_to(experiment.outside(p)) for p in inputs),
            "nested_output",
        )
        args.output.mkdir(mode=0o700)
    except (OSError, Invalid):
        parser.error("invalid_output")
    run = {
        "schema": SCHEMA,
        "mode": args.mode,
        "started_utc": datetime.now(UTC).isoformat(),
        "stage": "setup",
        "status": "failed",
        "synthetic_only": True,
    }
    try:
        run["source"] = source()
        (freeze if args.mode == "freeze" else score)(args, run)
        run.update(stage="done", status="completed")
    except Invalid as e:
        run["reason"] = str(e)
    except KeyboardInterrupt:
        run["reason"] = "interrupted"
    except Exception:
        run["reason"] = "invalid_or_unavailable_input"
    run["ended_utc"] = datetime.now(UTC).isoformat()
    dump(args.output / "run.json", run)
    print(
        run["status"], run["stage"], run.get("reason", run.get("manifest_sha256", ""))
    )
    return 0 if run["status"] == "completed" else 2


if __name__ == "__main__":
    os.umask(0o077)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    signal.signal(signal.SIGTERM, experiment.terminate)
    raise SystemExit(main())

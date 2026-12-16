"""SI3-R. Re-decode exactly the sealed SI2-L synthetic utterances on CPU."""

from __future__ import annotations

import io
import os
import platform
import resource
import sys
import time
import wave
from importlib.metadata import version
from pathlib import Path

import experiment as exp
import recognize
import sherpa_diagnostics as diagnostics
import sherpa_matrix as sm
import solo_literal as lit
import solo_literal_score as literal
import solo_pair_score as pair
from experiment import require
from solo_island import encoded
from verifier_io import checked, save, sha

SI2 = "ff00c621160d4b8cef98cc6ebac088af2beac4658c5280066f8e77cb295681a5"
SM1 = "2dfcfa61a5edf07e403957c4321aa86ed23e275e526170bfd2752a53b227a085"
FILES = ("SOLO_NANO.md", "solo_nano.py", "SOLO_PAIR.md", "solo_pair_score.py")
GROUPS = {"tune": 533, "guard": 906, "holdout": 552}
METHODS = ("cur", "h90", "speech")


def prior(root, folder, archive, matrix):
    src, si1 = lit.bound_report(folder / "report.json")
    [si2] = checked(archive, SI2)
    [nano] = checked(matrix / "report.json", SM1)
    runtime = sm.lineage()
    require(
        si2["source"] == dict(src, git="520cc994aabb6a2083463dc9995d1dd068b8f35a")
        and si2["acoustic_report_sha256"] == lit.REPORT
        and si2["synthetic_only"] is True
        and not si2["production_authorized_by_report"]
        and nano["source"]
        == dict(runtime, commit="222af8b30975543ed128f504acccd07c4588ff3c")
        and nano["synthetic_only"] is True
        and not nano["production_authorized_by_report"]
        and nano["name"] == "nano"
        and nano["native_diagnostics"]["errors"] == 0
        and all(
            f == exp.outside(f) and f.is_relative_to(root)
            for f in (folder, archive, matrix)
        ),
        "si3_prior",
    )
    src["runners"].update(
        {"tests-v2/voice_lab/" + k: pin for k, pin in runtime["sources"].items()}
    )
    src["runners"].update(
        {"tests-v2/voice_lab/" + k: exp.digest(exp.LAB / k) for k in FILES}
    )
    return src, si1, si2, nano


def waveform(path, case):
    """Hash and decode one immutable copy. Never open unsealed PCM in a decoder."""
    import numpy as np
    import soundfile as sf

    require(
        case["schema"] == "nexa-synthetic-v1"
        and path == exp.outside(path)
        and path.is_file()
        and path.stat().st_size < 8 * 2**20,
        "si3_wave_path",
    )
    buf = path.read_bytes()
    require(sha(buf) == case["sha256"], "si3_pcm_pin")
    with wave.open(io.BytesIO(buf), "rb") as wav:
        n = case["samples"]
        require(
            wav.getnchannels() == 1
            and wav.getsampwidth() == 2
            and wav.getframerate() == 16000
            and wav.getnframes() == n,
            "si3_format",
        )
        raw = wav.readframes(n)
        require(len(raw) == n * 2, "si3_truncated")
    expected = np.frombuffer(raw, dtype="<i2").astype("<f4")
    expected /= 32768
    read, hz = sf.read(io.BytesIO(buf), dtype="float32")
    require(
        hz == 16000
        and read.shape == (n,)
        and read.dtype == np.float32
        and read.tobytes() == expected.tobytes(),
        "si3_wave",
    )
    return read


def crop(waveform, clip, key, ordinal):
    import numpy as np

    row = clip.row
    a, b = clip.start, clip.end
    require(
        type(a) is type(b) is int
        and 0 <= a < b <= len(waveform)
        and type(ordinal) is type(row["clip"]) is int
        and (row["id"], row["clip"]) == (key, ordinal)
        and row["samples"] == b - a,
        "si3_interval",
    )
    signal = np.frombuffer(waveform[a:b].tobytes(), dtype=np.float32)
    pin = recognize.pcm_digest(signal)
    require(
        len(signal) == b - a
        and not signal.flags.writeable
        and ("pcm_f32le_sha256" not in row or row["pcm_f32le_sha256"] == pin),
        "si3_pcm",
    )
    return signal, pin


def verify_h90(expected, row):
    fields = ("id", "clip", "sha256", "pcm_f32le_sha256", "samples")
    require(
        all(expected[k] == row[k] for k in fields)
        and expected["reads"][0]["text"] == row["text"],
        "si3_h90_drift",
    )


def decode(recognizer, bank, cases, views, expected):
    rows = {}
    start = time.perf_counter_ns()
    h90 = iter(expected)
    for method in METHODS:
        require(list(cases) == list(views[method]), "si3_order")
        for key, clips in views[method].items():
            if not clips:
                continue
            case = cases[key]
            signal = waveform(bank / (key + ".wav"), case)
            for i, clip in enumerate(clips):
                pcm, pin = crop(signal, clip, key, i)
                obs = sm.observe(recognizer, pcm, pin)
                row = dict(
                    id=key,
                    method=method,
                    clip=i,
                    sha256=case["sha256"],
                    start=clip.start,
                    end=clip.end,
                    samples=len(pcm),
                    pcm_f32le_sha256=pin,
                    **obs,
                )
                if method == "h90":
                    verify_h90(next(h90), row)
                rows[method, (key, i)] = row
    require(next(h90, None) is None, "si3_h90_extra")
    return rows, (time.perf_counter_ns() - start) / 1e6


def timing(rows):
    values = [r["latency_ms"] for r in rows]
    audio = sum(r["samples"] for r in rows) / 16
    return dict(
        latency_ms=sm.measure.percentiles(values),
        elapsed_ms=sum(values),
        cpu_ms=sum(r["cpu_ms"] for r in rows),
        audio_ms=audio,
        real_time_factor=sum(values) / audio if audio else None,
    )


def identity(rows):
    deterministic = [
        {k: v for k, v in row.items() if k not in ("latency_ms", "cpu_ms")}
        for row in rows
    ]
    return sha(encoded(deterministic))


def benchmark(recognizer, root, folder, matrix, out, split, si1, si2, nano):
    args = lit.restore(root, folder, split, si1["groups"][split])
    cases, runs, decisions, reads = args
    originals = lit.collect(runs, reads)
    labels, proof = lit.classify(root, originals)
    require(
        len(originals) == GROUPS[split]
        and encoded(dict(proof=proof, scores=literal.summarize(*args, labels)))
        == encoded(si2["groups"][split]),
        "si3_literal",
    )
    views, _ = literal._streams(cases, runs, decisions, reads, labels)
    reference = checked(matrix / (split + ".jsonl"), nano["groups"][split]["reads"])
    rows, elapsed = decode(recognizer, root / split, cases, views, reference)
    require(list(rows) == list(originals), "si3_grid")
    texts = {key: row["text"] for key, row in rows.items()}
    new_labels, new_proof = lit.classify(root, texts)
    scores = pair.summarize(*args, labels, texts, new_labels)
    body = b"".join(map(encoded, rows.values()))
    save(out / (split + ".jsonl"), body)
    print("completed", split, len(rows), flush=True)
    return dict(
        sha256=sha(body),
        total_ms=elapsed,
        turbo=proof,
        nano=new_proof,
        scores=scores,
        stable_sha256=identity(rows.values()),
        timing={
            m: timing([r for (mode, _), r in rows.items() if mode == m])
            for m in METHODS
        },
    )


def locations(root, out):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and out.name.startswith("si3-")
        and out == exp.outside(out)
        and not out.exists(),
        "si3_output",
    )


def run(root, folder, archive, matrix, out):
    import numpy as np
    import sherpa_onnx as so

    locations(root, out)
    src, si1, si2, nano = prior(root, folder, archive, matrix)
    environment = dict(
        python=platform.python_version(),
        machine=platform.machine(),
        numpy=np.__version__,
        soundfile=version("soundfile"),
        sherpa=so.__version__,
        runtime=sm.build.identify("nano", so),
        threads=2,
        method="greedy_search",
        provider="cpu",
    )
    require(
        sys.platform == "linux"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and so.__version__ == sm.models.VERSION
        and environment == nano["environment"],
        "si3_runtime",
    )
    assets = root / "assets/asr37"
    state = sm.models.verify(assets, "nano")
    require(state[0] == nano["model"], "si3_assets")
    out.mkdir(mode=0o700)
    start = time.perf_counter_ns()
    rec = sm.models.configure("nano", assets, so.OfflineRecognizer)
    load_ms = (time.perf_counter_ns() - start) / 1e6
    warm = []
    for seconds in (1, 3):
        signal = np.frombuffer(bytes(4 * 16000 * seconds), dtype=np.float32)
        obs = sm.observe(rec, signal, recognize.pcm_digest(signal))
        obs["nonempty"] = bool(obs.pop("text").strip())
        warm.append(obs)
    groups = {
        s: benchmark(rec, root, folder, matrix, out, s, si1, si2, nano) for s in GROUPS
    }
    require(
        sm.models.verify(assets, "nano") == state
        and src == prior(root, folder, archive, matrix)[0]
        and sm.build.identify("nano", so) == nano["environment"]["runtime"],
        "si3_changed",
    )
    return dict(
        schema="nexa-synthetic-si3-r-v1",
        source=src,
        sm1=SM1,
        si2=SI2,
        si1=lit.REPORT,
        environment=environment,
        warm=warm,
        load_ms=load_ms,
        groups=groups,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        synthetic_only=True,
        production_authorized_by_report=False,
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__)
    for flag in ("root", "islands", "literal", "matrix", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report, status = diagnostics.monitored(
            run, args.root, args.islands, args.literal, args.matrix, args.output
        )
        require(
            type(status.get("errors")) is int and status["errors"] == 0, "si3_native"
        )
        report["native_diagnostics"] = status
        raw = encoded(report)
        save(args.output / "report.json", raw)
        print(sha(raw))
        return 0
    except (Exception, SystemExit):
        print("si3_failed", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

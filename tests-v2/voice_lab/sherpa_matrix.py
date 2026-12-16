"""SM1. Serial CPU comparison over known boundaries and synthetic H90 packets."""

from __future__ import annotations

import gc
import os
import platform
import resource
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import experiment as exp
import measure
import recognize
import sherpa_build as build
import sherpa_diagnostics as diagnostics
import sherpa_models as models
from corpus import digest
from experiment import require
from verifier_io import encode, save, sha

FILES = (
    "sherpa_build.py",
    "sherpa_models.py",
    "sherpa_diagnostics.py",
    "sherpa_inputs.py",
    "sherpa_score.py",
    "sherpa_matrix.py",
    "SHERPA_MATRIX.md",
    "SHERPA_SCORE.md",
    "recognize.py",
    "measure.py",
    "verifier_io.py",
)
GROUPS = ("bounds", "tune", "guard", "holdout")


def lineage():
    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=exp.ROOT, stderr=subprocess.DEVNULL
        ).strip()

    require(not git("status", "--porcelain"), "sm1_dirty")
    return dict(
        commit=git("rev-parse", "HEAD").decode("ascii"),
        sources={name: digest(exp.LAB / name) for name in FILES},
    )


def observe(recognizer, pcm, checksum):
    require(
        recognize.pcm_digest(pcm) == checksum and not pcm.flags.writeable, "sm1_pcm"
    )
    cpu = time.process_time_ns()
    start = time.perf_counter_ns()
    text = models.stream(recognizer, pcm)
    elapsed = time.perf_counter_ns() - start
    used = time.process_time_ns() - cpu
    require(
        elapsed > 0
        and used >= 0
        and recognize.pcm_digest(pcm) == checksum
        and not pcm.flags.writeable,
        "sm1_change",
    )
    return dict(text=text, latency_ms=elapsed / 1e6, cpu_ms=used / 1e6)


def batch(recognizer, baseline, records):
    """Never select from repeated transcripts. Only the first goes to scoring."""
    require(len(records) == len(baseline) > 0, "sm1_size")
    result = {}
    samples = 0
    for (key, pcm, pin), (ref, old) in zip(records, baseline.items(), strict=True):
        require(
            ref == (key, 0)
            and ref not in result
            and old["id"] == key
            and old["samples"] == len(pcm),
            "sm1_key",
        )
        read = observe(recognizer, pcm, pin)
        result[ref] = dict(
            id=key,
            clip=0,
            sha256=old["sha256"],
            samples=len(pcm),
            kind=old.get("kind"),
            pcm_f32le_sha256=pin,
            latency_ms=read["latency_ms"],
            cpu_ms=read["cpu_ms"],
            reads=[{"text": read["text"]}],
        )
        samples += len(pcm)
    repeats = {}
    drift = []
    word_drift = []
    for key, pcm, pin in records[::29]:
        row = observe(recognizer, pcm, pin)
        repeats[key] = row
        original = result[key, 0]["reads"][0]["text"]
        if row["text"] != original:
            drift.append(key)
        if measure.words(row["text"]) != measure.words(original):
            word_drift.append(key)
    elapsed = sum(r["latency_ms"] for r in result.values())
    cpu = sum(r["cpu_ms"] for r in result.values())
    audio_ms = samples / 16
    metrics = dict(
        n=len(result),
        audio_ms=audio_ms,
        elapsed_ms=elapsed,
        cpu_ms=cpu,
        factor=elapsed / audio_ms,
        repeated=len(repeats),
        raw_drift=drift,
        word_drift=word_drift,
        repeat_ms=measure.percentiles([v["latency_ms"] for v in repeats.values()]),
    )
    return result, repeats, metrics


def pair_signature(cases, baseline, records):
    return sha(
        encode([cases, list(baseline.values()), [(k, pin) for k, _, pin in records]])
    )


def cohort(recognizer, root, group, out):
    import sherpa_inputs
    import sherpa_score

    require(tuple(sherpa_inputs.GROUPS) == GROUPS, "sm1_groups")
    cases, baseline, records = sherpa_inputs.load(root, group)
    pairing = pair_signature(cases, baseline, records)
    candidate, repeat, performance = batch(recognizer, baseline, records)
    scores = sherpa_score.summarize(cases, baseline, candidate)
    del cases, baseline, records
    gc.collect()
    require(
        pairing == pair_signature(*sherpa_inputs.load(root, group)), "sm1_input_drift"
    )
    payload = b"".join(encode(row) for row in candidate.values())
    replay = encode(repeat)
    save(out / (group + ".jsonl"), payload)
    save(out / (group + "-repeat.json"), replay)
    return dict(
        inputs=pairing,
        reads=sha(payload),
        repetitions=sha(replay),
        stats=performance,
        scores=scores,
    )


def run(root, name, out):
    import numpy as np
    import sherpa_onnx as so

    require(
        so.__version__ == models.VERSION
        and sys.platform == "linux"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "sm1_backend",
    )
    folder = root / "assets/asr37"
    require(
        exp.outside(root) == root
        and exp.outside(out) == out
        and not out.exists()
        and out.parent.is_dir()
        and not out.is_relative_to(root / "assets")
        and not any(out.is_relative_to(root / g) for g in (*GROUPS, "blind")),
        "sm1_output",
    )
    source = lineage()
    runtime = build.identify(name, so)
    state = models.verify(folder, name)
    out.mkdir(mode=0o700)
    start = time.perf_counter_ns()
    recognizer = models.configure(name, folder, so.OfflineRecognizer)
    load_ms = (time.perf_counter_ns() - start) / 1e6
    warm = []
    for seconds in (1, 3):
        zero = np.zeros(16000 * seconds, dtype=np.float32)
        zero.flags.writeable = False
        d = observe(recognizer, zero, recognize.pcm_digest(zero))
        words = measure.words(d.pop("text"))
        warm.append(
            dict(
                d, seconds=seconds, words=len(words), initial_nexa=words[:1] == ["nexa"]
            )
        )
    groups = {}
    for group in GROUPS:
        groups[group] = cohort(recognizer, root, group, out)
        print("completed", group, groups[group]["stats"]["n"], flush=True)
    require(
        models.verify(folder, name) == state
        and lineage() == source
        and build.identify(name, so) == runtime,
        "sm1_environment",
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        schema="nexa-sherpa-matrix-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=source,
        name=name,
        model=state[0],
        environment=dict(
            python=platform.python_version(),
            machine=platform.machine(),
            numpy=np.__version__,
            soundfile=version("soundfile"),
            sherpa=so.__version__,
            runtime=runtime,
            threads=2,
            method="greedy_search",
            provider="cpu",
        ),
        load_ms=load_ms,
        peak_rss_kib=rss,
        warm_up=warm,
        groups=groups,
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", choices=tuple(models.MODELS), required=True)
    args = parser.parse_args(argv)
    try:
        result, status = diagnostics.monitored(run, args.root, args.name, args.output)
        result["native_diagnostics"] = status
        data = encode(result)
        save(args.output / "report.json", data)
        print(sha(data))
    except diagnostics.BackendError:
        print("sm1_backend_error", file=sys.stderr)
        return 1
    except (Exception, SystemExit):
        # Never forward a native extension's error message or input paths.
        print("sm1_run_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

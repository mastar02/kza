"""WE1. Does Turbo encode the difference between power-off and its contrasts?"""

from __future__ import annotations

import hashlib
import os
import resource
import sys
import time
from importlib.metadata import version
from pathlib import Path

import experiment as exp
import forced_prefix as fa
import measure
import off_contrast_bank as bank
import phase_repeat_inputs as strict
import recognize
from experiment import require
from verifier_io import checked, save, sha

RECEIPT = "60a8d8fcce2ef4ff6b895939257d028558bf7485c5f0b0c35783141dbc1a75f4"
READS = "eb8dbe1881517b84129be6c7b25796cf989b7a3a89e969e9e6dbb166a31e39ba"
FILES = (
    "encoded_off.py",
    "encoded_off_score.py",
    "ENCODED_OFF.md",
    "ENCODED_OFF_SCORE.md",
    "verifier_io.py",
    "measure.py",
)
FRAME = 320
HZ = 16000
MELS = (128, 3000)
WIDTH = 1280


def provenance():
    source = fa.provenance()
    source["runners"].update(
        {"tests-v2/voice_lab/" + name: exp.digest(exp.LAB / name) for name in FILES}
    )
    return source


def inputs(folder, prior):
    waves = fa.inputs(folder)
    # Earlier OFF receipts are a single indented object without a trailing LF.
    meta = strict.parse(bank.ctc.checked_bytes(prior / "run.json", RECEIPT))
    require(
        meta["synthetic_only"] is True
        and meta["production_authorized_by_report"] is False
        and meta["status"] == "complete"
        and meta["rows_sha256"] == READS
        and meta["manifest_sha256"] == fa.MANIFEST
        and meta["model"] == {fa.MODEL: {"files": 5, "sha256": fa.WEIGHTS}},
        "we1_receipt",
    )
    history = checked(prior / "comparison.jsonl", READS)
    rows = []
    for case, r in zip(bank.grid(), history, strict=True):
        flag = r["turbo"]["starts_off"]
        require(
            r["id"] == case.key and r["wave"] == waves[case.key] and type(flag) is bool,
            "we1_pair",
        )
        rows.append(dict(id=case.key, wave=waves[case.key], turbo=flag))
    return waves, rows


def pool(states, samples):
    import numpy as np

    require(
        type(samples) is int
        and 3 * FRAME <= samples <= 12 * HZ
        and samples % FRAME == 0
        and isinstance(states, np.ndarray)
        and states.dtype == np.float16
        and states.shape == (1, MELS[1] // 2, WIDTH)
        and np.isfinite(states).all(),
        "we1_states",
    )
    n = samples // FRAME
    x = states[0, :n].astype(np.float64)
    parts = np.split(x, [n // 3, 2 * n // 3])
    combined = np.concatenate([x.mean(0), x.std(0), *(p.mean(0) for p in parts)])
    require(np.isfinite(combined).all(), "we1_features")
    return combined.astype(np.float32)


def extractor(assets):
    import ctranslate2 as ct
    import numpy as np
    from faster_whisper import WhisperModel
    from faster_whisper.audio import pad_or_trim

    model = WhisperModel(
        str(assets / "models" / fa.MODEL),
        device="cuda",
        device_index=0,
        compute_type="float16",
        cpu_threads=2,
        local_files_only=True,
    )
    require(
        model.model.device == "cuda"
        and model.model.compute_type == "float16"
        and model.model.is_multilingual,
        "we1_device",
    )

    def compute(pcm):
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        mel = pad_or_trim(model.feature_extractor(audio))
        require(
            mel.shape == MELS and mel.dtype == np.float32 and np.isfinite(mel).all(),
            "we1_mel",
        )
        memory = np.asarray(model.encode(mel).to_device(ct.Device.cpu))
        return pool(memory, len(audio))

    return compute


def evaluate(folder, waves, rows, compute, reverse):
    """Run every row once and restore canonical order before scoring, including twins."""
    import numpy as np

    cases = list(bank.grid())
    require([c.key for c in cases] == [r["id"] for r in rows], "we1_order")
    order = range(len(cases))
    x = np.empty((len(cases), 5 * WIDTH), dtype=np.float32)
    duration = cpu = 0
    times = []
    gpu = []
    pins = [None] * len(cases)
    for j, i in enumerate(reversed(order) if reverse else order):
        case = cases[i]
        pcm = bank.read(folder, case, waves)
        pins[i] = [case.key, sha(pcm)]
        start = time.perf_counter_ns()
        began = time.process_time_ns()
        vector = compute(pcm)
        used = time.process_time_ns() - began
        ms = (time.perf_counter_ns() - start) / 1e6
        require(
            ms > 0
            and used >= 0
            and isinstance(vector, np.ndarray)
            and vector.dtype == np.float32
            and vector.shape == (x.shape[1],)
            and np.isfinite(vector).all(),
            "we1_vector",
        )
        times.append(ms)
        cpu += used
        x[i] = vector
        duration += len(pcm) // 2
        if j % 80 == 0 or j + 1 == len(cases):
            mib = recognize.gpu_mib()
            if mib is not None:
                gpu.append(mib)
            print("encoded", j + 1, flush=True)
    proof = dict(
        pcm_sha256=sha(fa.encoded(pins)),
        states_sha256=hashlib.sha256(x.astype("<f4", copy=False)).hexdigest(),
        rows=len(cases),
        samples=duration,
    )
    timing = dict(
        audio_seconds=duration / HZ,
        latency_ms=measure.percentiles(times),
        elapsed_ms=sum(times),
        cpu_ms=cpu / 1e6,
        real_time_factor=sum(times) * HZ / 1000 / duration,
        peak_process_gpu_mib=max(gpu, default=None),
        gpu_samples=len(gpu),
    )
    return x, proof, timing


def compare(forward, reverse):
    require(
        forward["reverse"] is False
        and reverse["reverse"] is True
        and all(
            fa.encoded(forward[k]) == fa.encoded(reverse[k])
            for k in (
                "source",
                "schema",
                "packages",
                "weights",
                "manifest",
                "turbo",
                "proof",
                "scores",
                "synthetic_only",
                "production_authorized_by_report",
            )
        ),
        "we1_changed",
    )


def run(root, folder, prior, out, verify=None):
    import encoded_off_score as scorer

    require(
        root == exp.outside(root)
        and root.is_dir()
        and out.parent == root
        and out.name.startswith("we1-")
        and out.suffix == ".json"
        and out == exp.outside(out)
        and not out.exists()
        and all(
            p.is_relative_to(root) and p == exp.outside(p) for p in (folder, prior)
        ),
        "we1_path",
    )
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
        and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
        and sys.platform == "linux",
        "we1_resource",
    )
    if verify is not None:
        path, pin = verify
        p = Path(path)
        require(
            p.parent == root and p != out and p.name.startswith("we1-"),
            "we1_verify_path",
        )
        [forward] = checked(p, pin)
    src = provenance()
    waves, rows = inputs(folder, prior)
    assets = root / "assets"
    stamps = fa.artifacts(assets)
    t0 = time.perf_counter_ns()
    compute = extractor(assets)
    compute(bytes(2 * HZ))
    warm_ms = (time.perf_counter_ns() - t0) / 1e6
    features, proof, timing = evaluate(folder, waves, rows, compute, verify is not None)
    del compute
    t0 = time.perf_counter_ns()
    scores = scorer.summarize(features, rows)
    timing["scoring_ms"] = (time.perf_counter_ns() - t0) / 1e6
    del features
    require(
        src == provenance()
        and (waves, rows) == inputs(folder, prior)
        and stamps == fa.artifacts(assets),
        "we1_modified",
    )
    result = dict(
        schema="nexa-synthetic-encoded-off-v1",
        source=src,
        weights=fa.WEIGHTS,
        manifest=fa.MANIFEST,
        turbo=READS,
        proof=proof,
        scores=scores,
        packages={k: version(k) for k in ("ctranslate2", "faster-whisper", "numpy")},
        synthetic_only=True,
        production_authorized_by_report=False,
        timing=timing,
        load_and_warmup_ms=warm_ms,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        reverse=verify is not None,
    )
    if verify is not None:
        compare(forward, result)
    raw = fa.encoded(result)
    save(out, raw)
    print(sha(raw))


def main(argv=None):
    parser = exp.Parser(description=__doc__)
    for arg in ("root", "bank", "prior", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--verify", nargs=2, metavar=("ORIGINAL", "SHA256"))
    args = parser.parse_args(argv)
    try:
        run(args.root, args.bank, args.prior, args.output, args.verify)
        return 0
    except (Exception, SystemExit):
        print("we1_failed", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

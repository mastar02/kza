"""Replay HF1 on the single sealed synthetic development grid. CPU only."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import wave
from pathlib import Path

import numpy as np

import experiment as exp
import hybrid_wake as hf
import mel_causal as lm
import wake_contrast as ref
from corpus import digest
from experiment import Invalid, require

TUNE = "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da"
LM1 = "5317ce33b205773cdba14953bc6be733cc956b7a5d1b20c8147b1d4aa75f9585"
# Canonical cases from the LM1 run, including the PCM identity, all LM1
# scores (by hash), first hit, peak and peak frame of both detectors.
PAIRS = "62be73b0b4dcf44e9404766844b5645b49ab7455d2009609149ff7b57b77d131"
PROTOCOL = "52aeb8d8cb55fc3f7d9293a50e1ee31056d04992d1c5ef1ea8e5e08575fdc6b9"


def encode(data):
    return (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def sample(path, case):
    require(path.is_file() and not path.is_symlink(), "hf1_wav")
    raw = path.read_bytes()
    require(sha(raw) == case["sha256"], "hf1_wav_changed")
    with wave.open(io.BytesIO(raw), "rb") as wav:
        n = case["samples"]
        require(
            (
                wav.getnchannels(),
                wav.getframerate(),
                wav.getsampwidth(),
                wav.getnframes(),
            )
            == (1, 16000, 2, n)
            and n % hf.FRAME == 0,
            "hf1_format",
        )
        data = wav.readframes(n)
    require(len(data) == 2 * n, "hf1_short")
    pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    pcm.flags.writeable = False
    return pcm


def p12_scores(vectors, head):
    n = ref.fit.WINDOW
    require(n == hf.WARMUP + 1 == lm.WINDOW and len(vectors) >= n, "hf1_history")
    out = np.zeros(len(vectors), dtype=np.float32)
    for end in range(n, len(vectors) + 1):
        out[end - 1] = head(vectors[end - n : end])
    return out


def evidence(values, first):
    peaks = values[hf.WARMUP :]
    where = int(peaks.argmax()) + hf.WARMUP
    return dict(first=first, peak=float(values[where]), peak_frame=where + 1)


def pair(pcm, model, front, head):
    # Both series begin at sample 0 of the same immutable array. The first
    # eleven zeros represent elapsed history and do not delay either stream.
    primary = p12_scores(front(pcm), head)
    mel = lm.scores(model, pcm)
    require(len(primary) * hf.FRAME == pcm.size, "hf1_origin")
    row = hf.scan(primary, mel)
    first = row["first"]
    return (
        row,
        dict(
            reference=evidence(primary, first["p12"]),
            candidate=evidence(mel, first["lm1"]),
            candidate_sha256=sha(mel.astype("<f4", copy=False).tobytes()),
        ),
        sha(primary.astype("<f4", copy=False).tobytes()),
    )


def inventory(assets, weights, bank):
    require(
        bank.name == "tune"
        and (bank / "manifest.jsonl").is_file()
        and not (bank / "manifest.jsonl").is_symlink()
        and digest(bank / "manifest.jsonl") == TUNE,
        "hf1_grid",
    )
    require(weights.is_file() and digest(weights) == LM1, "hf1_weights")
    names = ("hybrid_wake.py", "hybrid_run.py", "mel_causal.py", "HYBRID_WAKE.md")
    sources = ref.source()
    sources["hf1"] = {n: digest(exp.LAB / n) for n in names}
    require(sources["hf1"]["HYBRID_WAKE.md"] == PROTOCOL, "hf1_protocol")
    return sources, ref.fixed_inputs(assets, False), exp.validate_bank(bank)


def run(assets, weights, bank):
    import onnxruntime as ort

    require(
        all(p.resolve() == p and exp.outside(p) == p for p in (assets, weights, bank)),
        "hf1_paths",
    )
    state = inventory(assets, weights, bank)
    sources, (paths, pins, _), (cases, info) = state
    require(
        info == {"cases": 348, "manifest_sha256": TUNE, "split": "tune"}, "hf1_manifest"
    )
    model = lm.loads(weights.read_bytes(), LM1)
    front, head = ref.Stream(paths), ref.detector(paths[ref.REFERENCE])
    rows, baseline, series = {}, {}, {}
    for key, case in cases.items():
        pcm = sample(bank / (key + ".wav"), case)
        rows[key], record, series[key] = pair(pcm, model, front, head)
        baseline[key] = {**record, "sha256": case["sha256"]}
    require(sha(encode(baseline)) == PAIRS, "hf1_individual_regression")
    report = hf.summarize(cases, rows)
    independent = ref.metrics(cases, baseline)
    require(
        all(report["reports"]["lm1"][k] == v for k, v in independent.items()),
        "hf1_paired_regression",
    )
    require(state == inventory(assets, weights, bank), "hf1_inputs_changed")
    report.update(
        bank=info,
        source=sources,
        models={**pins, "lm1": LM1},
        pairs_sha256=PAIRS,
        p12_scores_sha256=sha(encode(series)),
        frames=sum(r["frames"] for r in rows.values()),
        rows=rows,
        runtime={
            "numpy": np.__version__,
            "onnxruntime": ort.__version__,
            "provider": "CPUExecutionProvider",
        },
    )
    return report


def main(argv=None):
    p = exp.Parser(description=__doc__)
    for name in ("assets", "weights", "bank", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args(argv)
    try:
        require(a.output.resolve() == a.output and not a.output.exists(), "hf1_output")
        out = exp.outside(a.output)
        require(out.parent.is_dir(), "hf1_output")
        report = run(a.assets, a.weights, a.bank)
        data = encode(report)
        with open(
            out, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)
        ) as f:
            f.write(data)
        print(sha(data))
    except (Invalid, ValueError, RuntimeError, OSError, EOFError, wave.Error):
        print("hf1_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

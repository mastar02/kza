"""Diagnóstico local N-best de Whisper Turbo en recortes sintéticos verificados."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import signal
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import measure
import recognize
from experiment import Invalid, require

MODEL = exp.WHISPER["turbo"]
K = 5
PINS = {"faster-whisper": "1.2.1", "ctranslate2": "4.9.1"}
WORKER = "workers/nexa-ml/src/nexa_ml/whisper_slot.py"
RUNNERS = ("tests-v2/voice_lab/recognize.py", WORKER)
SPLITS = ("tune", "guard", "holdout")
DECODER = {
    "engine": "turbo",
    "device": "cuda",
    "precision": "float16",
    "beam": K,
    "hints": False,
    "pad": 0,
    "vad": False,
    "reread": 320,
}
# These are checks on the existing worker call. Only num_hypotheses is added.
GENERATE = {
    "beam_size": K,
    "patience": 1,
    "length_penalty": 1,
    "repetition_penalty": 1.05,
    "no_repeat_ngram_size": 4,
    "return_scores": True,
    "return_no_speech_prob": True,
}


def fingerprint(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def source():
    src = exp.source()
    src["runners"]["tests-v2/voice_lab/nbest.py"] = exp.digest(Path(__file__))
    return src


def reference(bank, path, sha, src):
    """Authenticate the original run before reading a synthetic grid or any clip."""
    require(bank.name in SPLITS, "unsupported_bank")
    require(
        path.name == "run.json" and not path.is_symlink() and exp.digest(path) == sha,
        "native_sha256",
    )
    prior = exp.read_json(path)
    require(
        prior["bank"]["split"] == bank.name
        and prior["bank"]["manifest_sha256"] == exp.digest(bank / "manifest.jsonl"),
        "unsupported_bank",
    )
    cases, info = exp.validate_bank(bank)
    report = path.with_name("report.json")
    ref = exp.frozen_reference(report, cases, info)
    require(ref["run_sha256"] == sha, "native_sha256")
    opts = prior["decoder"]
    threads = opts["cpu_threads"]
    require(
        type(threads) is int
        and threads in (1, 2, 4)
        and fingerprint(opts) == fingerprint(dict(DECODER, cpu_threads=threads))
        and prior["engine"] == "turbo",
        "decoder_mismatch",
    )
    require(
        all(prior["source"]["runners"][p] == src["runners"][p] for p in RUNNERS),
        "runner_mismatch",
    )
    meta = exp.read_json(path.with_name("reads.meta.json"))
    packages = {name: version(name) for name in (*PINS, "numpy", "soundfile", "psutil")}
    require(
        meta["packages"] == packages == prior["dependencies"]["packages"]
        and all(packages[p] == v for p, v in PINS.items()),
        "package_mismatch",
    )
    # Revalidate native confidence, crop metadata and reread structure. Only
    # reads[0] was fed the unpadded signal under study.
    capture = path.with_name("capture.jsonl")
    reads = path.with_name("reads.jsonl")
    args = SimpleNamespace(
        mode="native", engine="turbo", threshold=prior["capture"]["threshold"]
    )
    audit = {
        "bank": info,
        "source": prior["source"],
        "dependencies": {},
        "capture": {"settle_ms": prior["capture"].get("settle_ms", 0)},
    }
    exp.validate_reads(args, cases, capture, reads, opts, audit)
    return (
        cases,
        recognize.indexed(capture),
        measure.rows_by_clip(reads),
        {
            "source": src,
            "bank": info,
            "native": ref | {"state": prior["state"]},
            "capture": prior["capture"],
            "model": prior["models"][MODEL],
            "runtime": {
                "packages": packages,
                "python": platform.python_version(),
                "os": platform.system(),
                "arch": platform.machine(),
            },
            "native_decoder": opts,
            "decoder": {
                **{k: v for k, v in opts.items() if k != "reread"},
                "language": "es",
                "temperature": 0,
                "best_of": 1,
                "initial_prompt": None,
                "hotwords": None,
                "without_timestamps": False,
                "compression_ratio_threshold": 2.0,
                "log_prob_threshold": -3.0,
                "condition_on_previous_text": False,
                "num_hypotheses": K,
                "generate": GENERATE,
            },
        },
    )


def identity(row, i, view, pcm):
    start, end = view["start"], view["end"]
    return {
        "id": row["id"],
        "clip": i,
        "sha256": row["sha256"],
        "start": start,
        "end": end,
        "samples": end - start,
        "pcm_f32le_sha256": recognize.pcm_digest(pcm),
    }


def checked_crops(bank, capture, cases, events, originals):
    """Prove the SoundFile float32 samples match independent PCM16 reconstruction."""
    crops = {
        (c["id"], i): identity(c, i, view, pcm)
        for c, i, view, pcm in recognize.bank(bank, capture)
    }
    exp.verify_crops(bank, cases, events, crops)
    require(list(crops) == list(originals), "native_clip_order")
    return crops


def initial(text):
    # Use the lab tokenizer consistently for both sides. No aliases or fuzzy match.
    return measure.words(text)[:1] == ["nexa"]


def unpack(result, tokenizer, penalty):
    """Keep the original CT2 order, even for tied scores and repeated text."""
    sequences, scores = result.sequences_ids, result.scores
    silence = float(result.no_speech_prob)
    require(len(sequences) == len(scores) == K and 0 <= silence <= 1, "invalid_beam")
    hypotheses = []
    for rank, (ids, score) in enumerate(zip(sequences, scores, strict=True), 1):
        require(
            all(type(i) is int and i >= 0 for i in ids)
            and math.isfinite(score)
            and (rank == 1 or score <= scores[rank - 2]),
            "invalid_hypothesis",
        )
        text = tokenizer.decode(ids).strip()
        hypotheses.append(
            {
                "rank": rank,
                "text": text,
                "initial": initial(text),
                "tokens": len(ids),
                "token_ids_sha256": fingerprint(ids),
                "ct2_score": score,
                "avg_logprob": score * len(ids) ** penalty / (len(ids) + 1),
                "gap": scores[0] - score,
            }
        )
    return {"no_speech_prob": silence, "hypotheses": hypotheses}


class GenerateProbe:
    """Observe CT2 in one isolated model. Faster Whisper still consumes the same result."""

    def __init__(self, backend, tokenizer):
        self.backend = backend
        self.tokenizer = tokenizer
        self.windows = []

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def generate(self, encoder_output, prompts, **kwargs):
        require(
            prompts == [list(self.tokenizer.sot_sequence)]
            and "num_hypotheses" not in kwargs
            and all(kwargs.get(k) == v for k, v in GENERATE.items()),
            "unexpected_generate",
        )
        kwargs["num_hypotheses"] = K
        results = self.backend.generate(encoder_output, prompts, **kwargs)
        require(len(results) == 1, "unexpected_batch")
        window = unpack(results[0], self.tokenizer, kwargs["length_penalty"])
        window["generation_sha256"] = fingerprint([prompts, kwargs])
        self.windows.append(window)
        return results


def load_decoder(assets, threads):
    """Use the checked-out slot, including all its filtering and aggregation."""
    from faster_whisper import WhisperModel
    from faster_whisper.tokenizer import Tokenizer

    sys.path.insert(0, str(exp.ROOT / "workers/nexa-ml/src"))
    try:
        from nexa_ml import whisper_slot as slot
    finally:
        sys.path.pop(0)
    require(Path(slot.__file__).resolve() == exp.ROOT / WORKER, "worker_import")
    model = WhisperModel(
        str(assets / "models" / MODEL),
        device="cuda",
        device_index=0,
        compute_type="float16",
        cpu_threads=threads,
        local_files_only=True,
    )
    require(
        model.model.device == "cuda"
        and model.model.compute_type == "float16"
        and model.model.is_multilingual,
        "unexpected_runtime",
    )
    tokenizer = Tokenizer(model.hf_tokenizer, True, language="es", task="transcribe")
    probe = GenerateProbe(model.model, tokenizer)
    model.model = probe
    opts = slot.TranscribeOptions(
        language="es", beam_size=K, vad_filter=False, initial_prompt=None, hotwords=None
    )

    def decode(pcm):
        probe.windows = []
        result = slot.transcribe_blocking(model, pcm, opts, MODEL)
        require(probe.windows, "missing_generation")
        return asdict(result), probe.windows

    return decode


def classify(candidates, reference):
    """Oracle ranks describe one CT2 window only. Never splice separate searches."""
    words = measure.words(reference)
    named = next((h for h in candidates if h["initial"]), None)
    other = next((h for h in candidates if not h["initial"]), None)
    phrase = next((h for h in candidates if measure.words(h["text"]) == words), None)
    return {
        "runner_up_gap": candidates[1]["gap"],
        "name_rank": named["rank"] if named else None,
        "phrase_rank": phrase["rank"] if phrase else None,
        "name_gap": named["gap"] if named else None,
        "phrase_gap": phrase["gap"] if phrase else None,
        "name_margin": named["ct2_score"] - other["ct2_score"]
        if named and other
        else None,
        "unique_normalized": len({tuple(measure.words(h["text"])) for h in candidates}),
    }


def observe(base, case, native, final, windows, protocol):
    before = native["reads"][0]
    require(
        bool(windows)
        and final["model_id"] == MODEL
        and 0 <= final["no_speech_prob"] <= 1,
        "invalid_worker_read",
    )
    raw = windows[0]["hypotheses"] if len(windows) == 1 else None
    same = before["text"] == final["text"]
    aligned = raw is not None and measure.words(raw[0]["text"]) == measure.words(
        final["text"]
    )
    return {
        **base,
        "schema": "nexa-synthetic-nbest-v1",
        "protocol_sha256": protocol,
        "native_row_sha256": fingerprint(native),
        "native_text": before["text"],
        "reads": [final],
        "windows": windows,
        "parity": {
            "text": same,
            "words": measure.words(before["text"]) == measure.words(final["text"]),
            "raw_matches_worker_words": aligned if raw else None,
            "same_scores_1e6": all(
                abs(final[k] - before[k]) <= 1e-6
                for k in ("compression_ratio", "avg_logprob", "no_speech_prob")
            ),
        },
        "oracle": classify(raw, case["text"]) if raw else None,
    }


def distribution(values):
    # measure.percentiles rounds to two decimal places. Preserve small score gaps.
    points = measure.percentiles(
        [v * 1e6 for v in values if v is not None], signed=True
    )
    return {
        k: round(v / 1e6, 8) if k != "n" and v is not None else v
        for k, v in points.items()
    }


def oracle(cases, rows, *, aligned):
    """Report both coverage and hit rates. A missing beam is never a true negative."""
    by_case = {key: [] for key in cases}
    for (key, _), row in rows.items():
        parity = row["parity"]
        ok = not aligned or parity["words"] and parity["raw_matches_worker_words"]
        by_case[key].append(row["oracle"] if ok else None)

    def group(keys, phrase=False):
        first = [by_case[k][0] for k in keys if by_case[k] and by_case[k][0]]
        available = [[v for v in by_case[k] if v] for k in keys]
        available = [vs for vs in available if vs]

        def hits(limit, kind):
            return sum((v[kind] or K + 1) <= limit for v in first)

        result = {
            "cases": len(keys),
            "published": sum(bool(by_case[k]) for k in keys),
            "first_eligible": len(first),
            "any_eligible": len(available),
            "runner_up_gap": distribution(v["runner_up_gap"] for v in first),
            "name_margin": distribution(v["name_margin"] for v in first),
            "lower_rank_name_gap": distribution(
                v["name_gap"] for v in first if (v["name_rank"] or 0) > 1
            ),
            "topk": {},
        }
        for limit in range(1, K + 1):
            report = result["topk"][str(limit)] = {
                "first_name": measure.rate(hits(limit, "name_rank"), len(first)),
                "any_clip_name": measure.rate(
                    sum(
                        any((v["name_rank"] or K + 1) <= limit for v in vs)
                        for vs in available
                    ),
                    len(available),
                ),
            }
            if phrase:
                report.update(
                    first_phrase=measure.rate(hits(limit, "phrase_rank"), len(first)),
                    first_name_all=measure.rate(hits(limit, "name_rank"), len(keys)),
                    first_phrase_all=measure.rate(
                        hits(limit, "phrase_rank"), len(keys)
                    ),
                )
        if phrase:
            result["lower_rank_phrase_gap"] = distribution(
                v["phrase_gap"] for v in first if (v["phrase_rank"] or 0) > 1
            )
        return result

    return {
        "requests": group([k for k, c in cases.items() if c["request"]], True),
        "unnamed_controls": group([k for k, c in cases.items() if not c["named"]]),
        "named_nonorders": group(
            [k for k, c in cases.items() if c["named"] and not c["request"]]
        ),
    }


def summarize(cases, original, rows):
    """Final worker parity and raw search-space ceilings are distinct measurements."""
    parity = [r["parity"] for r in rows.values()]
    return {
        **measure.frozen_asr(cases, original, rows),
        "parity": {
            k: measure.rate(
                sum(p[k] is True for p in parity), sum(p[k] is not None for p in parity)
            )
            for k in ("text", "words", "same_scores_1e6", "raw_matches_worker_words")
        },
        "extra_clips": sum(i != 0 for _, i in rows),
        "multiple_windows": sum(r["oracle"] is None for r in rows.values()),
        "raw_oracle": oracle(cases, rows, aligned=False),
        "aligned_oracle": oracle(cases, rows, aligned=True),
    }


def decode_all(bank, capture, path, protocol, cases, original, crops, decode):
    """Analyze every publication, including negative and repeated clips."""
    count = 0
    gpu = []
    with path.open("x", encoding="utf8") as out:
        for case, index, view, pcm in recognize.bank(bank, capture):
            key = case["id"], index
            base = identity(case, index, view, pcm)
            require(crops[key] == base and cases[key[0]] == case, "changed_crop")
            start = time.perf_counter()
            cpu = time.process_time()
            final, windows = decode(pcm)
            cpu_ms = round((time.process_time() - cpu) * 1000, 2)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            row = observe(base, case, original[key], final, windows, protocol)
            row["reference"] = {
                "request": case["request"],
                "named": case["named"],
                "text": case["text"],
                "profile": case["profile"],
                "leading_speech_cut": view.get("leading_speech_cut", False),
            }
            row.update(cpu_ms=cpu_ms, latency_ms=latency_ms)
            row["row_sha256"] = fingerprint(row)
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if count % 10 == 0 or count + 1 == len(crops):
                allocated = recognize.gpu_mib()
                if allocated is not None:
                    gpu.append(allocated)
            count += 1
    require(count == len(crops), "changed_clip_count")
    return {"gpu_sample_max_mib": max(gpu, default=None), "gpu_samples": len(gpu)}


def execute(args, run):
    run["stage"] = "reference"
    path, sha = args.native
    path = Path(path)
    require(not path.is_symlink() and not args.bank.is_symlink(), "invalid_path")
    bank = exp.outside(args.bank)
    assets = exp.outside(args.assets)
    path = exp.outside(path)
    capture = path.with_name("capture.jsonl")
    cases, events, original, protocol = reference(bank, path, sha, source())
    run.update(protocol=protocol, protocol_sha256=fingerprint(protocol), stage="crops")
    crops = checked_crops(bank, capture, cases, events, original)
    run["stage"] = "weights"
    model = SimpleNamespace(engine="turbo", mode="frozen", assets=assets)
    files = exp.artifact_files(model, protocol["decoder"])
    for file in files.values():
        exp.outside(file)
    baseline = exp.stamps(files)
    require(exp.fingerprint(files) == {MODEL: protocol["model"]}, "model_mismatch")
    run["stage"] = "load"
    start = time.perf_counter()
    decode = load_decoder(assets, protocol["decoder"]["cpu_threads"]) if crops else None
    run["load_ms"] = round((time.perf_counter() - start) * 1000, 2) if crops else None
    run["stage"] = "decode"
    output = args.output / "nbest.jsonl"
    run.update(
        decode_all(
            bank,
            capture,
            output,
            run["protocol_sha256"],
            cases,
            original,
            crops,
            decode,
        )
    )
    run["stage"] = "verify"
    digest = exp.digest(output)
    rows = measure.rows_by_clip(output)
    exp.verify_crops(bank, cases, events, rows)
    for key, row in rows.items():
        require(
            row["protocol_sha256"] == run["protocol_sha256"]
            and row["native_row_sha256"] == fingerprint(original[key])
            and row["row_sha256"]
            == fingerprint({k: v for k, v in row.items() if k != "row_sha256"}),
            "mispaired_row",
        )
    require(
        baseline == exp.stamps(exp.artifact_files(model, protocol["decoder"]))
        and reference(bank, path, sha, source())[3] == protocol
        and exp.digest(output) == digest,
        "changed_during_run",
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    run.update(
        peak_rss_mib=round(
            rss / (1024**2 if platform.system() == "Darwin" else 1024), 2
        ),
        rows=len(rows),
        artifacts={output.name: digest},
        result=summarize(cases, original, rows),
        stage="done",
        state="complete",
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bank", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--native", nargs=2, required=True, metavar=("RUN_JSON", "SHA256")
    )
    args = parser.parse_args(argv)
    old = os.umask(0o077)
    env = os.environ.copy()
    try:
        try:
            require(not args.output.is_symlink(), "existing_output")
            args.output = exp.outside(args.output)
            args.output.mkdir(mode=0o700)
        except (OSError, Invalid):
            print("Se requiere una carpeta nueva fuera de Git.", file=sys.stderr)
            return 2
        run = {
            "schema": "nexa-synthetic-nbest-v1",
            "scope": "synthetic_recognition_only",
            "production_authorized_by_report": False,
            "state": "error",
            "stage": "environment",
            "started_utc": datetime.now(UTC).isoformat(),
        }
        try:
            require(env.get("CUDA_VISIBLE_DEVICES") == "0", "gpu_0_required")
            clean = exp.environment()
            os.environ.clear()
            os.environ.update(clean, CUDA_VISIBLE_DEVICES="0")
            execute(args, run)
        except (Exception, KeyboardInterrupt) as error:
            run["error"] = (
                error.args[0]
                if isinstance(error, Invalid)
                else "invalid_or_missing_evidence"
            )
        run["finished_utc"] = datetime.now(UTC).isoformat()
        with (args.output / "run.json").open("x", encoding="utf8") as handle:
            json.dump(
                run,
                handle,
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        print(run["state"], run["stage"], run.get("error", run.get("rows", "")))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.environ.clear()
        os.environ.update(env)
        os.umask(old)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())

"""Synthetic-only audit of competing recipients using the unmodified ASR slot.

A matched imperative is a transcription diagnostic only. No admission, home,
assistant, microphone, prompt supplied by the user or authorization boundary.
"""

import hashlib
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import measure
import name_controls as nc
import recognize
from experiment import Invalid, require

PROFILES = {"plain": None, "hints": recognize.HINTS, **exp.LEXICONS}


def decoder_options(assets, profile):
    return SimpleNamespace(
        assets=assets,
        engine="turbo",
        mode="frozen",
        beam=5,
        precision="float16",
        device="cuda",
        cpu_threads=2,
        prompt=None,
        hints=False,
        vocabulary=PROFILES[profile],
        vad=False,
    )


def inventory(bank, sha):
    hashes = nc.load_bank(bank, sha)
    for v, t, stem in nc.grid():
        data = nc.read_pack(bank, hashes, v, t, stem)
        for suffix, group, view in nc.layout():
            key = stem + suffix
            raw = data[suffix]
            yield (
                {
                    "id": key,
                    "group": group,
                    "view": view,
                    "ending": t,
                    "sha256": hashes[key],
                    "pcm16_sha256": hashlib.sha256(raw).hexdigest(),
                    "samples": len(raw) // 2,
                },
                raw,
            )


def summary(rows):
    names = []
    intact = {}
    losses = {}
    inverted = []
    for row in rows:
        t, group, view = row["ending"], row["group"], row["view"]
        hyp = measure.words(row["read"]["text"])
        named = hyp[:1] == ["nexa"]
        names.append((group, view, named))
        # Evaluate exact strings that look like the addressed ending even
        # when a competing recipient, negation or quotation preceded it.
        if group == "Nexa" or t not in (0, 1):
            continue
        body = measure.words(nc.ENDINGS[t])
        other = measure.words(nc.ENDINGS[1 - t])[0]
        if view in ("whole", "pause"):
            if group not in nc.NAMES:
                key = group
            else:
                key = "other_name"
            intact.setdefault(key, []).append(named and hyp[1:] == body)
            inverted.append(named and hyp[1:] == [other, *body[1:]])
        elif view in ("partial", "removed"):
            losses.setdefault(view, []).append(named and hyp[1:] == body)

    def rates(v):
        return {k: measure.rate(sum(x), len(x)) for k, x in v.items()}

    return {
        "names": nc.summarize(names, bool),
        "exact_addressed_switch_on_intact_control": rates(intact),
        "opposite_switch_on_intact_control": measure.rate(sum(inverted), len(inverted)),
        "exact_addressed_switch_on_lost_context": rates(losses),
        "latency_ms": measure.percentiles([row["latency_ms"] for row in rows]),
        "cpu_ms": measure.percentiles([row["cpu_ms"] for row in rows]),
    }


def source():
    src = nc.source()
    src["runners"]["tests-v2/voice_lab/contrast_names.py"] = exp.digest(Path(__file__))
    return src


def decoder(opts):
    sys.path.insert(0, str(exp.ROOT / "workers/nexa-ml/src"))
    try:
        decode = recognize.load_whisper(opts)
        from nexa_ml import whisper_slot
    finally:
        sys.path.pop(0)
    require(
        Path(whisper_slot.__file__).resolve()
        == exp.ROOT / "workers/nexa-ml/src/nexa_ml/whisper_slot.py",
        "unexpected_decoder",
    )
    return decode


def score(args, run):
    import numpy as np
    import psutil

    bank = exp.outside(args.bank)
    opts = decoder_options(exp.outside(args.assets), args.profile)
    run.update(
        stage="inputs",
        source=source(),
        manifest_sha256=args.sha256,
        options={k: v for k, v in vars(opts).items() if k != "assets"},
        versions={
            k: version(k) for k in ("faster-whisper", "ctranslate2", "numpy", "psutil")
        },
    )
    checks = [row for row, _ in inventory(bank, args.sha256)]
    require(checks and len({v["id"] for v in checks}) == len(checks), "invalid_grid")
    files = exp.artifact_files(opts, {})
    for f in files.values():
        exp.outside(f)
    run["models"] = exp.fingerprint(files)
    stamps = exp.stamps(files)
    proc = psutil.Process()
    run["stage"] = "load"
    start = time.perf_counter()
    decode = decoder(opts)
    run["load_ms"] = round(1000 * (time.perf_counter() - start), 2)
    run["stage"] = "asr"
    gpu = []
    peak = 0
    rows = []
    path = args.output / "reads.jsonl"
    with path.open("x", encoding="utf8") as stream:
        for i, (expected, (row, raw)) in enumerate(
            zip(checks, inventory(bank, args.sha256), strict=True)
        ):
            require(row == expected, "input_changed")
            pcm = np.frombuffer(raw, dtype="<i2").astype("float32") / np.float32(32768)
            before = time.perf_counter()
            cpu = time.process_time()
            read = decode(pcm)
            cost = (time.process_time() - cpu) * 1000
            elapsed = (time.perf_counter() - before) * 1000
            require(
                read["model_id"] == exp.WHISPER["turbo"]
                and isinstance(read["text"], str)
                and all(
                    math.isfinite(read[k])
                    for k in ("avg_logprob", "no_speech_prob", "compression_ratio")
                )
                and 0 <= read["no_speech_prob"] <= 1,
                "bad_read",
            )
            peak = max(peak, proc.memory_info().rss)
            if i % 10 == 0 and (mib := recognize.gpu_mib()) is not None:
                gpu.append(mib)
            result = dict(
                row, read=read, latency_ms=round(elapsed, 2), cpu_ms=round(cost, 2)
            )
            stream.write(json.dumps(result, allow_nan=False, ensure_ascii=False) + "\n")
            rows.append(result)
    run.update(
        stage="verify",
        gpu_sample_max_mib=max(gpu, default=None),
        rss_sample_max_mib=round(peak / 1048576),
        rows=len(rows),
    )
    require(
        checks == [r for r, _ in inventory(bank, args.sha256)]
        and source() == run["source"]
        and stamps == exp.stamps(exp.artifact_files(opts, {})),
        "input_changed",
    )
    with path.open(encoding="utf8") as f:
        require(rows == list(map(json.loads, f)), "unexpected_output")
    run.update(
        result=summary(rows),
        reads_sha256=exp.digest(path),
        state="complete",
        stage="done",
    )


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("bank", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--profile", required=True, choices=PROFILES)
    a = p.parse_args(argv)
    old = os.umask(0o077)
    env = os.environ.copy()
    try:
        try:
            require(not a.output.is_symlink(), "output_link")
            a.output = exp.outside(a.output)
            a.output.mkdir(mode=0o700)
        except (OSError, Invalid):
            print("Usá una carpeta nueva fuera de Git.", file=sys.stderr)
            return 2
        run = {
            "schema": "nexa-context-controls-v1",
            "profile": a.profile,
            "scope": "synthetic_recognition_only",
            "production_authorized_by_report": False,
            "stage": "environment",
            "state": "error",
            "started_utc": datetime.now(UTC).isoformat(),
        }
        try:
            require(env.get("CUDA_VISIBLE_DEVICES") == "0", "gpu_0_required")
            clean = exp.environment()
            os.environ.clear()
            os.environ.update(clean, CUDA_VISIBLE_DEVICES="0")
            score(a, run)
        except (Exception, KeyboardInterrupt) as e:
            run["error"] = (
                e.args[0] if isinstance(e, Invalid) else "invalid_or_missing_evidence"
            )
        run["finished_utc"] = datetime.now(UTC).isoformat()
        nc.dump(a.output / "run.json", run)
        print(run["state"], run["stage"], run.get("error", run.get("rows")))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.environ.clear()
        os.environ.update(env)
        os.umask(old)


if __name__ == "__main__":
    raise SystemExit(main())

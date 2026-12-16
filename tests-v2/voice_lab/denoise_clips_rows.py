"""Generate paired DN1 reads or independently rebuild their DSP on CPU."""

import hashlib
import json
import math
import time

import denoise_clips_dsp as dsp
import denoise_clips_score as score
import experiment as exp
import measure
import phase_repeat_inputs as inputs
import rate_views as rate
import recognize
from experiment import require
from nbest import fingerprint

SCHEMA = "nexa-synthetic-denoise-clips-v1"
ARMS = ("neutral", "dn1")
TIMES = ("prepare_ms", "decode_ms", "latency_ms", "cpu_ms")
STRIDE = 10


def order(index):
    return list(ARMS if index % 2 == 0 else reversed(ARMS))


def header(split, index, ref, pin):
    return dict(
        schema=SCHEMA,
        split=split,
        index=index,
        protocol_sha256=pin,
        order=order(index),
        input={k: v for k, v in ref.items() if k != "neutral"},
        archive=rate.check_read(ref["neutral"]),
    )


def timed(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def check_read(view):
    read = rate.check_read(view)["read"]
    required = {
        "text",
        "avg_logprob",
        "compression_ratio",
        "no_speech_prob",
        "model_id",
    }
    require(
        set(read) in (required, required | {"latency_ms"})
        and timed(read.get("latency_ms", 0))
        and all(timed(view[k]) for k in TIMES)
        and view["latency_ms"] == round(view["prepare_ms"] + view["decode_ms"], 3),
        "invalid_observation",
    )
    return {key: view[key] for key in ("read", *TIMES)}


def infer(pcm, arm, decode):
    start, cpu = time.perf_counter(), time.process_time()
    audio, overflow = dsp.prepare(pcm, arm)
    prepare_ms = round(1000 * (time.perf_counter() - start), 3)
    cost = time.process_time() - cpu
    stats = dsp.describe(audio, overflow)
    require(len(audio) == len(pcm), "changed_length")
    start, cpu = time.perf_counter(), time.process_time()
    read = decode(audio)
    decode_ms = round(1000 * (time.perf_counter() - start), 3)
    cost += time.process_time() - cpu
    require(recognize.pcm_digest(audio) == stats["pcm_f32le_sha256"], "changed_view")
    view = dict(
        signal=stats,
        read=read,
        prepare_ms=prepare_ms,
        decode_ms=decode_ms,
        latency_ms=round(prepare_ms + decode_ms, 3),
        cpu_ms=round(1000 * cost, 3),
    )
    check_read(view)
    return view


def inventory(reference, split):
    entries, expected, info, _ = reference
    require(
        len(expected) == info["rows"] == inputs.COUNTS[split]
        and len({(r["id"], r["clip"]) for r in expected}) == len(expected)
        and fingerprint(expected) == info["inputs_sha256"],
        "wrong_inventory",
    )
    for i, ((item, pcm), ref) in enumerate(zip(entries(), expected, strict=True)):
        require(
            fingerprint(item) == fingerprint(ref)
            and item["id"].startswith(split + "-")
            and len(pcm) == item["samples"]
            and recognize.pcm_digest(pcm) == item["pcm_f32le_sha256"],
            "changed_input",
        )
        yield i, ref, pcm


def generate(path, split, reference, pin, decode):
    digest = hashlib.sha256()
    with path.open("xb") as out:
        for i, ref, pcm in inventory(reference, split):
            row = header(split, i, ref, pin)
            views = {key: infer(pcm, key, decode) for key in row["order"]}
            require(
                views["neutral"]["signal"]["pcm_f32le_sha256"]
                == recognize.pcm_digest(pcm)
                == ref["pcm_f32le_sha256"],
                "changed_neutral",
            )
            row["views"] = views
            row["changes"] = score.deltas(row)
            row["gpu_mib"] = recognize.gpu_mib() if i % STRIDE == 0 else None
            row["row_sha256"] = fingerprint(row)
            raw = (json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n").encode()
            digest.update(raw)
            out.write(raw)
            if (i + 1) % 50 == 0:
                print(split, i + 1, inputs.COUNTS[split], flush=True)
    return digest.hexdigest()


def rebuild(row, split, i, ref, pcm, pin):
    require(row.pop("row_sha256") == fingerprint(row), "wrong_row_hash")
    actual = row["views"]
    require(list(actual) == order(i), "wrong_order")
    views = {}
    for key in order(i):
        audio, overflow = dsp.prepare(pcm, key)
        views[key] = check_read(actual[key]) | {"signal": dsp.describe(audio, overflow)}
    gpu = row["gpu_mib"]
    require(
        gpu is None or (i % STRIDE == 0 and type(gpu) is int and gpu >= 0),
        "invalid_memory",
    )
    expected = header(split, i, ref, pin) | dict(views=views, gpu_mib=gpu)
    expected["changes"] = score.deltas(expected)
    require(fingerprint(row) == fingerprint(expected), "mispaired_row")
    return expected


def replay(path, split, reference, pin, digest):
    require(not path.is_symlink() and exp.digest(path) == digest, "changed_grid")
    rows = []
    with path.open(encoding="utf8") as f:
        for line, (i, ref, pcm) in zip(f, inventory(reference, split), strict=True):
            rows.append(rebuild(inputs.parse(line), split, i, ref, pcm, pin))
    require(
        len(rows) == inputs.COUNTS[split]
        and not path.is_symlink()
        and exp.digest(path) == digest,
        "incomplete_grid",
    )
    return dict(
        rows=len(rows),
        views_sha256=digest,
        gpu_sample_max_mib=max(
            (r["gpu_mib"] for r in rows if r["gpu_mib"] is not None), default=None
        ),
        timing={
            key: {
                t: measure.percentiles([r["views"][key][t] for r in rows])
                for t in TIMES
            }
            for key in ARMS
        },
        **score.summarize(rows, reference[3]),
    )

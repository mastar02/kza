"""Closed synthetic worker rows with no audio or reference text in the files."""

import json
import math
from pathlib import Path

import decoder_time_inputs as inputs
import decoder_time_score as score
import experiment as exp
import phase_repeat as phase
import phase_repeat_inputs as inventory
import phase_repeat_score as paired
import rate_views as rate
import recognize
import signal_views
from experiment import require
from nbest import fingerprint

SCHEMA = "nexa-synthetic-decoder-time-v1"


def duration(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def check(view: dict) -> None:
    rate.check_read(view)
    read = view["read"]
    require(
        view.keys() == {"read", *score.TIMES}
        and all(duration(view[k]) for k in score.TIMES)
        and abs(view["prepare_ms"] + view["decode_ms"] - view["latency_ms"]) < 0.0011
        and read.keys() == {"text", "model_id", "latency_ms", *paired.SCORES}
        and type(read["latency_ms"]) is int
        and read["latency_ms"] >= 0
        and read["compression_ratio"] >= 0
        and all(abs(read[k]) <= float.fromhex("0x1.fffffep127") for k in paired.SCORES),
        "bad_observation",
    )
    read["text"].encode("utf8")


def infer(pcm, raw: str, decode) -> dict:
    # The inherited neutral reader creates a fresh copy and checks both hashes.
    view = phase.neutral(pcm, raw, decode)
    result = {k: view[k] for k in ("read", *score.TIMES)}
    check(result)
    return result


def warmup(decoders: dict) -> None:
    import numpy as np

    for i, size in enumerate(phase.WARMUP):
        pcm = np.zeros(size, dtype=np.float32)
        digest = recognize.pcm_digest(pcm)
        for key in inputs.order(i, []):
            infer(pcm, digest, decoders[key])


def entries(ref: tuple):
    stream, expected, _, _ = ref
    for i, ((item, pcm), frozen) in enumerate(zip(stream(), expected, strict=True)):
        signal_views.pcm_units(pcm)
        require(
            fingerprint(item) == fingerprint(frozen)
            and item["samples"] == len(pcm)
            and item["pcm_f32le_sha256"] == recognize.pcm_digest(pcm),
            "changed_input",
        )
        yield i, item, pcm


def record(split, i, item, order, pin, views, gpu):
    """Select by an allowlist so later readers cannot leak extra input fields."""
    require(
        list(views) == order
        and (gpu is None or (i % 10 == 0 and type(gpu) is int and gpu >= 0)),
        "unexpected_series",
    )
    for view in views.values():
        check(view)
    identity = (
        "id",
        "clip",
        "samples",
        "sha256",
        "pcm_f32le_sha256",
        "original_row_sha256",
    )
    if split != "controls":
        identity += ("start", "end")
    row = dict(
        schema=SCHEMA,
        split=split,
        index=i,
        protocol_sha256=pin,
        **{k: item[k] for k in identity},
        order=order,
        views=views,
        gpu_mib=gpu,
    )
    row["row_sha256"] = fingerprint(row)
    return row


def write(path: Path, ref: tuple, pin: str, decoders: dict) -> str:
    split = path.stem
    repeated = inputs.repeats(split)
    with path.open("x", encoding="utf8") as out:
        for i, item, pcm in entries(ref):
            digest = item["pcm_f32le_sha256"]
            order = inputs.order(i, repeated)
            views = {k: infer(pcm, digest, decoders[k[0]]) for k in order}
            require(recognize.pcm_digest(pcm) == digest, "mutated_input")
            gpu = recognize.gpu_mib() if i % 10 == 0 else None
            row = record(split, i, item, order, pin, views, gpu)
            out.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                print(split, i + 1, len(ref[1]), flush=True)
    return exp.digest(path)


def replay(path: Path, digest: str, ref: tuple, pin: str) -> dict:
    """Reattach reference and archived read in memory only, recompute all outcomes."""
    split = path.stem
    repeated = inputs.repeats(split)
    require(
        not path.is_symlink()
        and exp.outside(path).is_file()
        and exp.digest(path) == digest,
        "changed_jsonl",
    )
    rows = []
    with path.open(encoding="utf8") as stream:
        for line, (i, item, _) in zip(stream, entries(ref), strict=True):
            raw = inventory.parse(line)
            expected = record(
                split,
                i,
                item,
                inputs.order(i, repeated),
                pin,
                raw["views"],
                raw["gpu_mib"],
            )
            require(fingerprint(raw) == fingerprint(expected), "wrong_row")
            rows.append(expected | {"input": item, "archive": item["neutral"]})
    require(exp.digest(path) == digest, "changed_during_verify")
    return dict(rows_sha256=digest, **score.summarize(split, rows, ref[3]))

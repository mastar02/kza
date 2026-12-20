"""WT102-D. One ordinary KZA command read per unique synthetic waveform.

The caller authenticates the model, device environment and PCM inventory.
Only the effective traversal is returned. Never sort the keys or pad audio.
Worker time is the slot's integer milliseconds. Both outer nanosecond clocks
enclose transcribe_blocking (including lazy segment iteration), not loading,
catalog checks or row serialization. CPU time is process-wide. A returned
string, even a nonempty one, carries no evidence about decoder EOS.
"""

import hashlib
import time
from types import SimpleNamespace

import numpy as np

import decoder_time_inputs as dt
from experiment import Invalid, require
import factor_reads as factor
import nbest
from voice_design_words import _valid_text

_WORKER = "85e2a97fc40e04f97124911e4af063e4b209dae5c1eda94f45dfe5203e665461"
_FIELDS = {"key", "samples", "text", *factor.SCORES, "worker_ms", "wall_ns", "cpu_ns"}


def _signal(key, x):
    require(
        type(key) is str
        and type(x) is np.ndarray
        and x.dtype.str == "<f4"
        and x.dtype.metadata is None
        and x.ndim == 1
        and 1 <= x.size <= 112000
        and x.flags.c_contiguous
        and not x.flags.writeable
        and -1 <= x.min()
        and x.max() <= 1
        and hashlib.sha256(x).hexdigest() == key,
        "wt102_pcm",
    )


def _plan(pcm, order):
    require(type(order) is str and order in ("forward", "reverse"), "wt102_order")
    require(type(pcm) is dict and 1 <= len(pcm) <= 4608, "wt102_inventory")
    items = tuple(pcm.items())
    for key, x in items:
        _signal(key, x)
    return items if order == "forward" else items[::-1]


def _scores(item):
    scores = {k: factor._wire(item[k]) for k in factor.SCORES}
    require(
        item["compression_ratio"] >= 0
        and item["avg_logprob"] <= 0
        and 0 <= item["no_speech_prob"] <= 1,
        "wt102_scores",
    )
    return scores


def _check(row, key, x):
    require(
        type(row) is dict
        and row.keys() == _FIELDS
        and all(type(k) is str for k in row)
        and type(row["key"]) is str
        and row["key"] == key
        and type(row["samples"]) is int
        and row["samples"] == x.size
        and _valid_text(row["text"]),
        "wt102_row",
    )
    require(all(row[k] == v for k, v in _scores(row).items()), "wt102_wire")
    worker, wall, cpu = row["worker_ms"], row["wall_ns"], row["cpu_ns"]
    require(
        type(wall) is type(cpu) is type(worker) is int
        and 0 < wall < 2**63
        and 0 <= cpu < 2**63
        and 0 <= worker < 2**32
        # FA1's one microsecond tolerance between the nested clocks.
        and worker * 1_000_000 <= wall + 1000,
        "wt102_clock",
    )


def validate(rows, pcm, order):
    """Check a complete, already decoded traversal. No engine or worker needed."""
    plan = _plan(pcm, order)
    require(type(rows) is list and len(rows) == len(plan), "wt102_count")
    for row, (key, x) in zip(rows, plan, strict=True):
        _check(row, key, x)
    return rows


def _engine(model):
    engine = model.model
    require(
        engine.device == "cuda"
        and engine.compute_type == "float16"
        and engine.is_multilingual is True
        and engine.device_index == [0]
        and type(engine.device_index[0]) is int,
        "wt102_engine",
    )
    return engine


def _decoder(model):
    # DT1 A checks the exact worker kwargs, argument identity, call count,
    # default timestamps and effective Spanish. Time just the real slot call.
    require(nbest.fingerprint(dt.WORKER) == _WORKER, "wt102_options")
    slot = factor._worker()
    timing = {}
    calls = 0

    def timed(*args):
        nonlocal calls
        calls += 1
        # Count attempts even when the slot fails before returning its clock.
        require(calls == 1, "wt102_call")
        start = time.perf_counter_ns()
        cpu = time.process_time_ns()
        result = slot.transcribe_blocking(*args)
        used = time.process_time_ns() - cpu
        wall = time.perf_counter_ns() - start
        timing.update(cpu_ns=used, wall_ns=wall)
        return result

    proxy = SimpleNamespace(
        TranscribeOptions=slot.TranscribeOptions, transcribe_blocking=timed
    )
    decode = dt.decoders(model, proxy)["A"]

    def invoke(x):
        nonlocal calls
        calls = 0
        timing.clear()
        try:
            result = decode(x)
        except Exception:
            # Never forward arbitrary model exceptions, paths or decoded text.
            raise Invalid("wt102_call") from None
        require(
            calls == 1 and timing and result["model_id"] == nbest.MODEL, "wt102_worker"
        )
        return dict(
            text=result["text"],
            **_scores(result),
            worker_ms=result["latency_ms"],
            **timing,
        )

    return invoke


def read(model, pcm, order):
    """Decode exactly once per key or raise Invalid without a partial result."""
    plan = _plan(pcm, order)
    try:
        engine = _engine(model)
        decode = _decoder(model)
        rows = []
        for key, x in plan:
            require(pcm.get(key) is x and _engine(model) is engine, "wt102_changed")
            _signal(key, x)
            row = dict(key=key, samples=x.size, **decode(x))
            _signal(key, x)
            _check(row, key, x)
            rows.append(row)
        require(
            _engine(model) is engine and all(pcm.get(k) is x for k, x in plan),
            "wt102_changed",
        )
    except Invalid:
        raise
    except Exception:
        raise Invalid("wt102_read") from None
    # Recheck order and earlier inputs after lazy work on later signals.
    return validate(rows, pcm, order)

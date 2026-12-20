"""FT64-V. Reconcile one serial synthetic COMMAND pass, without running a model.

The caller authenticates the ordered inputs, worker identity and sealed record.
Bind each RPC by arrival index, even for identical waveforms or an empty read.
A missing or failed call invalidates the pass. Only readings contain text.

Nearest-rank service times cover the handler. Client wall and process CPU
cover the await. A multithreaded process can use more CPU time than wall time.
Resource totals include startup, warmup, sampling and shutdown. GPU extrema
use only the checks after warmup. Process memory can be unobserved.
"""

from collections import defaultdict

import numpy as np

import delivery_echo
from delivery_signals import NAMES
from experiment import Invalid, require
from factor_reads import _budget
from hybrid_run import encode, sha
from journey_effects_house import fields, string
import journey_join as rpc
from voice_design_capture import BAD


def _server(snapshot, identity, n):
    # _server validates each _server_call, including index, COMMAND options,
    # result wire representation, elapsed time and the separate warmup.
    grouped = rpc._server(snapshot)
    fields(
        identity,
        "model_id device compute_type weights environment packages sources "
        "slot max_pending vad_filter language default_beam max_audio_seconds",
    )
    require(
        encode(snapshot["identity"]) == encode(identity)
        and identity["slot"] == "stt-command"
        and identity["device"] == "cuda:0"
        and identity["compute_type"] == "float16"
        and identity["language"] == "es"
        and identity["vad_filter"] is False
        and type(identity["default_beam"]) is int
        and 1 <= identity["default_beam"] <= 10
        and type(identity["max_pending"]) is int
        and 1 <= identity["max_pending"] <= 256
        and type(identity["max_audio_seconds"]) is float
        and 1.0 <= identity["max_audio_seconds"] <= 600.0
        and snapshot["load_ns"] > 0
        and snapshot["inflight"] == 0
        and len(snapshot["calls"]) == snapshot["counts"]["ok"] == n,
        "ft64v_server",
    )
    warm = snapshot["warmup"]
    require(
        warm["worker_ms"] < 2**32
        and warm["avg_logprob"] <= 0 <= warm["compression_ratio"]
        and 0 <= warm["no_speech_prob"] <= 1,
        "ft64v_warmup",
    )
    # Group membership alone could silently accept a permutation.
    ordered = [None] * n
    for request, calls in grouped.items():
        for index, result in calls:
            ordered[index] = request, result
    return ordered


def _call(job, client, wire, service_ns, limit, names=NAMES):
    require(type(job) is tuple and len(job) == 3, "ft64v_job")
    key, view, pcm = job
    fields(client, "id view pcm_sha256 samples read worker_ms wall_ns cpu_ns")
    require(
        string(key)
        and type(view) is str
        and view in names
        and type(client["id"]) is type(client["view"]) is str
        and (client["id"], client["view"]) == (key, view)
        and type(pcm) is np.ndarray
        and pcm.ndim == 1
        and pcm.dtype == np.dtype("<f4")
        and pcm.dtype.metadata is None
        and pcm.flags.c_contiguous
        and not pcm.flags.writeable
        and type(pcm.base) is bytes
        and len(pcm.base) == pcm.nbytes
        and type(client["samples"]) is int
        and 0 < client["samples"] == pcm.size <= limit
        and np.isfinite(pcm).all()
        and np.abs(pcm).max() <= 1.0
        and rpc._digest(client["pcm_sha256"])
        and client["pcm_sha256"] == sha(pcm)
        and wire[0] == (client["pcm_sha256"], pcm.size),
        "ft64v_request",
    )
    read, ms = client["read"], client["worker_ms"]
    fields(read, "text avg_logprob compression_ratio no_speech_prob")
    # Both endpoints are Python. Require exact protobuf f32, including -0.0.
    require(
        rpc._uint(ms)
        and ms < 2**32
        and rpc._uint(client["wall_ns"])
        and client["wall_ns"] >= service_ns
        and rpc._uint(client["cpu_ns"])
        and type(read["text"]) is str
        and wire[1] == (sha(read["text"].encode()), ms, rpc._quality(read, True)),
        "ft64v_result",
    )
    return delivery_echo._read(read)


def _distribution(values):
    ordered = sorted(values)
    return dict(
        sum=sum(ordered),
        max=ordered[-1],
        **{f"p{p}": ordered[(len(ordered) * p - 1) // 100] for p in (50, 95, 99)},
    )


def _summary(points):
    return dict(
        n=len(points),
        empty=sum(p["empty"] for p in points),
        samples=sum(p["samples"] for p in points),
        **{
            k: _distribution(p[k] for p in points)
            for k in ("wall_ns", "cpu_ns", "service_ns", "worker_ms")
        },
    )


def _resources(resources, snapshot, total):
    fields(
        resources,
        "calls before_load gpu_samples process_gpu_mib elapsed_ns cpu_ns peak_rss_kib",
    )
    pre, checks, memory = (
        resources[k] for k in ("before_load", "gpu_samples", "process_gpu_mib")
    )
    load, warm = snapshot["load_ns"], snapshot["warmup"]["elapsed_ns"]
    elapsed, cpu, rss = (resources[k] for k in ("elapsed_ns", "cpu_ns", "peak_rss_kib"))
    require(
        rpc._uint(resources["calls"])
        and resources["calls"] == total["n"]
        and rpc._uint(elapsed)
        and elapsed >= load + warm + total["wall_ns"]["sum"]
        and rpc._uint(cpu)
        and cpu >= total["cpu_ns"]["sum"]
        and rpc._uint(rss)
        and rss > 0
        and type(checks) is type(memory) is list
        and len(checks) == len(memory) == 1 + (total["n"] + 31) // 32
        and all(m is None or rpc._uint(m) for m in memory),
        "ft64v_resources",
    )
    _budget(pre, True)
    for check in checks:
        _budget(check, False)
    observed = [m for m in memory if m is not None]
    return dict(
        elapsed_ns=elapsed,
        cpu_ns=cpu,
        load_ns=load,
        warmup_ns=warm,
        peak_rss_kib=rss,
        gpu=dict(
            checks=len(checks),
            preflight_free_mib=pre[0],
            min_free_mib=min(c[0] for c in checks),
            max_temp_c=max(c[1] for c in checks),
            max_busy_pct=max(c[2] for c in checks),
            process_samples=len(observed),
            process_peak_mib=max(observed, default=None),
        ),
    )


def verify(jobs, record, identity):
    """Return insertion-ordered per-case reads and aggregate, text-free metrics."""
    return _verify(jobs, record, identity, NAMES)


def _verify(jobs, record, identity, names):
    try:
        fields(record, "server client resources")
        server, client = record["server"], record["client"]
        require(
            type(jobs) is type(client) is list
            and 1 <= len(jobs) == len(client) <= 312 * len(names),
            "ft64v_schedule",
        )
        ordered = _server(server, identity, len(jobs))
        limit = int(identity["max_audio_seconds"] * 16000)
        readings, points, views = {}, [], defaultdict(list)
        for job, row, wire, call in zip(
            jobs, client, ordered, server["calls"], strict=True
        ):
            elapsed = call["elapsed_ns"]
            read = _call(job, row, wire, elapsed, limit, names)
            key, view, _ = job
            case = readings.setdefault(key, {})
            require(view not in case, "ft64v_duplicate")
            case[view] = read
            point = dict(
                empty=not read["text"].strip(),
                samples=row["samples"],
                service_ns=elapsed,
                wall_ns=row["wall_ns"],
                cpu_ns=row["cpu_ns"],
                worker_ms=row["worker_ms"],
            )
            points.append(point)
            views[view].append(point)
        total = _summary(points)
        return readings, dict(
            all=total,
            by_view={v: _summary(group) for v, group in views.items()},
            **_resources(record["resources"], server, total),
        )
    except BAD:
        raise Invalid("ft64v_invalid") from None

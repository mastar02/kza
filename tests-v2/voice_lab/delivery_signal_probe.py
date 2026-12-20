"""FT64-R. One offline FJ2 COMMAND slot for an ordered synthetic BA1 batch.

The caller binds the jobs to delivery_signals.load. This layer freezes the
schedule before loading, preserves even identical or silent views and makes
one RPC per job. Only the isolated FJ1-R service performs warmup and unload.

Totals cover preflight through teardown. Per-RPC CPU is process time, shared
by both ends of the local socket. It excludes sampling and request creation.
GPU samples follow warmup, each 32 calls and the last partial block. Process
GPU usage may be unavailable (None), never inferred from device-wide usage.
"""

from pathlib import Path
import re
import resource
import sys
import tempfile
import time

import grpc
import numpy as np

from delivery_echo import _read
from delivery_signals import NAMES
from experiment import Invalid, require
import factor_reads
import journey_asr
from journey_run import check_calls
import recognize
from verifier_io import sha

_EXTRA = dict(
    left160=2560, left320=5120, both160=5120, both320=10240, level_both160=5120
)
_ID = re.compile(r"(?:tune|guard|holdout)-[0-9]-[0-9]{3}-[0-9]")


def _plan(jobs):
    return _plan_views(jobs, NAMES, _EXTRA)


def _plan_views(jobs, names, extra):
    """Freeze a protocol's schedule before an async load can yield."""
    require(type(jobs) is list and 1 <= len(jobs) <= 312 * len(names), "ft64r_jobs")
    seen, sizes, schedule = set(), {}, []
    for job in jobs:
        require(type(job) is tuple and len(job) == 3, "ft64r_job")
        key, view, pcm = job
        require(
            type(key) is str
            and _ID.fullmatch(key)
            and type(view) is str
            and view in names
            and (key, view) not in seen,
            "ft64r_position",
        )
        seen.add((key, view))
        require(
            type(pcm) is np.ndarray
            and pcm.ndim == 1
            and pcm.dtype == np.dtype("<f4")
            and pcm.dtype.metadata is None
            and not pcm.flags.writeable
            and pcm.flags.c_contiguous
            and type(pcm.base) is bytes
            and len(pcm.base) == pcm.nbytes,
            "ft64r_format",
        )
        original = pcm.size - extra.get(view, 0)
        require(
            0 < original <= 112000
            and original % 1280 == 0
            and sizes.setdefault(key, original) == original
            and len(sizes) <= 312
            and np.isfinite(pcm).all()
            and np.abs(pcm).max() <= 1,
            "ft64r_pcm",
        )
        # Retain the exact immutable backing bytes, independent of subsequent
        # changes to the caller's list or ndarray shape. No conversion or pad.
        schedule.append((key, view, pcm.base))
    return schedule


def _checkpoint(samples, memory):
    samples.append(factor_reads._sample())
    used = recognize.gpu_mib()
    require(used is None or type(used) is int and used >= 0, "ft64r_gpu")
    memory.append(used)


async def _call(transcribe, key, view, raw):
    from nexa_ml.pb import ml_pb2 as pb

    request = pb.TranscribeRequest(
        pcm_f32le=raw,
        sample_rate=16000,
        mode=pb.STT_MODE_COMMAND,
        language="es",
        beam_size=5,
    )
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    reply = await transcribe(request, timeout=30)
    cpu_ns = time.process_time_ns() - cpu
    wall_ns = time.perf_counter_ns() - start
    require(wall_ns > 0 and cpu_ns >= 0, "ft64r_timing")
    read = _read({k: getattr(reply, k) for k in ("text", *journey_asr.QUALITY)})
    return dict(
        id=key,
        view=view,
        pcm_sha256=sha(raw),
        samples=len(raw) // 4,
        read=read,
        worker_ms=reply.latency_ms,
        wall_ns=wall_ns,
        cpu_ns=cpu_ns,
    )


async def _capture(root, schedule):
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    before = factor_reads._sample(loading=True)
    samples, memory, client = [], [], []
    with tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as tmp:
        async with journey_asr.serve(root, Path(tmp)) as service:
            from nexa_ml.pb import ml_pb2_grpc

            _checkpoint(samples, memory)
            async with grpc.aio.insecure_channel(
                f"unix:{service.path}", options=(("grpc.enable_retries", 0),)
            ) as channel:
                transcribe = ml_pb2_grpc.MlServiceStub(channel).Transcribe
                for i, job in enumerate(schedule, 1):
                    client.append(await _call(transcribe, *job))
                    if i % 32 == 0 or i == len(schedule):
                        _checkpoint(samples, memory)
            server = service.snapshot()
            check_calls(server)
            require(
                server["counts"]["ok"] == len(server["calls"]) == len(schedule),
                "ft64r_calls",
            )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    resources = dict(
        calls=len(client),
        before_load=before,
        gpu_samples=samples,
        process_gpu_mib=memory,
        elapsed_ns=time.perf_counter_ns() - start,
        cpu_ns=time.process_time_ns() - cpu,
        peak_rss_kib=(rss + 1023) // 1024 if sys.platform == "darwin" else rss,
    )
    return dict(server=server, client=client, resources=resources)


async def capture(root: Path, jobs: list[tuple[str, str, np.ndarray]]) -> dict:
    """Return the complete in-memory record or fail without partial results."""
    return await _capture_jobs(root, jobs, _plan)


async def _capture_jobs(root, jobs, plan):
    require(isinstance(root, Path) and root.is_absolute(), "ft64r_root")
    try:
        return await _capture(root, plan(jobs))
    except Invalid:
        raise
    except Exception:
        # Never propagate a decoder error, file path, RPC details or payload.
        # asyncio.CancelledError still propagates after the service drains.
        raise Invalid("ft64r_capture") from None

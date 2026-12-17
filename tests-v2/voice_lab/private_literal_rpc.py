"""WN10-J. Measure cold, request-bound preparation and paired synthetic REVIEW."""

import asyncio
import logging
import os
from pathlib import Path
import resource
import signal
import stat
import sys
import tempfile
import time

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import private_literal_rpc_inputs as inputs
import private_literal_rpc_score as score
import profile_stage as store
import signal_rpc as sr
from nexa_ml import offline, review
from nexa_ml.review_literal import ReviewLiteralProbe


def receipt(replica):
    require(type(replica) is int and replica in score.REPLICAS, "rpc_replica")
    return f"wn10-rpc-j{replica}.json"


class ClockedProbe(ReviewLiteralProbe):
    """Observe cold preparation separately, never preload or retain an input."""

    def __init__(self, path):
        super().__init__(path)
        self.preparations = []
        self.times = []

    def prepare(self, *, stop):
        warm = self.ready
        if warm:
            return super().prepare(stop=stop)
        start = time.perf_counter_ns()
        result = False
        try:
            result = super().prepare(stop=stop)
            return result
        finally:
            self.preparations.append(
                (start, time.perf_counter_ns(), warm, self.ready, result is True)
            )

    def evaluate(self, pcm, *, stop):
        warm = self.ready
        start = time.perf_counter_ns()
        result = None
        try:
            result = super().evaluate(pcm, stop=stop)
            return result
        finally:
            self.times.append(
                (
                    start,
                    time.perf_counter_ns(),
                    warm,
                    self.ready,
                    result is not None,
                )
            )


class ReplayClock(logging.Handler):
    """Keep only the server's existing, closed replay status and timing."""

    def __init__(self):
        super().__init__()
        self.events = []

    def emit(self, record):
        if (
            getattr(record, "rpc", None) == "Transcribe"
            and record.mode == "review"
            and record.status == "OK"
        ):
            self.events.append(
                (
                    time.perf_counter_ns(),
                    record.rpc_ms,
                    record.replay_status,
                    record.replay_ms,
                )
            )


def _runtime(root, probe):
    def forbidden():
        raise RuntimeError("unexpected_slot")

    models = str(root / "assets" / "models")
    config = sr.MlConfig(
        models_dir=models,
        offline=True,
        command_stt_device="cpu",
        command_stt_compute_type="int8",
        ambient_stt_device="cpu",
        ambient_stt_compute_type="int8",
        speaker_encoder_device="cpu",
        tts_device="cpu",
        embeddings_device="cpu",
    )
    offline.assert_offline_effective()
    loader = review.review_loader(models, offline=config.offline)
    factories = sr.runtime.ModelLoaders(
        command_stt=forbidden,
        ambient_stt=lambda _: forbidden,
        tts=forbidden,
        speaker=forbidden,
        embed=forbidden,
        review_stt=loader,
    )
    runtime = sr.runtime.MlRuntime(config, factories)
    # Inject the synthetic asset paths before the first use. Never load_all().
    runtime.review = review.ReviewWhisper(
        loader, sr.wake_replay.WakeReplay(models), None, literal=probe
    )
    return runtime


async def _call(stub, sample, enabled):
    request = sr.pb.TranscribeRequest(
        pcm_f32le=sample.audio,
        sample_rate=16000,
        mode=sr.pb.STT_MODE_REVIEW,
        language="es",
        beam_size=1,
        include_wake_rates=True,
        include_literal_probe=enabled,
    )
    start = time.perf_counter_ns()
    try:
        reply = await stub.Transcribe(request, timeout=18.0)
        code = "ok"
    except sr.grpc.aio.AioRpcError as exc:
        reply = None
        code = {
            sr.grpc.StatusCode.DEADLINE_EXCEEDED: "deadline",
            sr.grpc.StatusCode.RESOURCE_EXHAUSTED: "busy",
            sr.grpc.StatusCode.CANCELLED: "cancelled",
        }.get(exc.code(), "failed")
    end = time.perf_counter_ns()
    return (start, end), (code, end - start, reply)


async def exercise(stub, samples, replica=1):
    windows, rows = [], []
    for sample, order in score.agenda(samples, replica):
        calls = {}
        for arm in order:
            bounds, calls[arm] = await _call(stub, sample, arm == "B")
            windows.append((*bounds, len(rows), arm))
        rows.append(score.reduce_pair(sample, calls))
        del calls
    return windows, rows


def attach(windows, rows, native, logs, preparations=()):
    """Match starts, never completions. A late native return still belongs to the old RPC."""
    for lo, hi, i, arm in windows:
        c = rows[i][arm]
        for stamp, elapsed, code, ms in logs:
            if c["status"] == "ok" and lo <= stamp - elapsed * 1_000_000 <= stamp <= hi:
                require(c["replay"] is None, "rpc_ambiguous_clock")
                c["replay"] = dict(status=code, ms=ms)
    for field, timings in (("prepare", preparations), ("native", native)):
        for start, end, warm, loaded, returned in timings:
            match = [(i, arm, lo, hi) for lo, hi, i, arm in windows if lo <= start < hi]
            require(len(match) == 1, "rpc_unattributed_probe")
            i, arm, origin, cutoff = match[0]
            c = rows[i][arm]
            require(c[field] is None, "rpc_duplicate_probe")
            c[field] = dict(
                offset_ns=start - origin,
                ns=end - start,
                warm=warm,
                loaded=loaded,
                returned=returned,
                late=end > cutoff,
            )
    return rows


async def worker(root, samples, replica=1):
    probe = ClockedProbe(root / "assets" / "char")
    runtime = _runtime(root, probe)
    log = sr.server.logger
    handler = ReplayClock()
    level, propagate = log.level, log.propagate
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    try:
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="wn10-") as directory:
            folder = Path(directory)
            sock = folder / "s"
            require(stat.S_IMODE(folder.stat().st_mode) == 0o700, "rpc_tempdir")
            service = await sr.server.start_server(runtime, sock)
            try:
                require(
                    sock.is_socket() and stat.S_IMODE(sock.stat().st_mode) == 0o600,
                    "rpc_socket",
                )
                async with sr.grpc.aio.insecure_channel(
                    f"unix:{sock}", options=(("grpc.enable_http_proxy", 0),)
                ) as channel:
                    windows, rows = await exercise(
                        sr.rpc.MlServiceStub(channel), samples, replica
                    )
            finally:
                await service.stop(0)
    finally:
        log.removeHandler(handler)
        log.setLevel(level)
        log.propagate = propagate
        try:
            runtime.close()
        finally:
            await runtime.review.wait_closed()
    return attach(windows, rows, probe.times, handler.events, probe.preparations)


def run(root, inputs_pin, reviews, verify=None, *, replica=1):
    store.private(root, folder=True)
    output = root / receipt(replica)
    if verify is None:
        require(not os.path.lexists(output), "rpc_occupied")
        saved = None
    else:
        saved = store.locked(output, inputs.pin(verify))
    meta, stamps = inputs.snapshot(root, inputs_pin, reviews)
    samples, source = inputs.references(root, inputs_pin, reviews)
    identity = dict(**meta, origin=source, replica=replica)
    if saved is None:
        rows = asyncio.run(worker(root, samples, replica))
    else:
        report = store.record(saved, "rpc_receipt")
        require(encode(report["identity"]) == encode(identity), "rpc_provenance")
        rows = report["observations"]
    body = encode(score.report(identity, samples, rows, replica))
    require(inputs.snapshot(root, inputs_pin, reviews) == (meta, stamps), "rpc_changed")
    if saved is None:
        require(len(body) <= store.LIMIT, "rpc_limit")
        store.publish(output, body)
    else:
        require(body == saved, "rpc_reconstruction")
    require(store.locked(output, sha(body)) == body, "rpc_publication")
    return sha(body)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--inputs", required=True)
    p.add_argument("--reviews", nargs=2, required=True)
    p.add_argument("--replica", type=int, choices=score.REPLICAS, required=True)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        require(
            sys.platform == "linux"
            and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and os.environ.get("HF_HUB_OFFLINE") == "1"
            and os.environ.get("OMP_NUM_THREADS") == "2"
            and os.environ.get("OPENBLAS_NUM_THREADS") == "1",
            "rpc_environment",
        )
        offline.enforce_offline_env()
        offline.assert_offline_effective()
        print(
            run(args.root, args.inputs, args.reviews, args.verify, replica=args.replica)
        )
    except Exception:
        print("wn10_rpc_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, exp.terminate)
    logging.getLogger().setLevel(logging.CRITICAL + 1)
    sys.exit(main())

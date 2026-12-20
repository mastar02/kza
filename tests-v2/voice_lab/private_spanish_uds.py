"""RT55-U. Paired, synthetic, local REVIEW observations. Never persist a reply."""

import logging
from pathlib import Path
import stat
import tempfile
import time
from types import SimpleNamespace

from google.protobuf.unknown_fields import UnknownFieldSet
import numpy as np

from experiment import require
from hybrid_run import sha
import private_literal_rpc as prior
from nexa_ml import review_spanish as spanish
from nexa_ml.trial_voice import _canonical

sr = prior.sr


def _agenda(samples, replica):
    require(type(replica) is int and replica in (1, 2), "uds_replica")
    samples = tuple(samples)
    require(len(samples) == 24, "uds_count")
    seen = set()
    agenda = []
    for index, sample in enumerate(samples):
        require(
            type(sample.slot) is int
            and sample.slot >= 0
            and sample.slot not in seen
            and type(sample.samples) is int
            and 5120 <= sample.samples <= 64000
            and type(sample.audio) is bytes
            and len(sample.audio) == 4 * sample.samples
            and type(sample.key) is str
            and sample.key == sha(sample.audio)
            and _canonical(np.frombuffer(sample.audio, dtype="<f4")),
            "uds_sample",
        )
        seen.add(sample.slot)
        order = "AB" if index % 2 == 0 else "BA"
        agenda.append((sample, order if replica == 1 else order[::-1]))
    return agenda if replica == 1 else agenda[::-1]


class _ClockedReader(spanish.SpanishReader):
    """Observe the serial native lane. No manual warmup, PCM or transcript log."""

    def __init__(self, path):
        super().__init__(path)
        self.preparations = []
        self.reads = []

    def prepare(self, *, stop):
        warm, result = self.ready, False
        start = time.perf_counter_ns()
        try:
            result = super().prepare(stop=stop)
            return result
        finally:
            self.preparations.append(
                (start, time.perf_counter_ns(), warm, self.ready, result is True)
            )

    def compare(self, pcm, *, stop):
        warm, result = self.ready, None
        start = time.perf_counter_ns()
        try:
            result = super().compare(pcm, stop=stop)
            return result
        finally:
            clock = (
                start,
                time.perf_counter_ns(),
                warm,
                self.ready,
                result is not None,
            )
            self.reads.append((clock, result))


def _codes(pair, samples):
    if type(pair) is spanish.Pair and pair.valid() and pair.samples == samples:
        return list(pair.plain + pair.lead160)
    return None


def _pair(msg, samples):
    if (
        len(UnknownFieldSet(msg))
        or msg.recipe != 1
        or not msg.HasField("samples")
        or not 5120 <= msg.samples == samples <= 64000
    ):
        return None
    marks = []
    for key in ("plain", "lead160"):
        view = getattr(msg, key)
        if (
            not msg.HasField(key)
            or len(UnknownFieldSet(view))
            or not all(view.HasField(k) for k in spanish.Marks._fields)
        ):
            return None
        marks.append(spanish.Marks(*(getattr(view, k) for k in spanish.Marks._fields)))
    return _codes(spanish.Pair(samples, *marks), samples)


def _arm(sample, enabled, status, elapsed, msg):
    state = dict(
        status=status,
        ns=elapsed,
        base=False,
        rates=False,
        literal=False,
        pair=None,
        invalid=False,
        prepare=None,
        native=None,
        replay=None,  # private_literal_rpc.attach reduces this to a clock below
    )
    if msg is None:
        return state, None

    # No reference label here. Reuse WN10-J's shape checks and ignore its
    # label comparison. Equality below covers the actual label AND band.
    shape = SimpleNamespace(samples=sample.samples, expected=(None, None))
    checks, _ = prior.score._response(msg, shape)
    wake = msg.wake_replay
    state["base"] = checks["base"] == "valid"
    state["rates"] = state["base"] and checks["rates"] == "valid"
    state["literal"] = state["rates"] and checks["literal"] not in (
        "missing",
        "invalid",
    )
    has_pair = wake.HasField("spanish_pair")
    if has_pair and enabled and state["rates"]:
        state["pair"] = _pair(wake.spanish_pair, sample.samples)
    state["invalid"] = (
        not checks["metadata"]
        or msg.HasField("wake_replay") != state["base"]
        or wake.HasField("rates") != state["rates"]
        or wake.HasField("literal_probe") != state["literal"]
        or has_pair != (state["pair"] is not None)
    )
    if state["invalid"] or not checks["text"]:
        return state, None
    baseline = sr.pb.TranscribeResponse()
    baseline.CopyFrom(msg)
    baseline.ClearField("latency_ms")
    if has_pair:
        baseline.wake_replay.ClearField("spanish_pair")
    return state, baseline.SerializeToString(deterministic=True)


async def _call(stub, sample, enabled):
    request = sr.pb.TranscribeRequest(
        pcm_f32le=sample.audio,
        sample_rate=16000,
        mode=sr.pb.STT_MODE_REVIEW,
        language="es",
        beam_size=1,
        include_wake_rates=True,
        include_literal_probe=True,
        spanish_pair_recipe=int(enabled),
    )
    start = time.perf_counter_ns()
    try:
        msg = await stub.Transcribe(request, timeout=18.0)
        status = "ok"
    except sr.grpc.aio.AioRpcError as exc:
        msg = None
        status = {
            sr.grpc.StatusCode.DEADLINE_EXCEEDED: "deadline",
            sr.grpc.StatusCode.RESOURCE_EXHAUSTED: "busy",
            sr.grpc.StatusCode.CANCELLED: "cancelled",
        }.get(exc.code(), "failed")
    end = time.perf_counter_ns()
    return (start, end), _arm(sample, enabled, status, end - start, msg)


async def _exercise(stub, agenda):
    windows, rows = [], []
    for sample, order in agenda:
        row = dict(slot=sample.slot, order=order)
        transient = {}
        for arm in order:
            window, (row[arm], transient[arm]) = await _call(stub, sample, arm == "B")
            windows.append((*window, len(rows), arm))
        a, b = transient.values()
        row["equal"] = None if a is None or b is None else a == b
        del a, b, transient
        rows.append(row)
    return windows, rows


def _attach(agenda, windows, rows, probe, events):
    # Wait for native drain first. Match by start, even if a call returned
    # during another RPC. Compare the wire pair to this exact native result.
    clocks = [clock for clock, _ in probe.reads]
    prior.attach(windows, rows, clocks, events, probe.preparations)
    by_start = {clock[0]: result for clock, result in probe.reads}
    for start, _, i, arm in windows:
        state = rows[i][arm]
        log = state.pop("replay")
        state["replay_ms"] = log["ms"] if log else None
        native = state["native"]
        if log and log["status"] == "invalid_output":
            state["invalid"] = True
        if arm == "A" and (native or state["prepare"]):
            state["invalid"] = True
        observed = None
        if native:
            result = by_start[start + native["offset_ns"]]
            observed = _codes(result, agenda[i][0].samples)
            if native["returned"] != (observed is not None):
                state["invalid"] = True
        if state["pair"] is not None and not (
            native
            and native["returned"]
            and not native["late"]
            and native["warm"]
            and native["loaded"]
            and state["pair"] == observed
        ):
            state["pair"] = None
            state["invalid"] = True
        if state["invalid"]:
            rows[i]["equal"] = None
    return rows


async def worker(root: Path, samples, replica) -> list[dict]:
    """One independently cold run. The caller owns the synthetic input pins."""
    agenda = _agenda(samples, replica)
    probe = _ClockedReader(root / "assets" / "asr37" / "rnnte")
    runtime = prior._runtime(root, prior.ReviewLiteralProbe(root / "assets" / "char"))
    runtime.review._spanish = probe  # Same isolated CPU factories, before first use.
    log = sr.server.logger
    handler = prior.ReplayClock()
    level, propagate = log.level, log.propagate
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    try:
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="rt55-") as directory:
            folder = Path(directory)
            sock = folder / "s"
            require(stat.S_IMODE(folder.stat().st_mode) == 0o700, "uds_directory")
            service = await sr.server.start_server(runtime, sock)
            try:
                require(
                    sock.is_socket() and stat.S_IMODE(sock.stat().st_mode) == 0o600,
                    "uds_socket",
                )
                async with sr.grpc.aio.insecure_channel(
                    f"unix:{sock}", options=(("grpc.enable_http_proxy", 0),)
                ) as channel:
                    windows, rows = await _exercise(
                        sr.rpc.MlServiceStub(channel), agenda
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
    return _attach(agenda, windows, rows, probe, handler.events)

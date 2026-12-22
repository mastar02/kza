"""RV394. Pair synthetic REVIEW calls with and without an overlapping CPU probe.

The runner supplies only the fixed RT55 selection. No new endpoint, timing
change to the service, plaintext in the report or connection to a live socket.
"""

import logging
from pathlib import Path
import stat
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from experiment import Invalid, require
from hybrid_run import sha
from nexa_ml import review
from nexa_ml._spanish_marks import marks
from nexa_ml.whisper_slot import transcribe_blocking
from parallel_probe import Probe
import private_spanish_uds as uds

sr, prior = uds.sr, uds.prior


def _layers(original):
    """In memory only. Compare even unknown fields, ignoring just response latency."""
    m = sr.pb.TranscribeResponse()
    m.CopyFrom(original)
    m.ClearField("latency_ms")
    w = m.wake_replay
    layers = {}
    for name, field in [
        ("rates", "rates"),
        ("literal", "literal_probe"),
        ("pair", "spanish_pair"),
    ]:
        layers[name] = (
            getattr(w, field).SerializeToString(deterministic=True)
            if w.HasField(field)
            else None
        )
        if w.HasField(field):
            w.ClearField(field)
    layers["peaks"] = (
        w.SerializeToString(deterministic=True) if m.HasField("wake_replay") else None
    )
    m.ClearField("wake_replay")
    layers["core"] = m.SerializeToString(deterministic=True)
    return layers


def _arm(sample, status, ns, msg):
    detail, _ = uds._arm(sample, True, status, ns, msg)
    flags = {
        k: detail[k] for k in ("status", "ns", "base", "rates", "literal", "invalid")
    }
    flags["pair"] = detail["pair"] is not None
    if msg is None:
        return flags, None
    shape = SimpleNamespace(samples=sample.samples, expected=(None, None))
    checks, _ = prior.score._response(msg, shape)
    flags["invalid"] |= not checks["text"] or msg.wake_replay.HasField("trial_voice")
    return flags, None if flags["invalid"] else _layers(msg)


def _read(model, audio, stop):
    if stop():
        return None
    out = transcribe_blocking(model, audio, review._OPTIONS, "rv394-synthetic")
    if stop():
        return None
    return tuple(marks(out.text))


class _Meter:
    """The native clock may end after its own caller. Match starts only."""

    def __init__(self, model):
        self.model = model
        self.reads = []

    def __call__(self, audio, stop):
        start = time.monotonic_ns()
        key = sha(memoryview(audio).cast("B"))
        produced = False
        try:
            result = _read(self.model, audio, stop)
            produced = result is not None
            return result
        finally:
            self.reads.append((key, start, time.monotonic_ns(), produced))

    def attach(self, agenda, rows, windows):
        require(len(rows) == len(agenda) == 24, "rv394_clock_count")
        seen = set()
        clocks = [None] * len(agenda)
        require(
            len(windows) == len({slot for slot, _, _ in windows}), "rv394_duplicate"
        )
        by_slot = {slot: (start, end) for slot, start, end in windows}
        require(
            by_slot.keys() == {r["slot"] for r in rows if r["started"]},
            "rv394_unpaired",
        )
        for key, begin, end, returned in self.reads:
            matches = [
                (i, start)
                for i, (s, _) in enumerate(agenda)
                if s.slot in by_slot
                for start, finish in [by_slot[s.slot]]
                if start <= begin <= finish and key == s.key
            ]
            require(len(matches) == 1, "rv394_unmatched")
            index, start = matches[0]
            require(index not in seen, "rv394_duplicate")
            seen.add(index)
            clocks[index] = dict(
                offset_ns=begin - start, ns=end - begin, returned=returned
            )
        return clocks


class _Overlap:
    """One serial caller controls the lab arm. The service's original protocol stays fixed."""

    def __init__(self, lane, probe):
        self.lane = lane
        self.probe = probe
        self.active = None
        self.note = None
        self.windows = []
        self.broken = False

    def arm(self, sample, arm):
        require(
            self.active is None and self.note is None and arm in ("A", "B"),
            "rv394_overlap",
        )
        self.active = (sample.key, arm, sample.slot)

    def result(self, status):
        # A gRPC failure could otherwise hide a mismatched signal, permission
        # or clock and continue the run as an ordinary service interruption.
        require(not self.broken, "rv394_contract")
        require(self.active is not None, "rv394_no_arm")
        note = self.note
        self.active = self.note = None
        require(status != "ok" or note is not None, "rv394_missing")
        return note or dict(started=False, marks=None, probe_ns=None)

    async def transcribe(self, audio, opts, *, timing, replay):
        try:
            return await self._observe(audio, opts, timing=timing, replay=replay)
        except Invalid:
            self.broken = True
            raise

    async def _observe(self, audio, opts, *, timing, replay):
        require(
            self.active is not None
            and self.note is None
            and replay is not None
            and replay._spanish_requested(len(audio))
            and opts == review._OPTIONS
            and audio.dtype == np.float32
            and audio.ndim == 1
            and audio.flags.c_contiguous
            and sha(memoryview(audio).cast("B")) == self.active[0],
            "rv394_input",
        )
        key, arm, slot = self.active
        self.note = dict(started=False, marks=None, probe_ns=None)
        grant = replay.revoked
        begin = time.monotonic_ns()
        budget = replay.remaining()
        require(
            budget is not None and 0.1 < budget <= 18.0 and not grant.is_set(),
            "rv394_permit",
        )
        ticket = None
        if arm == "B":
            ticket = self.probe.start(audio, grant, begin + int((budget - 0.1) * 1e9))
        done = False
        try:
            msg = await self.lane(audio, opts, timing=timing, replay=replay)
            done = True
            return msg
        finally:
            if ticket is not None:
                hit = self.probe.finish(ticket)
                end = time.monotonic_ns()
                self.windows.append((slot, begin, end))
                self.note.update(started=True, probe_ns=end - begin)
                if (
                    hit is not None
                    and done
                    and grant is replay.revoked
                    and not grant.is_set()
                    and (budget := replay.remaining()) is not None
                    and budget > 0.1
                ):
                    self.note["marks"] = list(hit)
            require(sha(memoryview(audio).cast("B")) == key, "rv394_drift")


async def _call(stub, sample):
    request = sr.pb.TranscribeRequest(
        pcm_f32le=sample.audio,
        sample_rate=16000,
        mode=sr.pb.STT_MODE_REVIEW,
        language="es",
        beam_size=1,
        include_wake_rates=True,
        include_literal_probe=True,
        spanish_pair_recipe=sr.pb.SPANISH_PAIR_RECIPE_ES_RNNT_160_V1,
    )
    start = time.monotonic_ns()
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
    return _arm(sample, status, time.monotonic_ns() - start, msg)


async def _exercise(stub, agenda, overlap):
    rows = []
    for sample, order in agenda:
        row = dict(slot=sample.slot, order=order)
        raw = {}
        for arm in order:
            overlap.arm(sample, arm)
            state, raw[arm] = await _call(stub, sample)
            row[arm] = state
            note = overlap.result(state["status"])
            if arm == "B":
                if state["invalid"] or not state["rates"] or state["status"] != "ok":
                    note["marks"] = None
                row.update(note)
            else:
                require(
                    note == dict(started=False, marks=None, probe_ns=None),
                    "rv394_control",
                )
        a, b = raw["A"], raw["B"]
        row["equal"] = None if a is None or b is None else {k: a[k] == b[k] for k in a}
        del a, b, raw
        rows.append(row)
    return rows


async def worker(root: Path, samples, replica, model, *, target=None, locality=None):
    require(
        locality is None or (type(locality) is bool and target is None),
        "rv464_locality",
    )
    agenda = uds._agenda(samples, replica)
    runtime = prior._runtime(root, prior.ReviewLiteralProbe(root / "assets" / "char"))
    real = runtime.review.transcribe
    log = sr.server.logger
    propagate = log.propagate
    quiet = logging.NullHandler()
    probe = None
    try:
        runtime.review._spanish = uds.spanish.SpanishReader(
            root / "assets" / "asr37" / "rnnte"
        )
        log.addHandler(quiet)
        log.propagate = False
        meter = _Meter(model)
        reader = meter
        if locality is not None:
            import locality_probe

            reader = locality_probe.wrap(meter, locality)
        elif target is not None:
            import priority_probe

            reader = priority_probe.wrap(meter, target)
        probe = Probe(reader)
        overlap = _Overlap(real, probe)
        runtime.review.transcribe = overlap.transcribe
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="rv394-") as directory:
            folder = Path(directory)
            sock = folder / "s"
            require(stat.S_IMODE(folder.stat().st_mode) == 0o700, "rv394_directory")
            service = await sr.server.start_server(runtime, sock)
            try:
                require(
                    sock.is_socket() and stat.S_IMODE(sock.stat().st_mode) == 0o600,
                    "rv394_socket",
                )
                async with sr.grpc.aio.insecure_channel(
                    f"unix:{sock}", options=(("grpc.enable_http_proxy", 0),)
                ) as channel:
                    rows = await _exercise(
                        sr.rpc.MlServiceStub(channel), agenda, overlap
                    )
            finally:
                await service.stop(0)
    finally:
        runtime.review.transcribe = real
        log.removeHandler(quiet)
        log.propagate = propagate
        if probe is not None:
            probe.close()
        try:
            runtime.close()
        finally:
            try:
                await runtime.review.wait_closed()
            finally:
                if probe is not None:
                    probe.join()
    require(not overlap.broken, "rv394_contract")
    # Audit a fully drained run without masking an earlier failure or cancellation.
    if locality is not None:
        require(reader.check() == len(meter.reads), "rv464_count")
    elif target is not None:
        require(reader.check() == len(meter.reads), "rv416_count")
    return rows, meter.attach(agenda, rows, overlap.windows)

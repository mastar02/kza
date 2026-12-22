"""RV434. A priority audit gates completed runs without replacing failed ones."""

import asyncio
from contextlib import nullcontext
import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from experiment import Invalid
import priority_probe


CLOSED = ["stop", "probe_close", "runtime_close", "drain", "join"]


@pytest.fixture
def trial(monkeypatch, tmp_path):
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    u = importlib.import_module("parallel_uds")
    f = importlib.import_module("test_private_spanish_uds")
    grant = importlib.import_module("test_parallel_driver").grant
    events = []
    state = SimpleNamespace(
        events=events, fail=None, audit=None, delta=0, calls=0, busy=False
    )

    def stage(name):
        events.append(name)
        if state.fail == name:
            raise state.error

    class Reader:
        def __init__(self, meter, target):
            events.append(target)
            self.meter = meter

        def __call__(self, audio, stop):
            state.calls += 1
            return self.meter(audio, stop)

        def check(self):
            stage("audit")
            if state.audit is not None:
                raise state.audit
            return state.calls + state.delta

    class Probe:
        def __init__(self, decode):
            self.decode = decode

        def start(self, audio, grant, deadline):
            if state.busy:
                state.busy = False
                return None
            return self.decode(audio, grant.is_set)

        def finish(self, ticket):
            return ticket

        def close(self):
            stage("probe_close")

        def join(self):
            stage("join")

    async def lane(*args, **kwargs):
        if state.fail == "review":
            stage("review")
        if state.fail == "cancel" and state.calls:
            stage("cancel")
        return f.reply()

    async def drain():
        stage("drain")

    async def stop(grace):
        assert grace == 0
        stage("stop")

    async def start(runtime, sock):
        return SimpleNamespace(stop=stop)

    async def transcribe(request, timeout):
        return await review.transcribe(
            np.frombuffer(request.pcm_f32le, np.float32),
            u.review._OPTIONS,
            timing=None,
            replay=grant(u),
        )

    # Exercise the real agenda, both arms and the native meter, with no socket.
    review = SimpleNamespace(transcribe=lane, wait_closed=drain)
    runtime = SimpleNamespace(review=review, close=lambda: stage("runtime_close"))
    folder = MagicMock()
    folder.stat.return_value.st_mode = 0o700
    sock = folder / "s"
    sock.is_socket.return_value = True
    sock.stat.return_value.st_mode = 0o600
    monkeypatch.setattr(
        u,
        "tempfile",
        SimpleNamespace(TemporaryDirectory=lambda **kw: nullcontext(folder)),
    )
    monkeypatch.setattr(u, "Path", lambda path: path)
    monkeypatch.setattr(u.prior, "_runtime", lambda *_: runtime)
    monkeypatch.setattr(u.prior, "ReviewLiteralProbe", lambda _: object())
    monkeypatch.setattr(u.uds.spanish, "SpanishReader", lambda _: object())
    monkeypatch.setattr(u.sr.server, "start_server", start)
    monkeypatch.setattr(
        u.sr.grpc.aio, "insecure_channel", lambda *a, **kw: nullcontext()
    )
    monkeypatch.setattr(
        u.sr.rpc, "MlServiceStub", lambda _: SimpleNamespace(Transcribe=transcribe)
    )
    monkeypatch.setattr(u, "_read", lambda *_: (2, 0, 1, 2))
    monkeypatch.setattr(u, "Probe", Probe)
    monkeypatch.setattr(priority_probe, "wrap", Reader)
    samples = [f.sample(i) for i in range(24)]
    state.run = lambda **kw: asyncio.run(u.worker(tmp_path, samples, 1, None, **kw))
    yield state
    assert review.transcribe is lane


@pytest.mark.parametrize("target", [13, 19])
def test_audit_after_native_drain_matches_all_started_reads(trial, target):
    rows, clocks = trial.run(target=target)
    assert trial.events == [target, *CLOSED, "audit"]
    assert len(rows) == len(clocks) == trial.calls == 24
    assert all(r["marks"] == [2, 0, 1, 2] for r in rows)
    assert all(c["returned"] for c in clocks)


@pytest.mark.parametrize(
    "where", ["review", "cancel", "stop", "runtime_close", "drain"]
)
def test_audit_cannot_replace_original_failure_or_cancellation(trial, where):
    trial.fail = where
    trial.error = asyncio.CancelledError() if where == "cancel" else RuntimeError(where)
    trial.audit = Invalid("rv422_audit")
    with pytest.raises(type(trial.error)) as caught:
        trial.run(target=19)
    assert caught.value is trial.error
    before_close = [where] if where in ("review", "cancel") else []
    assert trial.events == [19, *before_close, *CLOSED]
    assert trial.calls == {"review": 0, "cancel": 1}.get(where, 24)


def test_audit_counts_native_calls_not_exercise_positions(trial):
    trial.busy = True
    rows, clocks = trial.run(target=19)
    assert trial.events == [19, *CLOSED, "audit"]
    assert len(rows) == len(clocks) == 24
    assert not rows[0]["started"] and clocks[0] is None
    assert sum(c is not None for c in clocks) == trial.calls == 23


@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_complete_exercise_requires_a_valid_exact_audit(trial, delta):
    trial.delta = delta
    if not delta:
        trial.audit = Invalid("rv422_audit")
    reason = "rv416_count" if delta else "rv422_audit"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        trial.run(target=13)
    assert trial.calls == 24
    assert trial.events == [13, *CLOSED, "audit"]


def test_ordinary_run_never_binds_or_audits_priority(trial):
    trial.audit = Invalid("rv422_audit")
    rows, clocks = trial.run()
    assert trial.events == CLOSED and trial.calls == 0
    assert len(rows) == len(clocks) == 24
    assert all(c["returned"] for c in clocks)

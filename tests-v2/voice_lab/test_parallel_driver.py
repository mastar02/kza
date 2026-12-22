"""RV403. Negative contracts for the offline overlap driver."""

import asyncio
import importlib
import threading
from types import SimpleNamespace
import numpy as np
import pytest
from experiment import Invalid
from hybrid_run import encode, sha
import parallel_run as run


@pytest.fixture
def lab():
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    return (
        importlib.import_module("parallel_uds"),
        importlib.import_module("test_private_spanish_uds"),
    )


def grant(u):
    return u.review.ReplayRequest(
        lambda: 17.0,
        include_rates=True,
        include_literal=True,
        spanish_pair_recipe=1,
        revoked=threading.Event(),
    )


@pytest.mark.parametrize("cause", ["permit", "drift", "input"])
def test_failed_rpc_cannot_hide_contract_error(lab, cause):
    u, f = lab
    x = f.sample()
    pcm = np.frombuffer(x.audio, np.float32).copy()

    async def lane(a, *args, **kw):
        if cause == "drift":
            a[8] = 1.0
        return f.reply()

    wrapper = u._Overlap(lane, None)
    wrapper.arm(x, "A")
    replay = grant(u)
    if cause == "permit":
        replay.revoked.set()
    if cause == "input":
        pcm[9] = 0.8
    with pytest.raises(Invalid):
        asyncio.run(
            wrapper.transcribe(pcm, u.review._OPTIONS, timing=None, replay=replay)
        )
    with pytest.raises(Invalid, match="rv394_contract"):
        wrapper.result("failed")


def test_unknown_budget_at_completion_cannot_damage_reply(lab):
    u, f = lab
    x = f.sample()

    class One:
        def start(self, *args):
            return 1

        def finish(self, ticket):
            return (2, 0, 1, 2)

    async def lane(*args, timing, replay):
        replay.remaining = lambda: None
        return f.reply()

    wrapper = u._Overlap(lane, One())
    wrapper.arm(x, "B")
    assert (
        asyncio.run(
            wrapper.transcribe(
                np.frombuffer(x.audio, np.float32),
                u.review._OPTIONS,
                timing=None,
                replay=grant(u),
            )
        )
        == f.reply()
    )
    assert wrapper.result("ok")["marks"] is None


@pytest.mark.parametrize("where", ["spanish", "thread", "socket"])
def test_cold_failure_drains_only_what_opened(lab, monkeypatch, tmp_path, where):
    u, f = lab
    events = []

    def explode(*args):
        raise RuntimeError("synthetic")

    async def drain():
        events.append("review_drain")

    review = SimpleNamespace(transcribe=object(), wait_closed=drain)
    original = review.transcribe
    rt = SimpleNamespace(review=review, close=lambda: events.append("close"))
    monkeypatch.setattr(u.prior, "_runtime", lambda *args: rt)
    monkeypatch.setattr(
        u.uds.spanish,
        "SpanishReader",
        explode if where == "spanish" else lambda p: object(),
    )
    monkeypatch.setattr(
        u,
        "Probe",
        explode
        if where == "thread"
        else lambda m: SimpleNamespace(
            close=lambda: events.append("probe_close"),
            join=lambda: events.append("join"),
        ),
    )
    monkeypatch.setattr(u.sr.server, "start_server", explode)
    log = u.sr.server.logger
    snapshot = log.propagate, list(log.handlers)
    with pytest.raises(RuntimeError, match="synthetic"):
        asyncio.run(u.worker(tmp_path, f.bank(), 1, None))
    assert (log.propagate, log.handlers) == snapshot and review.transcribe is original
    assert events == (
        ["probe_close", "close", "review_drain", "join"]
        if where == "socket"
        else ["close", "review_drain"]
    )


@pytest.mark.parametrize(
    "code,status",
    [
        ("DEADLINE_EXCEEDED", "deadline"),
        ("CANCELLED", "cancelled"),
        ("RESOURCE_EXHAUSTED", "busy"),
        ("UNKNOWN", "failed"),
    ],
)
def test_grpc_keeps_transport_failures_separate_from_wire_validity(lab, code, status):
    u, f = lab

    async def call(*args, **kwargs):
        raise u.sr.grpc.aio.AioRpcError(
            getattr(u.sr.grpc.StatusCode, code), (), (), details="not reported"
        )

    arm, layers = asyncio.run(u._call(SimpleNamespace(Transcribe=call), f.sample()))
    assert arm["status"] == status and not arm["invalid"] and layers is None
    assert b"not reported" not in encode(arm)


def test_forbid_trial_voice_on_review(lab):
    u, f = lab
    msg = f.reply()
    msg.wake_replay.trial_voice.SetInParent()
    arm, layers = u._arm(f.sample(), "ok", 88, msg)
    assert arm["invalid"] and layers is None


def test_stop_observed_before_and_after_decode(lab, monkeypatch):
    u, _ = lab
    calls = []

    def process(*args):
        calls.append(1)
        return SimpleNamespace(text="Nexa, apagá la luz")

    monkeypatch.setattr(u, "transcribe_blocking", process)
    assert u._read(None, None, lambda: True) is None and not calls
    assert u._read(None, None, iter([False, True]).__next__) is None and calls == [1]
    assert u._read(None, None, lambda: False) == (2, 0, 1, 2)


def test_mismatched_model_or_projection_on_a_return_trip_is_rejected(monkeypatch):
    samples = [
        SimpleNamespace(slot=i, group="synthetic", samples=5120, request=i % 2 == 1)
        for i in range(24)
    ]
    rows = [
        dict(
            i=s.slot,
            request=s.request,
            group=s.group,
            duration=320,
            projection=[0, 0, 0, 0],
        )
        for s in samples
    ]
    weights = {"base": "a" * 64, "wla1": "b" * 64}
    log = [
        dict(
            arm=e,
            direction=d,
            backend="int8_float32",
            threads=4,
            selection=run.rt.SELECTION,
            synthetic=True,
            source=run.PRIOR_SOURCE,
            weights=weights[e],
            calls=[r.copy() for r in (rows if d == "forward" else rows[::-1])],
        )
        for e, d in (
            ("base", "forward"),
            ("wla1", "forward"),
            ("wla1", "reverse"),
            ("base", "reverse"),
        )
    ]

    def check():
        raw = b"".join(encode(r) for r in log)
        monkeypatch.setattr(run, "PREVIOUS", sha(raw))
        return run._reference(raw, samples, weights)

    assert check() == {s.slot: [0] * 4 for s in samples}
    log[2]["calls"][3]["projection"] = [2, 0, 1, 2]
    with pytest.raises(Invalid, match="rv394_unstable"):
        check()
    log[2]["weights"] = weights["base"]
    with pytest.raises(Invalid, match="rv394_history"):
        check()


def test_device_guard_precedes_any_worker_or_decoder_import(tmp_path, monkeypatch):
    import builtins

    original = builtins.__import__

    def tracked(name, *args, **kwargs):
        assert name.split(".")[0] not in ("nexa_ml", "faster_whisper", "parallel_uds")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", tracked)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(Invalid, match="rv394_env"):
        run._measure(tmp_path, [], 1)


@pytest.mark.parametrize("flag", ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"])
def test_successful_native_return_cannot_repair_disabled_flags(
    tmp_path, monkeypatch, flag
):
    import os

    pytest.importorskip("nexa_ml")
    monkeypatch.setattr(run, "sys", SimpleNamespace(platform="linux"))
    state = dict(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
    )
    for key, value in state.items():
        monkeypatch.setenv(key, value)

    def drift(*args):
        monkeypatch.setenv(flag, "0")
        return "not accepted"

    monkeypatch.setattr(run, "_run", drift)
    with pytest.raises(Invalid, match="rv394_env"):
        run.run(tmp_path, [], None, None, [])
    assert os.environ[flag] == "0"

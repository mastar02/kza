"""RV394. Paired measurement, revocation and clock attribution on synthetic input."""

import asyncio
import importlib
import threading

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha, encode
import parallel_run as run
from test_parallel_score import _session


def _trial(replica=1):
    samples, rows, n, expected = _session(replica)
    times = [dict(offset_ns=40, ns=r["probe_ns"] - 40, returned=True) for r in rows]
    cost = dict(
        wall_ns=sum(r[k]["ns"] for k in "AB" for r in rows),
        cpu_ns=42,
        load_ns=13,
        load_cpu_ns=27,
        max_rss_kib=1,
    )
    return (samples, expected, dict(synthetic=True), None), n, rows, times, cost


def test_summary_uses_own_caller_and_reversed_positions():
    a = run._receipt(*_trial())
    assert a["clocks"] == dict(
        n=24, late=0, never_entered=0, ns={k: 69_999_960 for k in ("50", "95", "99")}
    )
    assert a["report"]["veto"] == []
    b = run._receipt(*_trial(2))
    assert run._contrast(a, b)["counts"]["same"] == 24
    b["rows"][-1]["marks"] = None
    a["rows"][3]["marks"] = None
    b["rows"][-7]["marks"] = None
    a["rows"][6]["marks"] = None
    b["rows"][2]["marks"] = [2, 0, 1, 1]
    c = run._contrast(a, b)
    assert c["drift"] and c["counts"] == dict(
        same=20, absent=1, only_first=1, only_second=1, changed=1
    )
    b["rows"].reverse()
    with pytest.raises(Invalid):
        run._contrast(a, b)


def test_late_undelivered_operation_survives_without_a_prediction():
    bound, n, rows, times, cost = _trial()
    times[3]["ns"] += 1
    times[4] = None
    rows[3]["marks"] = rows[4]["marks"] = None
    case = run._receipt(bound, n, rows, times, cost)
    assert case["clocks"]["late"] == case["clocks"]["never_entered"] == 1
    assert case["report"]["overall"]["delivered"] == 22
    assert case["clocks"]["ns"]["99"] == 69_999_961


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r, t, c: t.pop(),
        lambda r, t, c: t[3].update(ns=True),
        lambda r, t, c: t[3].update(offset_ns=-1),
        lambda r, t, c: t[3].update(ns=70_000_000),
        lambda r, t, c: t[3].update(returned=False),
        lambda r, t, c: t[3].update(text="fixture"),
        lambda r, t, c: t.__setitem__(3, None),
        lambda r, t, c: r[3].update(started=False, marks=None, probe_ns=None),
        lambda r, t, c: c.update(trace="fixture"),
        lambda r, t, c: c.update(wall_ns=c["wall_ns"] - 1),
        lambda r, t, c: c.update(cpu_ns=True),
        lambda r, t, c: c.update(max_rss_kib=0),
    ],
)
def test_reject_forged_clock_or_hidden_output(mutate):
    bound, n, rows, times, cost = _trial()
    mutate(rows, times, cost)
    with pytest.raises(Invalid):
        run._receipt(bound, n, rows, times, cost)


def test_reopen_requires_exact_pin_and_canonical_body(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "_offline", lambda: None)
    root = tmp_path.resolve()
    folder = root / "rv394-synth"
    folder.mkdir(mode=0o700)
    root.chmod(0o700)
    paths = [None] * 4
    monkeypatch.setattr(run, "_identity", lambda *_: _trial()[0])
    monkeypatch.setattr(run, "_measure", lambda root, samples, i: _trial(i)[2:])
    one = run.run(root, paths, "synth", 1, [])
    with pytest.raises(Invalid):
        run.run(root, paths, "synth", 1, [])
    two = run.run(root, paths, "synth", 2, [])
    assert run.run(root, paths, "synth", 1, [one]) == one
    assert '"same":24' in run.run(root, paths, "synth", None, [one, two])
    with pytest.raises(Invalid):
        run.run(root, paths, "synth", None, [two, one])
    path = folder / "pass-1.json"
    doc = run.store.record(path.read_bytes(), "synthetic")
    doc["clocks"]["late"] += 1
    raw = encode(doc)
    path.write_bytes(raw)
    for seal in (one, sha(raw)):
        with pytest.raises(Invalid):
            run.run(root, paths, "synth", 1, [seal])


@pytest.fixture
def lab():
    pytest.importorskip("grpc")
    pytest.importorskip("google.protobuf")
    return (
        importlib.import_module("parallel_uds"),
        importlib.import_module("test_private_spanish_uds"),
    )


@pytest.mark.parametrize(
    "piece,mutate",
    [
        ("core", lambda m: setattr(m, "text", "fixture")),
        ("core", lambda m: setattr(m, "no_speech_prob", 0.8)),
        ("peaks", lambda m: setattr(m.wake_replay, "probe_peak", 0.5)),
        ("rates", lambda m: setattr(m.wake_replay.rates, "frame_11", 12)),
        ("literal", lambda m: m.wake_replay.ClearField("literal_probe")),
        ("pair", lambda m: m.wake_replay.ClearField("spanish_pair")),
        ("pair", lambda m: m.wake_replay.spanish_pair.lead160.ClearField("action")),
        (None, lambda m: setattr(m, "latency_ms", 250)),
    ],
)
def test_compare_complete_wire_with_only_latency_excluded(lab, piece, mutate):
    u, f = lab
    msg = f.reply()
    a = u._layers(msg)
    mutate(msg)
    b = u._layers(msg)
    assert [k for k in a if a[k] != b[k]] == ([] if piece is None else [piece])
    assert b.keys() == a.keys() == {"core", "peaks", "rates", "literal", "pair"}


def test_rows_expose_no_payload_or_digest_and_preserve_b_same_request(lab):
    u, f = lab
    x = f.sample()
    pcm = np.frombuffer(x.audio, np.float32)
    calls = []

    class Probe:
        def start(self, a, grant, deadline):
            assert a is pcm
            calls.append(grant)
            return 1

        def finish(self, ticket):
            assert ticket == 1
            return (2, 0, 1, 2)

    async def lane(a, opts, **kw):
        return f.reply()

    wrapper = u._Overlap(lane, Probe())

    class Socket:
        async def Transcribe(self, request, timeout):
            assert (
                timeout == 18
                and request.pcm_f32le == x.audio
                and request.include_literal_probe
            )
            assert (
                request.mode == u.sr.pb.STT_MODE_REVIEW
                and request.spanish_pair_recipe == 1
            )
            recipe = u.review.ReplayRequest(
                lambda: 17.0,
                include_rates=True,
                include_literal=True,
                spanish_pair_recipe=1,
                revoked=threading.Event(),
            )
            return await wrapper.transcribe(
                pcm, u.review._OPTIONS, timing=None, replay=recipe
            )

    rows = asyncio.run(u._exercise(Socket(), [(x, "BA")], wrapper))
    assert len(calls) == 1 and rows[0]["marks"] == [2, 0, 1, 2]
    assert rows[0]["B"]["pair"] and all(rows[0]["equal"].values())
    assert x.key.encode() not in encode(rows) and f.TEXT.encode() not in encode(rows)


@pytest.mark.parametrize("cancel", ["revoked", "changed", "late", "error", "cancelled"])
def test_no_return_after_release_or_deadline(lab, cancel):
    u, f = lab
    x = f.sample()
    pcm = np.frombuffer(x.audio, np.float32)
    c = []

    class Probe:
        def start(self, *args):
            return 7

        def finish(self, ticket):
            c.append(ticket)
            return (2, 0, 1, 2)

    async def lane(a, opts, *, timing, replay):
        if cancel == "changed":
            replay.revoked = threading.Event()
        if cancel == "revoked":
            replay.revoked.set()
        if cancel == "late":
            replay.remaining = lambda: 0.1
        if cancel == "error":
            raise ValueError
        if cancel == "cancelled":
            raise asyncio.CancelledError
        return f.reply()

    wrapper = u._Overlap(lane, Probe())
    wrapper.arm(x, "B")
    grant = u.review.ReplayRequest(
        lambda: 17.0,
        include_rates=True,
        include_literal=True,
        spanish_pair_recipe=1,
        revoked=threading.Event(),
    )

    def invoke():
        asyncio.run(
            wrapper.transcribe(pcm, u.review._OPTIONS, timing=None, replay=grant)
        )

    if cancel in ("error", "cancelled"):
        with pytest.raises(ValueError if cancel == "error" else asyncio.CancelledError):
            invoke()
    else:
        invoke()
    status = "failed" if cancel in ("cancelled", "error") else "ok"
    assert wrapper.result(status)["marks"] is None and c == [7]


def test_late_clock_is_assigned_only_to_its_original_wave(lab):
    u, f = lab
    agenda = u.uds._agenda(f.bank(), 1)
    meter = u._Meter(None)
    rows = [dict(slot=s.slot, started=True) for s, _ in agenda]
    windows = [(s.slot, i * 11, i * 11 + 10) for i, (s, _) in enumerate(agenda)]
    meter.reads = [(agenda[0][0].key, 1, 40, False)]
    clocks = meter.attach(agenda, rows, windows)
    assert clocks[0] == dict(offset_ns=1, ns=39, returned=False) and all(
        c is None for c in clocks[1:]
    )
    for bad in ((agenda[0][0].key, 11, 45, False), (agenda[0][0].key, 1, 40, False)):
        meter.reads.append(bad)
        with pytest.raises(Invalid):
            meter.attach(agenda, rows, windows)
        meter.reads.pop()

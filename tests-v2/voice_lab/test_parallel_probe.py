"""RV394. Synthetic CPU-only ownership, admission and cancellation tests."""

from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
import logging
import threading
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

import parallel_probe as lab

_LIMIT = 1000
_WAIT = 4
_OK = (2, 0, 1, 2)
_Marks = namedtuple("Marks", "address caution target action")


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    state = SimpleNamespace(now=1)
    monkeypatch.setattr(lab, "monotonic_ns", lambda: state.now)
    return state


def signal(n=5120):
    return np.linspace(-1, 1, n, dtype=np.float32)


@contextmanager
def opened(decode):
    probe = lab.Probe(decode)
    try:
        yield probe
    finally:
        probe.close()
        probe.join()


def settled(probe):
    # Only tests may wait for the native worker. finish() is a single observation.
    with probe._cv:
        assert probe._cv.wait_for(
            lambda: probe._slot is None or probe._slot.done, timeout=_WAIT
        )


@pytest.mark.parametrize("n", [5120, 5121, 64000])
@pytest.mark.parametrize("writable", [False, True])
def test_borrows_exact_readonly_samples_and_returns_only_plain_integers(n, writable):
    pcm = signal(n)
    pcm.setflags(write=writable)
    checks = []

    def decode(x, stop):
        checks.append(
            (np.shares_memory(x, pcm), x.flags.writeable, stop(), threading.get_ident())
        )
        np.testing.assert_array_equal(x, pcm)
        with pytest.raises(ValueError):
            x[0] = 0
        with pytest.raises(ValueError):
            x.setflags(write=True)
        return _Marks(*_OK)

    grant = threading.Event()
    with opened(decode) as probe:
        ticket = probe.start(pcm, grant, _LIMIT)
        assert ticket is not None
        settled(probe)
        assert probe.finish(object()) is None
        result = probe.finish(ticket)
        assert type(result) is tuple and result == _OK
        assert probe.finish(ticket) is None
    assert len(checks) == 1 and checks[0][:3] == (True, False, False)
    assert checks[0][3] != threading.get_ident()
    assert pcm.flags.writeable is writable and not grant.is_set()
    np.testing.assert_array_equal(pcm, signal(n))


def test_invalid_inputs_never_occupy_the_lane_or_replace_completed_work(clock):
    pcm = signal()
    revoked = threading.Event()
    revoked.set()
    live = threading.Event()
    calls = []
    bad = [
        None,
        memoryview(pcm),
        signal(5119),
        signal(64001),
        pcm[:, None],
        pcm.astype("f8"),
        pcm.astype(">f4"),
        pcm.view(np.dtype("f4", metadata={"unit": "synthetic"})),
        pcm.view(np.ma.MaskedArray),
    ]
    for value in (np.nan, np.inf, -np.inf, 1.0001, -1.0001):
        x = pcm.copy()
        x[-1] = value
        bad.append(x)
    with opened(lambda x, stop: calls.append(x.size) or _OK) as probe:
        for x in bad:
            assert probe.start(x, live, _LIMIT) is None
        for deadline in (None, False, True, 0, clock.now, 100.0, np.int64(999)):
            assert probe.start(pcm, live, deadline) is None
        for event in (None, True, object(), revoked):
            assert probe.start(pcm, event, _LIMIT) is None
        ticket = probe.start(pcm, live, _LIMIT)
        assert ticket is not None
        settled(probe)
        assert probe.start(pcm, revoked, _LIMIT) is None
        assert probe.start(pcm, live, clock.now) is None
        assert probe.start(pcm, live, _LIMIT) is None
        assert probe.finish(ticket) == _OK
    assert calls == [5120] and revoked.is_set() and not live.is_set()


@pytest.mark.parametrize(
    "result",
    [
        None,
        "synthetic-private",
        list(_OK),
        (),
        _OK[:-1],
        (*_OK, 0),
        (True, 0, 0, 0),
        (1, False, 0, 0),
        (2, 0, np.int32(1), 2),
        (2, 0, 1, 2.0),
        (-1, 0, 0, 0),
        (3, 0, 0, 0),
        (2, 5, 0, 0),
        (1, -1, 0, 0),
        (2, 0, 4, 1),
        (2, 0, -1, 1),
        (2, 0, 1, -1),
        (2, 0, 1, 5),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (1, 0, 1, 1),
        (2, 1, 1, 1),
        (2, 0, 0, 1),
    ],
)
def test_rejects_untyped_incomplete_or_inconsistent_return(result):
    with opened(lambda pcm, stop: result) as probe:
        ticket = probe.start(signal(), threading.Event(), _LIMIT)
        assert ticket is not None
        settled(probe)
        assert probe.finish(ticket) is None


def test_reuses_one_thread_never_a_ticket_or_a_result():
    ids = []
    values = [(0, 0, 0, 0), (1, 4, 3, 0), (2, 0, 3, 4), _OK]

    def decode(pcm, stop):
        ids.append(threading.get_ident())
        return values[len(ids) - 1]

    prior = None
    with opened(decode) as probe:
        for expected in values:
            ticket = probe.start(signal(), threading.Event(), _LIMIT)
            assert ticket is not None and ticket is not prior
            settled(probe)
            assert probe.finish(prior) is None
            assert probe.finish(ticket) == expected
            prior = ticket
    assert len(set(ids)) == 1


@pytest.mark.parametrize("action", ["finish", "close", "expire", "revoke"])
def test_cancel_drops_late_result_and_holds_lane_until_native_exit(clock, action):
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()
    grant = threading.Event()
    observed = []

    def decode(pcm, stop):
        entered.set()
        if not release.wait(_WAIT):
            exited.set()
            return None
        observed.append(stop())
        exited.set()
        return _OK

    with opened(decode) as probe:
        try:
            ticket = probe.start(signal(), grant, _LIMIT)
            assert ticket is not None and entered.wait(_WAIT)
            if action == "expire":
                clock.now = _LIMIT
            elif action == "revoke":
                grant.set()
            elif action == "close":
                probe.close()
                probe.close()
            assert probe.finish(ticket) is None
            assert not exited.is_set()
            for _ in range(64):
                assert probe.start(signal(), threading.Event(), 2 * _LIMIT) is None
        finally:
            release.set()
        settled(probe)
        assert observed == [True] and probe.finish(ticket) is None
        assert grant.is_set() == (action == "revoke")
        next_ticket = probe.start(signal(), threading.Event(), 2 * _LIMIT)
        if action == "close":
            assert next_ticket is None
        else:
            assert next_ticket is not None
            settled(probe)
            assert probe.finish(ticket) is None and probe.finish(next_ticket) == _OK
            assert observed == [True, False]


@pytest.mark.parametrize("action", ["close", "expire", "revoke"])
def test_check_again_at_finish_even_after_valid_completion(clock, action):
    grant = threading.Event()
    with opened(lambda pcm, stop: _OK) as probe:
        ticket = probe.start(signal(), grant, _LIMIT)
        assert ticket is not None
        settled(probe)
        if action == "close":
            probe.close()
        elif action == "expire":
            clock.now = _LIMIT
        else:
            grant.set()
        assert probe.finish(ticket) is None and probe.finish(ticket) is None
    assert grant.is_set() == (action == "revoke")


def test_exactly_one_claim_and_one_delivery_under_competition():
    pcm = signal()
    grant = threading.Event()
    calls = []
    with (
        opened(lambda x, stop: calls.append(1) or _OK) as probe,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        tickets = list(pool.map(lambda _: probe.start(pcm, grant, _LIMIT), range(32)))
        (winner,) = [t for t in tickets if t is not None]
        settled(probe)
        results = list(pool.map(probe.finish, [winner] * 32))
        assert results.count(_OK) == 1 and results.count(None) == 31
    assert calls == [1] and not grant.is_set()


@pytest.mark.parametrize("failure", [False, True])
def test_idle_thread_and_escaped_stop_own_no_pcm_error_or_text(failure, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    refs, callbacks = [], []

    class NativeError(Exception):
        pass

    def decode(x, stop):
        callbacks.append(stop)
        refs.append(weakref.ref(x))
        if failure:
            error = NativeError("private-synthetic-marker", x)
            refs.append(weakref.ref(error))
            raise error
        return _OK

    def submit(probe):
        pcm = signal()
        refs.append(weakref.ref(pcm))
        return probe.start(pcm, threading.Event(), _LIMIT)

    with opened(decode) as probe:
        ticket = submit(probe)
        assert ticket is not None
        settled(probe)
        gc.collect()
        assert callbacks and all(ref() is None for ref in refs)
        assert probe.finish(ticket) == (None if failure else _OK)
        assert callbacks[0]()
    assert not caplog.records and capsys.readouterr() == ("", "")


@pytest.mark.parametrize("action", ["finish", "close", "expire", "revoke"])
def test_abandon_between_admission_and_native_handoff(action, clock):
    grant = threading.Event()
    calls = []
    with opened(lambda x, stop: calls.append(1) or _OK) as probe:
        pcm = signal()
        ref = weakref.ref(pcm)
        # Hold the handoff mutex across admission so the worker cannot win the race.
        with probe._cv:
            ticket = probe.start(pcm, grant, _LIMIT)
            assert ticket is not None
            del pcm
            if action == "finish":
                assert probe.finish(ticket) is None
            elif action == "close":
                probe.close()
            elif action == "expire":
                clock.now = _LIMIT
            else:
                grant.set()
        settled(probe)
        assert probe.finish(ticket) is None and calls == []
        assert ref() is None
        assert grant.is_set() == (action == "revoke")


@pytest.mark.parametrize("action", ["expire", "revoke"])
def test_expired_or_withdrawn_completion_cannot_displace_a_current_ticket(
    action, clock
):
    values = iter([_OK, (1, 0, 0, 0)])
    old, new = threading.Event(), threading.Event()
    with opened(lambda x, stop: next(values)) as probe:
        first = probe.start(signal(), old, _LIMIT)
        assert first is not None
        settled(probe)
        if action == "expire":
            clock.now = _LIMIT
        else:
            old.set()
        second = probe.start(signal(), new, _LIMIT + 1)
        assert second is not None
        settled(probe)
        assert probe.finish(first) is None
        assert probe.finish(second) == (1, 0, 0, 0)
    assert not new.is_set() and old.is_set() == (action == "revoke")


def test_withdrawal_during_validation_prevents_handoff(monkeypatch):
    live = threading.Event()
    calls = []
    times = iter([1, _LIMIT])
    with opened(lambda x, stop: calls.append(1) or _OK) as probe:
        monkeypatch.setattr(lab, "monotonic_ns", lambda: next(times))
        assert probe.start(signal(), live, _LIMIT) is None
    assert not calls and not live.is_set()


def test_wrong_owner_cannot_observe_or_cancel_another_ticket():
    grant = threading.Event()
    with (
        opened(lambda x, stop: _OK) as first,
        opened(lambda x, stop: (0, 0, 0, 0)) as second,
    ):
        ticket = first.start(signal(), grant, _LIMIT)
        other = second.start(signal(), grant, _LIMIT)
        assert ticket is not None and other is not None
        settled(first)
        settled(second)
        assert first.finish(other) is None and second.finish(ticket) is None
        assert first.finish(ticket) == _OK and second.finish(other) == (0, 0, 0, 0)
    assert not grant.is_set()


@pytest.mark.parametrize("action", ["expire", "revoke"])
def test_stop_sees_withdrawal_before_finish_and_never_writes_to_grant(
    monkeypatch, action, clock
):
    grant, entered, leave = threading.Event(), threading.Event(), threading.Event()
    revoke = grant.set
    writes, observed = [], []
    monkeypatch.setattr(grant, "set", lambda: writes.append("set"))
    monkeypatch.setattr(grant, "clear", lambda: writes.append("clear"))

    def decode(pcm, stop):
        entered.set()
        assert leave.wait(_WAIT)
        observed.append(stop())
        return _OK

    with opened(decode) as probe:
        try:
            ticket = probe.start(signal(), grant, _LIMIT)
            assert ticket is not None and entered.wait(_WAIT)
            if action == "revoke":
                revoke()
            else:
                clock.now = _LIMIT
        finally:
            leave.set()
        settled(probe)
        assert observed == [True] and probe.finish(ticket) is None
    assert not writes and grant.is_set() == (action == "revoke")


def test_native_cancellation_never_reaches_thread_hook_or_poisons_next_request(
    caplog, capsys, monkeypatch
):
    class NativeCancelled(BaseException):
        pass

    leaked, calls = [], []
    monkeypatch.setattr(threading, "excepthook", leaked.append)

    def decode(pcm, stop):
        calls.append(threading.get_ident())
        if len(calls) == 1:
            raise NativeCancelled("private-synthetic-marker")
        return _OK

    with opened(decode) as probe:
        for expected in (None, _OK):
            ticket = probe.start(signal(), threading.Event(), _LIMIT)
            assert ticket is not None
            settled(probe)
            assert probe.finish(ticket) == expected
    assert len(calls) == 2 and calls[0] == calls[1]
    assert not leaked and not caplog.records and capsys.readouterr() == ("", "")

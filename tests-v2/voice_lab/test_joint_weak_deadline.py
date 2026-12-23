"""NV718. Synthetic frame markers and a scripted monotonic clock."""

import hashlib
import math
import struct
from types import SimpleNamespace

import pytest

from experiment import Invalid
import joint_weak_deadline as deadline
from test_weak_bound import _feed, _probe

FRAME = 2560
NS = 80_000_000
PASS = (0.99, 1.0, True)
LOW = math.nextafter(0.99, 0.0)


def _frame(i):
    return struct.pack("<hh", i, -i) * 640 if i > 0 else bytes(FRAME)


def _clip(tick):
    return b"".join(_frame(i) for i in range(tick - 18, tick + 1))


def _pin(raw):
    return hashlib.sha256(raw).hexdigest()


RAW = b"".join(_frame(i) for i in range(1, 26))
PIN = _pin(_clip(16))


def _clock(monkeypatch, elapsed, events=None):
    # Large absolute values expose accidental floating-point clock arithmetic.
    t0 = 2**60
    times = iter((t0, t0 + elapsed))

    def now():
        if events is not None:
            events.append("clock")
        return next(times)

    monkeypatch.setattr(deadline, "time", SimpleNamespace(perf_counter_ns=now))


@pytest.mark.parametrize("p12", [None, 12, 25])
def test_no_proposal_does_not_read_or_charge_time(monkeypatch, p12):
    monkeypatch.setattr(deadline, "time", None)
    got = deadline.decide(RAW, p12, None, None, None)
    assert got == dict(
        tick=None,
        window=None,
        votes=None,
        probabilities=None,
        elapsed_ns=None,
        completion=None,
        first=dict(p12=p12, segmental=None, union=p12),
    )


@pytest.mark.parametrize("tick", [16, 17, 18, 19, 20, 24, 25])
def test_exact_clip_only_before_or_at_tick_and_identity_inside_clock(monkeypatch, tick):
    clip = _clip(tick)
    events = []

    def digest(data):
        events.append(("hash", data))
        return _pin(data)

    def read(data):
        assert type(data) is bytes
        events.append(("read", data))
        return PASS

    monkeypatch.setattr(deadline, "sha", digest)
    other = (
        b"\xff" * (max(0, tick - 19) * FRAME)
        + RAW[max(0, tick - 19) * FRAME : tick * FRAME]
        + b"\xab" * ((25 - tick) * FRAME)
    )
    for raw in (RAW, other):
        events.clear()
        _clock(monkeypatch, 0, events)
        got = deadline.decide(raw, None, tick, _pin(clip), read)
        assert events == ["clock", ("hash", clip), ("read", clip), "clock"]
        assert got == dict(
            tick=tick,
            window=_pin(clip),
            votes=(True, True, True),
            probabilities=(0.99, 1.0),
            elapsed_ns=0,
            completion=tick,
            first=dict(p12=None, segmental=tick, union=tick),
        )


@pytest.mark.parametrize(
    ("delay", "p12", "end", "union"),
    [
        (1, 18, 17, 17),
        (NS - 1, None, 17, 17),
        (NS, 17, 17, 17),
        (NS + 1, 17, 18, 17),
        (2 * NS + 1, 18, 19, 18),
        (9 * NS, None, 25, 25),
        (9 * NS + 1, None, None, None),
        (9 * NS + 1, 25, None, 25),
    ],
)
def test_charge_to_next_boundary_preserving_earlier_p12(
    monkeypatch, delay, p12, end, union
):
    _clock(monkeypatch, delay)
    got = deadline.decide(RAW, p12, 16, PIN, lambda _: PASS)
    assert got["elapsed_ns"] == delay
    assert got["completion"] == end
    assert got["votes"] == (True, True, True)
    assert got["first"] == dict(p12=p12, segmental=end, union=union)


@pytest.mark.parametrize(
    ("result", "votes"),
    [
        ((LOW, 0.99, True), (False, True, True)),
        ((0.99, LOW, True), (True, False, True)),
        ((1.0, 0.99, False), (True, True, False)),
        ((0.0, 0.0, False), (False, False, False)),
    ],
)
def test_individual_veto_keeps_cost_and_evidence(monkeypatch, result, votes):
    _clock(monkeypatch, NS + 1)
    got = deadline.decide(RAW, 20, 16, PIN, lambda _: result)
    assert got == dict(
        tick=16,
        window=PIN,
        votes=votes,
        probabilities=result[:2],
        elapsed_ns=NS + 1,
        completion=18,
        first=dict(p12=20, segmental=None, union=20),
    )
    assert all(type(v) is bool for v in got["votes"])


def test_replay_hash_and_p12_clock_match_the_original_weak_window(monkeypatch):
    # The eleventh 512-sample VAD block ends in frame 4 (zero-based).
    # WN4 therefore closes at tick 20. The cache's unrelated tick 12 is ignored.
    raw, row = _probe(_feed({20: 0.55, 21: 0.9}), _feed({12: 1.0}), vad=10)
    first = row["first"]
    assert first == dict(p12=21, segmental=20, union=20)
    assert row["native_first"] == 12
    _clock(monkeypatch, NS + 1)
    got = deadline.decide(
        raw, first["p12"], first["segmental"], row["window"], lambda _: PASS
    )
    assert got["first"] == dict(p12=21, segmental=22, union=21)


def test_last_tick_is_never_extended(monkeypatch):
    _clock(monkeypatch, 1)
    got = deadline.decide(RAW, None, 25, _pin(_clip(25)), lambda _: PASS)
    assert got["completion"] is None and got["votes"] == (True, True, True)
    assert got["first"] == dict(p12=None, segmental=None, union=None)


@pytest.mark.parametrize(
    ("p12", "tick", "pin"),
    [
        (11, None, None),
        (26, None, None),
        (12.0, None, None),
        (True, None, None),
        (None, 15, PIN),
        (None, 26, PIN),
        (None, 16.0, PIN),
        (None, True, PIN),
        (16, 16, PIN),
        (15, 16, PIN),
        (None, None, PIN),
        (None, 16, None),
        (None, 16, PIN.upper()),
        (None, 16, PIN.encode()),
        (None, 16, _pin(_clip(17))),
    ],
)
def test_inconsistent_proposal_never_reaches_reader(p12, tick, pin):
    calls = []
    with pytest.raises(Invalid):
        deadline.decide(RAW, p12, tick, pin, calls.append)
    assert not calls


def test_no_partial_or_mutable_signal():
    for raw in (b"", RAW[:-1], RAW[:-2], bytearray(RAW), memoryview(RAW)):
        with pytest.raises(Invalid, match="^nv718_pcm$"):
            deadline.decide(raw, None, None, None, None)


@pytest.mark.parametrize(
    "reply",
    [
        None,
        list(PASS),
        PASS[:2],
        PASS + (False,),
        (True, 1.0, True),
        (1.0, 1, False),
        (1.0, 1.0, 1),
        (math.nan, 1.0, True),
        (0.99, math.inf, True),
        (-0.01, 1.0, True),
        (1.0, 1.01, True),
    ],
)
def test_invalid_read_is_not_a_veto(reply):
    with pytest.raises(Invalid, match="^nv718_result$"):
        deadline.decide(RAW, 19, 16, PIN, lambda _: reply)


def test_backend_error_and_backwards_clock_never_produce_a_record(monkeypatch):
    def fail(_):
        raise OSError("diagnostic")

    with pytest.raises(Invalid, match="^nv718_reader$"):
        deadline.decide(RAW, None, 16, PIN, fail)
    _clock(monkeypatch, -1)
    with pytest.raises(Invalid, match="^nv686_clock$"):
        deadline.decide(RAW, None, 16, PIN, lambda _: PASS)


@pytest.mark.parametrize("stamps", [(True, 2), (1, True), (1.0, 2.0)])
def test_clock_requires_integer_stamps(monkeypatch, stamps):
    monkeypatch.setattr(
        deadline, "time", SimpleNamespace(perf_counter_ns=iter(stamps).__next__)
    )
    with pytest.raises(Invalid, match="^nv718_clock$"):
        deadline.decide(RAW, None, 16, PIN, lambda _: PASS)


def test_reader_validation_preserves_closed_diagnostic_code():
    def bad(_):
        raise Invalid("nv714_probability")

    with pytest.raises(Invalid, match="^nv714_probability$"):
        deadline.decide(RAW, None, 16, PIN, bad)

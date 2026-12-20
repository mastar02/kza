"""Synthetic FT104-D stderr and merged libtest output. No model or log fixture."""

from hashlib import sha256
import json

import pytest

import drop_receipts as lab
from experiment import Invalid


def _line(i, *pairs):
    drops = [dict(stage=stage, cause=cause) for stage, cause in pairs]
    data = dict(ordinal=i, dropped=len(drops), drops=drops)
    return (
        b"FT104 "
        + json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        + b"\n"
    )


WORK = ("secondary_verification", "worker_timeout")
QUEUE = ("secondary_verification", "permit_timeout")
LOSS = ("capture", "discontinuity")
ONE = _line(1, WORK)
NEXT = _line(2)
EVENTS = [{"dropped": 1}, {"dropped": 0}]
HEADER = b"\nrunning 1 test\n"
PREFIX = b"test synthetic_capture ... "
SLOW = b"test synthetic_capture has been running for over 60 seconds\n"
SUMMARY = (
    b"test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; "
    b"115 filtered out; finished in 876.59s\n\n"
)
SERIAL = HEADER + PREFIX + ONE + NEXT + b"ok\n\n" + SUMMARY
PARALLEL = HEADER + ONE + NEXT + PREFIX + b"ok\n\n" + SUMMARY


def test_native_vocabulary_and_repeated_pairs_keep_order():
    # SHA of the sorted JSON tuple list extracted directly from REASONS in
    # 5d02694518f06da09455b50eb796b12c8aa9294d, not from the Python table.
    pairs = sorted((s, c) for s, causes in lab._REASONS.items() for c in causes)
    assert len(set(pairs)) == len(pairs) == 40
    canonical = json.dumps(pairs, separators=(",", ":")).encode()
    assert (
        sha256(canonical).hexdigest()
        == "2686c950e2a2f286ad7b18e860583d57e6c0b3ad2875e1c5d44b83d6839ee2fe"
    )
    log = _line(1, *pairs) + _line(2, WORK, QUEUE, WORK) + _line(3)
    events = [{"dropped": 40}, {"dropped": 3, "other": "unused"}, {"dropped": 0}]
    assert lab.parse(log, events) == [pairs, [WORK, QUEUE, WORK], []]


@pytest.mark.parametrize(
    "log",
    [
        ONE + NEXT,
        SERIAL,
        SERIAL.replace(NEXT, SLOW + NEXT),
        PARALLEL,
        PARALLEL.replace(NEXT, SLOW + NEXT),
        HEADER + ONE + NEXT + b".\n" + SUMMARY,
        HEADER + ONE + SLOW + NEXT + b".\n" + SUMMARY,
    ],
)
def test_plain_stderr_or_complete_nocapture_output(log):
    assert lab.parse(log, EVENTS) == [[WORK], []]


@pytest.mark.parametrize(
    "log",
    [
        b"",
        ONE,
        NEXT + ONE,
        ONE + ONE,
        ONE + NEXT + NEXT,
        ONE + _line(3),
        ONE + NEXT[:-1],
        ONE + NEXT[:-3] + b"\n",
        ONE + NEXT.replace(b"FT104", b"FT 104"),
        ONE.rstrip() + NEXT,
        b"notice " + ONE + NEXT,
        ONE + b"extra\n" + NEXT,
        b" " + ONE + NEXT,
        ONE + PREFIX + NEXT,
        ONE + NEXT.replace(b"FT104 ", b"FT104  "),
        ONE + NEXT.replace(b"FT104 ", b"FT104\t"),
        ONE + NEXT.replace(b"}", b"} trailing"),
        ONE + NEXT.replace(b"\n", b"\r\n"),
        ONE + b"\n" + NEXT,
        ONE + NEXT + b"FT1",
        SERIAL.replace(b"running 1", b"running 2"),
        SERIAL.replace(PREFIX, b"test synthetic_capture .. "),
        SERIAL.replace(PREFIX, PREFIX + PREFIX),
        SERIAL.replace(NEXT, PREFIX + NEXT),
        SERIAL.replace(b"ok\n\n", b"FAILED\n\n"),
        SERIAL.replace(b"ok\n\n", PREFIX + b"ok\n\n"),
        SERIAL.replace(b"1 passed", b"0 passed"),
        SERIAL.replace(b"0 failed", b"1 failed"),
        SERIAL.replace(SUMMARY, b""),
        SERIAL[:-1],
        SERIAL + b"extra\n",
        SERIAL.replace(NEXT, SLOW + SLOW + NEXT),
        HEADER + ONE + SLOW + SLOW + NEXT + b".\n" + SUMMARY,
        HEADER + ONE + NEXT + b"F\n" + SUMMARY,
        PARALLEL.replace(NEXT, SLOW + SLOW + NEXT),
        PARALLEL.replace(PREFIX, b"test unrelated ... "),
        PARALLEL.replace(NEXT, SLOW.replace(b"60", b"55") + NEXT),
        PARALLEL.replace(ONE, ONE + b"test unrelated ... ok\n"),
        PARALLEL + SUMMARY,
    ],
)
def test_duplicate_missing_reordered_truncated_or_interleaved(log):
    with pytest.raises(Invalid, match="^ft104_"):
        lab.parse(log, EVENTS)


@pytest.mark.parametrize(
    "event",
    [
        None,
        [],
        {},
        {"dropped": True},
        {"dropped": 1.0},
        {"dropped": "1"},
        {"dropped": -1},
        {"dropped": 257},
    ],
)
def test_event_dropped_must_be_bounded_integer(event):
    with pytest.raises(Invalid, match="^ft104_event$"):
        lab.parse(ONE, [event])


@pytest.mark.parametrize(
    "item",
    [None, {"stage": [], "cause": WORK[1]}, {"stage": WORK[0], "cause": {}}],
)
def test_malformed_single_pair_reaches_pair_check(item):
    log = (
        b"FT104 "
        + json.dumps(dict(ordinal=1, dropped=1, drops=[item])).encode()
        + b"\n"
    )
    with pytest.raises(Invalid, match="^ft104_pair$"):
        lab.parse(log, [{"dropped": 1}])


@pytest.mark.parametrize("event", [[], None, tuple(EVENTS), EVENTS * 769])
def test_exact_event_inventory(event):
    with pytest.raises(Invalid, match="^ft104_events$"):
        lab.parse(ONE, event)


@pytest.mark.parametrize(
    "log",
    [
        ONE.replace(b'"ordinal":1', b'"ordinal":true'),
        ONE.replace(b'"dropped":1', b'"dropped":true'),
        ONE.replace(b'"ordinal":1', b'"ordinal":1e0'),
        ONE.replace(b'"dropped":1', b'"dropped":1e0'),
        ONE.replace(b'"dropped":1', b'"dropped":0'),
        ONE.replace(b'"dropped":1', b'"dropped":1,"dropped":1'),
        ONE.replace(b'"stage":', b'"stage":"other","stage":'),
        ONE.replace(b'"cause":', b'"cause":"worker_timeout","cause":'),
        ONE.replace(b'"cause":', b'"other":0,"cause":'),
        ONE.replace(b'"cause":', b'"other":'),
        ONE.replace(b'"ordinal":', b'"extra":null,"ordinal":'),
        ONE.replace(b'"stage":', b'"stage":[], "ignored":'),
        ONE.replace(b'"secondary_verification"', b"{}"),
        ONE.replace(b'"worker_timeout"', b"null"),
        ONE.replace(b'"worker_timeout"', b'["worker_timeout"]'),
        ONE.replace(b'"worker_timeout"', b'"worker_\\u0074imeout"'),
        ONE.replace(b'"drops":[', b'"drops":[null,'),
        ONE.replace(b'"ordinal":1', b'"ordinal":'),
        ONE.replace(b'"ordinal":1', b'"ordinal":' + b"9" * 5000),
        ONE.replace(b'"ordinal":1', b'"ordinal":' + b"[" * 3000 + b"]" * 3000),
        _line(1, ("capture", "worker_timeout")),
        _line(1, ("secondary_enqueue", "permit_timeout")),
        _line(1, ("not_registered", "next_turn")),
        _line(1, ("capture", "unknown")),
    ],
)
def test_exact_schema_and_open_strings_rejected(log):
    with pytest.raises(Invalid, match="^ft104_"):
        lab.parse(log, EVENTS[:1])


def test_no_raw_error_or_exception_context_and_no_console(capsys):
    for raw in [b'"private"', b'"private', b'"private\xff"', b"private"]:
        line = ONE.replace(b'"worker_timeout"', raw)
        with pytest.raises(Invalid, match="^ft104_[a-z_]+$") as err:
            lab.parse(line, EVENTS[:1])
        assert "private" not in str(err.value)
        assert err.value.__context__ is None
    assert capsys.readouterr() == ("", "")


def test_reconciliation_uses_each_event_even_when_total_unchanged():
    with pytest.raises(Invalid, match="^ft104_counter$"):
        lab.parse(SERIAL, EVENTS[::-1])
    with pytest.raises(Invalid, match="^ft104_counter$"):
        lab.parse(
            _line(1, WORK, LOSS).replace(b'"dropped":2', b'"dropped":1'), EVENTS[:1]
        )
    with pytest.raises(Invalid, match="^ft104_counter$"):
        lab.parse(b'FT104 {"ordinal":1,"dropped":0,"drops":{}}\n', [{"dropped": 0}])


def test_full_stream_and_resource_limits():
    waves = [{"dropped": 0}] * 1536
    assert lab.parse(b"".join(_line(i) for i in range(1, 1537)), waves) == [[]] * 1536
    pairs = [QUEUE] * 256
    assert lab.parse(_line(1, *pairs), [{"dropped": 256}]) == [pairs]
    with pytest.raises(Invalid, match="^ft104_line_size$"):
        lab.parse(b"FT104 " + b"a" * (32 * 1024) + b"\n", EVENTS[:1])
    for bad in [bytearray(ONE), "FT104", None, b"a" * (4 * 1024 * 1024) + b"\n"]:
        with pytest.raises(Invalid, match="^ft104_size$"):
            lab.parse(bad, EVENTS[:1])

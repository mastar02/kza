"""AM568. Synthetic AM1 wires, clocks, permission and local transport."""

from asyncio import CancelledError

import pytest

import ambient_poll as lab
from test_ambient_progress import _row, cross
from test_coverage_poll import _health, _mic, _public, watch

_ERROR = "^ambient_poll_invalid$"
_ROOMS = ("living", "escritorio", "hall", "cocina")


def _private(i, blocks):
    parts = []
    for room in _ROOMS:
        # The measured intervals may overlap the beginning of the study.
        n = blocks.get((i, room), (1 + int(i >= 3)) * 750)
        blob = None
        if n is not None:
            row = _row(
                n, unknown=1, opened=n // 750, ongoing=8 * n // 750, too_short=n // 750
            )
            pack = cross.mixed._scalars
            blob = pack((n,)) + cross.mixed._message(
                13, pack(tuple(row[k] for k in watch._AMBIENT))
            )
        parts.append(_mic(i, room, {6: 3000 + i * 12, 18: blob}))
    return b"".join(parts)


class _Channel:
    def __init__(self):
        self.ns = self.count = self.checks = 0
        self.deny = self.slow = None
        self.responses = {}
        self.blocks = {}
        self.bad = []

    def allow(self):
        self.checks += 1
        return self.checks != self.deny

    def wait(self, seconds):
        self.ns += round(seconds * 1e9)

    def unary_unary(self, path):
        def read(body, *, timeout, wait_for_ready, metadata=None):
            i, step = divmod(self.count, 4)
            name = "GetHealth" if not step else "GetMicrophones"
            if (
                path != "/nexa.v1.AudioService/" + name
                or body != b""
                or wait_for_ready is not False
                or timeout != (2 if step == 2 else 1)
                or metadata
                != ((("x-nexa-probe-coverage", "am1"),) if step == 2 else None)
                or self.checks != 2 + 5 * i + step
            ):
                self.bad.append(self.count)
            index = self.count
            self.count += 1
            if index == self.slow:
                self.ns += 650_000_000
            if index in self.responses:
                answer = self.responses[index]
                if isinstance(answer, BaseException):
                    raise answer
                return answer
            if step == 0:
                return _health(i)
            if step == 2:
                return _private(i, self.blocks)
            return _public(i)

        return read

    def run(self, n=5):
        return lab.observe(
            watch, self, n, self.allow, now=lambda: self.ns, wait=self.wait
        )


def test_totals_brackets_and_missing_room_are_independent(capsys):
    c = _Channel()
    c.blocks[2, "hall"] = None
    rows = c.run()
    assert c.count == 20 and c.checks == 27 and c.bad == []
    assert set(rows) == set(_ROOMS)
    missing = dict.fromkeys(
        (*lab.am._FIELDS, "open_before", "open_after", "overtaken", "changed"), 0
    )
    assert rows.pop("hall") == dict(missing, baseline=2, missing=1, repeated=2)
    expected = dict(
        _row(unknown=0, opened=1, ongoing=8, too_short=1),
        open_before=0,
        open_after=0,
        baseline=1,
        missing=0,
        repeated=3,
        changed=1,
        overtaken=0,
    )
    assert all(row == expected for row in rows.values())
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("grant", range(1, 28))
def test_each_grant_is_mandatory(grant):
    c = _Channel()
    c.deny = grant
    with pytest.raises(ValueError, match=_ERROR):
        c.run()
    reads = max(0, grant - 2)
    assert c.count == min(20, 4 * (reads // 5) + min(4, reads % 5))
    assert c.bad == [] and c.checks == grant


@pytest.mark.parametrize("index", range(8))
def test_deadline_on_every_rpc(index):
    c = _Channel()
    c.slow = index
    with pytest.raises(ValueError, match=_ERROR):
        c.run()
    assert c.count == index + 1
    assert c.bad == []


@pytest.mark.parametrize(
    "index,reply",
    [
        (0, _health(0, state=3)),
        (4, _health(0)),
        (5, _public(0)),
        (7, _public(0)),
        (7, _public(1, edit={9: 1})),
        (7, _public(1, edit={10: 2000})),
        (7, _public(1, edit={6: 3011})),
        (11, _public(2, edit={16: b""})),
        (9, _public(2, edit={18: b"x"})),
        (10, b""),
        (14, _private(3, {(3, r): None for r in _ROOMS})),
        (18, _private(4, {(4, "living"): 750})),
        (19, _public(4, rooms=_ROOMS[:-1])),
    ],
)
def test_reject_partial_reads_stale_frames_and_resets(index, reply):
    c = _Channel()
    c.responses[index] = reply
    with pytest.raises(ValueError, match=_ERROR):
        c.run()
    assert c.count == index + (2 if index == 18 else 1)
    assert c.bad == []


@pytest.mark.parametrize(
    "cause,expected",
    [
        (OSError("synthetic"), RuntimeError),
        (ValueError("synthetic"), ValueError),
        (KeyError("synthetic"), ValueError),
        (SystemExit(), SystemExit),
        (SystemExit(False), SystemExit),
        (AssertionError("synthetic"), RuntimeError),
        (TypeError("synthetic"), RuntimeError),
        (KeyboardInterrupt("synthetic"), KeyboardInterrupt),
        (GeneratorExit("synthetic"), GeneratorExit),
        (BaseException("synthetic"), BaseException),
        (SystemExit(0), SystemExit),
        (CancelledError("synthetic"), CancelledError),
        (SystemExit("synthetic"), SystemExit),
    ],
)
def test_errors_drop_payload_and_whole_result(cause, expected, capsys):
    c = _Channel()
    c.responses[19] = cause
    with pytest.raises(expected) as found:
        c.run()
    assert found.value.__context__ is found.value.__cause__ is None
    assert c.count == 20 and c.bad == []
    assert type(found.value) is expected
    if expected is SystemExit:
        assert found.value.code == 1
    trace = found.value.__traceback__
    while trace.tb_next is not None:
        trace = trace.tb_next
    assert trace.tb_frame.f_code is lab.observe.__code__
    assert trace.tb_frame.f_locals == {}
    assert "synthetic" not in str(found.value)
    assert capsys.readouterr() == ("", "")


def test_overtaken_is_neither_a_baseline_nor_a_missing_projection():
    m = lab._Meter()
    m.add(_row(unknown=1), 1495, 1495)
    m.add(_row(1500, unknown=1), 1499, 1501)
    m.add(_row(1500, unknown=1), 1504, 1505)
    assert m.out["overtaken"] == 1
    assert m.out["baseline"] == 2
    assert m.out["changed"] == m.out["missing"] == 0


def test_bracket_uses_previous_pre_and_post_even_for_a_repeat():
    m = lab._Meter()
    m.add(_row(unknown=1), 750, 760)
    m.add(_row(unknown=1), 1460, 1470)
    m.add(_row(1500, unknown=1), 1510, 1510)
    assert m.out["repeated"] == m.out["changed"] == 1
    # A replacement of the final counter fits the outer bracket only.
    m = lab._Meter()
    m.add(_row(unknown=1), 750, 760)
    with pytest.raises(ValueError):
        m.add(_row(1500, unknown=1), 2240, 2249)


@pytest.mark.parametrize("n", [None, True, False, 1, 1801, 2.0])
def test_number_of_polls_checked_before_grant(n):
    c = _Channel()
    with pytest.raises(ValueError, match=_ERROR):
        c.run(n)
    assert c.checks == c.count == 0


@pytest.mark.parametrize("grant", [1, "yes", None])
def test_permission_does_not_coerce_truthy_values(grant):
    c = _Channel()
    with pytest.raises(ValueError, match=_ERROR):
        lab.observe(watch, c, 2, lambda: grant)
    assert c.count == 0


@pytest.mark.parametrize("epoch", [-1_000_000_000_000_000_001, 0, 2**63 - 1])
def test_integer_clock_has_no_epoch_or_rounding_dependency(epoch):
    c = _Channel()
    c.ns = epoch
    c.run(2)
    assert c.ns == epoch + 1_001_000_000 and c.count == 8 and not c.bad


@pytest.mark.parametrize("tick", [True, 3.0, float("nan"), float("inf"), None])
def test_invalid_clock_never_reads(tick):
    c = _Channel()
    c.ns = tick
    with pytest.raises(ValueError, match=_ERROR):
        c.run(2)
    assert c.count == 0


@pytest.mark.parametrize("offset", [-1, -1_001_000_001, 799_000_001])
def test_early_backwards_or_late_wakeup_blocks_next_round(offset):
    c = _Channel()

    def shift(delay):
        c.wait(delay)
        c.ns += offset

    with pytest.raises(ValueError, match=_ERROR):
        lab.observe(watch, c, 2, c.allow, now=lambda: c.ns, wait=shift)
    assert c.count == 4 and not c.bad


def test_private_closure_can_overtake_the_pre_read():
    c = _Channel()
    c.responses[1] = _public(0, edit={6: 749})
    c.responses[3] = _public(0, edit={6: 750})
    c.responses[5] = _public(1, edit={6: 761})
    c.responses[7] = _public(1, edit={6: 762})
    rows = c.run(2)
    assert rows["hall"]["overtaken"] == rows["hall"]["baseline"] == 1
    assert all(row["measured_frames"] == 0 for row in rows.values())
    assert c.count == 8 and not c.bad


def test_pending_at_both_edges_is_not_a_second_measured_opening():
    m = lab._Meter()
    m.add(_row(unknown=1, opened=1, ongoing=16), 5000, 5000)
    m.add(_row(1500, unknown=1, opened=2, ongoing=17, published=1), 5010, 5010)
    assert m.out["open_before"] == m.out["open_after"] == 1
    assert m.out["ongoing"] == m.out["opened"] == m.out["published"] == 1


@pytest.mark.parametrize("extra", [1, 149])
def test_historic_gap_cannot_carry_a_segment_across_an_entire_clean_block(extra):
    m = lab._Meter()
    m.add(_row(unknown=2), 5000, 5000)
    second = _row(1500, unknown=2, ongoing=extra)
    m.add(second, 5700, 5701)
    m.add(second, 5750, 5750)
    assert m.out["ongoing"] == extra
    with pytest.raises(ValueError):
        m.add(_row(2250, unknown=2, ongoing=extra + 1), 6400, 6401)


@pytest.mark.parametrize("missing", [True, False])
def test_new_gap_or_missing_baseline_can_start_a_fresh_carry(missing):
    m = lab._Meter()
    m.add(_row(unknown=1), 5000, 5000)
    m.add(_row(1500, unknown=1), 5700, 5701)
    if missing:
        m.add(None, 6000, 6000)
    m.add(_row(2250, unknown=2), 6400, 6401)
    m.add(_row(2250, unknown=2), 6600, 6600)
    m.add(_row(3000, unknown=2, ongoing=149), 7180, 7181)
    assert m.out["ongoing"] == 149 and m.out["baseline"] == 1 + missing


@pytest.mark.parametrize("bad", [True, False, 1.0, 750.0, None])
def test_brackets_are_integer_counters(bad):
    for pre, post in [(bad, 750), (750, bad)]:
        with pytest.raises(ValueError):
            lab._Meter().add(_row(unknown=1), pre, post)


@pytest.mark.parametrize(
    "cause", [PermissionError("synthetic"), ValueError("synthetic")]
)
def test_grant_errors_abort_before_next_call(cause):
    c = _Channel()

    def permission():
        if c.count == 2:
            raise cause
        return c.allow()

    with pytest.raises(RuntimeError, match="^ambient_poll_unavailable$") as caught:
        lab.observe(watch, c, 2, permission)
    assert c.count == 2 and not c.bad
    assert caught.value.__context__ is caught.value.__cause__ is None

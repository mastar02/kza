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
            watch, self, n, self.allow, now=lambda: self.ns / 1e9, wait=self.wait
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


@pytest.mark.parametrize("index", range(8))
def test_deadline_on_every_rpc(index):
    c = _Channel()
    c.slow = index
    with pytest.raises(ValueError, match=_ERROR):
        c.run()
    assert c.count == index + 1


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
    assert c.count <= index + 2


@pytest.mark.parametrize(
    "cause,expected",
    [
        (OSError("synthetic"), ValueError),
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

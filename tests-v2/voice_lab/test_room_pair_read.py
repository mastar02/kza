"""HF172. Synthetic public and HF12 wires, independent clocks, no devices."""

import pytest

import room_pair_read as lab
from test_room_energy_read import Dense, _dense, _field, _mic, watch
from test_xvf_monitor import _payload

# Feasible, distinct counts. Change live_varying every minute so the first
# transition or a skipped minute cannot silently replace a later delta.
_RAW = dict(
    live_zero=101,
    live_unit=25,
    peer_zero=13,
    peer_unit=23,
    both_floor=9,
    mismatch=2,
    live_varying=1460,
    live_raised=915,
    live_strong=305,
    peer_varying=1840,
    peer_raised=910,
    peer_strong=501,
    during_floor_varying=332,
    during_floor_raised=210,
    during_floor_strong=127,
    during_zero_varying=271,
)


def _totals(*minutes, missing=0, skipped=0, observed=0, voice=0, bracket=0):
    raw = {key: value * len(minutes) for key, value in _RAW.items()}
    raw["live_varying"] += sum(minutes)
    return dict(
        accepted=len(minutes),
        missing=missing,
        skipped=skipped,
        observed=observed,
        voice=voice,
        bracket=bracket,
        **raw,
    )


class Pair(Dense):
    """Closed blocks advance at specified private probe numbers, starting at 0."""

    def __init__(self, **changes):
        super().__init__()
        self.changes = changes
        self.missing = {}
        self.probes = []
        self.payload = self.status
        self.blocked = False
        self.delays = {}
        self.delay = 0

    def elapsed(self):
        # Start after several real-length minutes. Dense uses 80 ms frames.
        return 5120 * 80 + (self.sent - 1) * 55 + self.delay

    def status(self, i):
        elapsed = self.elapsed()
        n = elapsed // 80
        edits = None
        # At private probe 220, observe the current strict voice immediately.
        # It is blocked. The next frame has no pending vote to flush.
        if self.blocked and n >= 5120 + 756:
            normal = 1279 + n - int(n > 5120 + 756)
            wake = _field(11, normal) + b"".join(
                _field(k, 1) for k in (9, 12, 14, 16, 19)
            )
            edits = {16: wake}
        return _dense(i, elapsed=elapsed, broken=edits)

    def microphone(self, room, p):
        n, age = divmod(self.elapsed(), 80)
        edits = {6: 1280 + n, 8: 128000 + n * 80, 10: age}
        if p not in self.missing.get(room, ()):
            k = 1 + sum(p >= edge for edge in self.changes.get(room, ()))
            counts = {key: k * v for key, v in _RAW.items()}
            counts["live_varying"] += k * (k - 1) // 2
            edits[18] = _payload(k, True, physical=tuple(counts.values()))
        return _mic(0, room, edits)

    def unary_unary(self, name):
        public = super().unary_unary(name)

        def call(body, *, timeout, wait_for_ready, metadata=None):
            if metadata is None:
                return public(body, timeout=timeout, wait_for_ready=wait_for_ready)
            assert metadata == (("x-nexa-probe-coverage", "hf12"),)
            assert body == b"" and timeout == 2 and wait_for_ready is False
            p = len(self.probes)
            self.probes.append((self.sent, self.checked))
            # Advance both clocks inside the private RPC, after its public poll.
            lag = self.delays.get(p, 0)
            self.delay += lag
            self.time += lag * 1_000_000
            return b"".join(
                self.microphone(room, p)
                for room in ("hall", "living", "cocina", "escritorio")
            )

        return call

    def run(self):
        return lab.measure(
            watch, self, self.guard, now=lambda: self.time, wait=self.wait
        )


def test_two_complete_windows_without_counting_startup_or_repeated_blocks():
    wire = Pair(escritorio=(5, 223), hall=(2, 220, 438), living=(2,))
    wire.missing = {"cocina": range(480), "escritorio": (0, 15, 479)}
    result = wire.run()
    assert wire.sent == 2400 and wire.checked == 5763
    assert wire.probes == [(5 * p + 1, 12 * p + 4) for p in range(480)]
    assert result == dict(
        levels=Dense().run(),
        pairs=dict(
            # The public polls after probes p end at floor((275*p+55)/80).
            # Here the endpoints are 17 -> 767 and 7 -> 756 -> 1506.
            escritorio=_totals(2, missing=3, observed=750, bracket=8),
            hall=_totals(2, 3, observed=1499, voice=749, bracket=16),
            living=_totals(),
            cocina=_totals(missing=480),
        ),
    )
    for row in result["pairs"].values():
        assert all(type(v) is int for v in row.values())


def test_gap_at_either_edge_uses_the_last_poll_with_data_and_can_recover():
    wire = Pair(
        escritorio=(2, 220), hall=(2, 220, 438), living=(3, 221, 439), cocina=(8, 226)
    )
    # A missing probe now spans at least seven frames. A wide middle
    # edge invalidates both neighbouring windows, but not the next one.
    wire.missing = {
        "escritorio": (1,),
        "hall": (219,),
        "living": (2,),
        "cocina": (225,),
    }
    assert wire.run()["pairs"] == dict(
        escritorio=_totals(missing=1, skipped=1),
        hall=_totals(missing=1, skipped=2),
        living=_totals(3, missing=1, skipped=1, observed=749, bracket=8),
        cocina=_totals(missing=1, skipped=1),
    )


def test_only_two_bounded_edges_can_close_a_window():
    wire = Pair(escritorio=(1, 217), living=(2, 218), hall=(2, 222), cocina=(1, 219))
    wire.missing = {"cocina": range(100, 219)}
    assert wire.run()["pairs"] == dict(
        escritorio=_totals(skipped=1),  # 742
        living=_totals(skipped=1),  # 743
        hall=_totals(skipped=1),  # 756
        cocina=_totals(skipped=1, missing=119),
    )
    # Both edges are four frames wide. Neither 743 nor 757 can fit.
    wire = Pair(hall=(5, 225), living=(5, 221), cocina=(261, 479))
    pairs = wire.run()["pairs"]
    assert pairs["hall"] == pairs["living"] == _totals(skipped=1)
    # The last private RPC also has a public successor.
    assert pairs["cocina"] == _totals(2, observed=750, bracket=8)
    wire = Pair(hall=(5, 225))
    wire.delays[100] = 80
    assert wire.run()["pairs"]["hall"] == _totals(skipped=1)  # 758


@pytest.mark.parametrize(
    "left,gap,span,accepted",
    [
        (3, 4, 743, False),
        (3, 4, 745, False),
        (3, 4, 746, True),
        (3, 4, 755, True),
        (3, 4, 756, False),
        (3, 4, 757, False),
        (6, 3, 743, True),
        (6, 3, 757, False),
        (3, 6, 743, False),
        (3, 6, 757, True),
    ],
)
def test_each_public_bracket_only_extends_its_own_side(left, gap, span, accepted):
    def level(frame):
        return frame, 0.0, dict.fromkeys(lab.voice.GUARD, 0) | {"normal": frame - 1}

    b = lab._Blocks()
    opening = 6400
    closing = opening + span
    # Last unchanged sample, first change, last repetition, second change.
    for minute, before, after in (
        (1, opening - left, opening - left + 1),
        (2, opening - 1, opening),
        (2, closing - gap, closing - gap + 1),
        (3, closing - 1, closing),
    ):
        block = watch.coverage_block(_payload(minute, True), raw_pairs=True)
        b.observe(watch, level(before), block)
        b.after(level(after))
    result = b.report(watch)
    if accepted:
        assert result["accepted"] == 1 and result["observed"] == span
        assert result["bracket"] == left + gap
    else:
        assert result == _totals(skipped=1)


@pytest.mark.parametrize("delay", [160, 240])
def test_rpc_time_counts_at_both_sides_of_the_shared_edge(delay):
    wire = Pair(escritorio=(2, 220, 438))
    wire.delays[220] = delay
    expected = (
        _totals(2, 3, observed=1501, bracket=20)
        if delay == 160  # widths 4, 6, 4
        else _totals(skipped=2)  # middle width 7, despite ordinary spans
    )
    assert wire.run()["pairs"]["escritorio"] == expected


def test_observed_is_a_delta_of_guard_cells_including_blocked_voice():
    wire = Pair(living=(2, 220))
    wire.blocked = True
    out = wire.run()
    assert out["levels"]["living"]["blocked_voice"] == 1
    assert out["pairs"]["living"] == _totals(2, observed=750, voice=1, bracket=8)


def _discarded(error):
    assert error.__context__ is error.__cause__ is None
    tb = error.__traceback__
    while tb:
        if tb.tb_frame.f_globals is vars(lab):
            local = tb.tb_frame.f_locals
            assert not local.get("aligned") and not local.get("blocks")
            assert not any(
                isinstance(v, dict) and ("levels" in v or "pairs" in v)
                for v in local.values()
            )
        tb = tb.tb_next


@pytest.mark.parametrize(
    "stop,sent,probes,truthy",
    [
        (4, 1, 0, False),
        (4, 1, 0, True),
        (5, 1, 1, True),
        (5753, 2396, 480, False),
        (5762, 2400, 480, False),
        (5763, 2400, 480, False),
        (5763, 2400, 480, True),
    ],
)
def test_permission_must_cover_both_rpcs_and_the_final_report(
    stop, sent, probes, truthy
):
    wire = Pair(hall=(2, 220, 438))
    wire.before_stop = stop
    if truthy:
        guard = wire.guard
        wire.guard = lambda: guard() or 1  # Truthy is not a grant.
    with pytest.raises(ValueError, match="^room_energy_invalid$") as caught:
        wire.run()
    assert wire.checked == stop and wire.sent == sent and len(wire.probes) == probes
    _discarded(caught.value)


def test_slow_last_private_rpc_still_aborts_before_the_public_gap_limit_is_bypassed():
    wire = Pair(hall=(261, 479))
    wire.delays[479] = 630  # Plus 55 ms to the next poll exceeds 680 ms.
    with pytest.raises(ValueError, match="^room_energy_invalid$") as caught:
        wire.run()
    assert wire.sent == 2396 and len(wire.probes) == 480
    _discarded(caught.value)


@pytest.mark.parametrize("stop", [30, 31])
def test_revoked_before_or_after_next_public_rpc_drops_pending_delta(monkeypatch, stop):
    wire = Pair(hall=(2,))
    wire.before_stop = stop
    cleared = []
    original = lab._Blocks.clear

    def clear(block):
        cleared.append((block, block.pending is not None))
        original(block)

    monkeypatch.setattr(lab._Blocks, "clear", clear)
    with pytest.raises(ValueError, match="^room_energy_invalid$") as caught:
        wire.run()
    assert wire.checked == stop and len(wire.probes) == 3
    assert len(cleared) == 4 and sum(pending for _, pending in cleared) == 1
    for block, _ in cleared:
        assert block.start is block.prior is block.pending is None
        assert not block.totals
    _discarded(caught.value)


@pytest.mark.parametrize("fault", ["missing", "extra", "renamed", "reordered"])
def test_wire_fields_are_closed_before_any_probe(monkeypatch, fault):
    wire = Pair()
    names = tuple(_RAW)
    bad = {
        "missing": names[:-1],
        "extra": (*names, "private-sentinel"),
        "renamed": (*names[:-1], "private-sentinel"),
        "reordered": names[::-1],
    }
    monkeypatch.setattr(watch, "_RAW_PAIRS", bad[fault])
    with pytest.raises(ValueError, match="^room_energy_invalid$") as caught:
        wire.run()
    assert wire.sent == 0 and not wire.probes
    _discarded(caught.value)


@pytest.mark.parametrize(
    "fault,error,reason",
    [
        (Exception, RuntimeError, "unavailable"),
        (OSError, OSError, "transport"),
        (ValueError, ValueError, "invalid"),
    ],
)
def test_final_guard_failure_cannot_escape_or_keep_the_report(fault, error, reason):
    wire = Pair(hall=(2, 220, 438))
    guard = wire.guard

    def late_failure():
        ok = guard()
        if wire.checked == 5763:
            raise fault("private-sentinel")
        return ok

    wire.guard = late_failure
    with pytest.raises(error, match=f"^room_energy_{reason}$") as caught:
        wire.run()
    assert wire.checked == 5763
    _discarded(caught.value)


@pytest.mark.parametrize(
    "changes,missing",
    [
        ((1, 1), ()),  # A double advance already at the first edge.
        ((2, 220), range(2, 220)),  # A missing minute cannot be stitched together.
        ((1, 2, 3, 4), ()),  # Three skipped windows exceed the acquisition budget.
    ],
)
def test_invalid_change_aborts_the_whole_series(changes, missing):
    wire = Pair(hall=changes)
    wire.missing = {"hall": missing}
    with pytest.raises(ValueError, match="^room_energy_invalid$") as caught:
        wire.run()
    _discarded(caught.value)


def test_an_entirely_absent_projection_has_no_hf12_witness():
    # The real HF12 decoder requires one observed room. A missing room in
    # a valid projection, even for the entire run, was counted above.
    wire = Pair()
    wire.missing = {room: (0,) for room in ("escritorio", "hall", "living", "cocina")}
    with pytest.raises(ValueError, match="^room_energy_invalid$") as caught:
        wire.run()
    assert len(wire.probes) == 1
    _discarded(caught.value)


@pytest.mark.parametrize(
    "fault",
    [
        "non_table",
        "no_witness",
        "non_block",
        "absent_room",
        "extra_field",
        "bool",
        "changed_cell",
        "bad_pairs",
        "transport",
        "failure",
    ],
)
def test_bad_private_projection_or_rpc_has_only_a_closed_error(monkeypatch, fault):
    wire = Pair(hall=(2,))
    sample = watch.coverage_snapshot

    def corrupt(*args, **kwargs):
        rows = sample(*args, **kwargs)
        if len(wire.probes) != 3:
            return rows
        if fault == "non_table":
            return list(rows.values())
        if fault == "no_witness":
            return dict.fromkeys(rows)
        if fault == "non_block":
            rows["living"] = list(rows["living"].values())
        elif fault == "absent_room":
            del rows["living"]
        elif fault == "extra_field":
            rows["living"]["private-sentinel"] = 0
        elif fault == "bool":
            # True == 1. Repeated blocks still require structural checks.
            assert rows["living"]["runs"] == 1
            rows["living"]["runs"] = True
        elif fault == "changed_cell":
            rows["living"]["raw_mismatch"] += 2
        elif fault == "bad_pairs":
            # Cumulative counts are feasible, but the one-minute delta
            # would have more strong than raised peer subblocks.
            counts = {key: rows["hall"]["raw_" + key] for key in _RAW}
            counts["peer_strong"] += 500
            rows["hall"] = watch.coverage_block(
                _payload(2, True, physical=tuple(counts.values())), raw_pairs=True
            )
        elif fault == "transport":
            raise OSError("private-sentinel")
        else:
            raise RuntimeError("private-sentinel")
        return rows

    monkeypatch.setattr(watch, "coverage_snapshot", corrupt)
    error, reason = {
        "transport": (OSError, "transport"),
        "failure": (RuntimeError, "unavailable"),
    }.get(fault, (ValueError, "invalid"))
    with pytest.raises(error, match=f"^room_energy_{reason}$") as caught:
        wire.run()
    assert len(wire.probes) == 3
    _discarded(caught.value)

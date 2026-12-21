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
        self.delay = 0

    def wait(self, amount):
        super().wait(amount)
        if self.sent == 100:
            self.time += self.delay * 1_000_000

    def elapsed(self):
        # Start after several real-length minutes. Dense uses 80 ms frames.
        return 5120 * 80 + (self.sent - 1) * 55 + (self.delay if self.sent > 100 else 0)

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
            # floor(275*p/80) gives frame 17 -> 766 and 6 -> 756 -> 1505.
            escritorio=_totals(2, missing=3, observed=749, bracket=7),
            hall=_totals(2, 3, observed=1499, voice=750, bracket=14),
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
    # Missing a single probe can leave a 6-frame edge (permitted) or 7.
    # A wide middle edge invalidates both neighbouring windows.
    wire.missing = {
        "escritorio": (1,),
        "hall": (219,),
        "living": (2,),
        "cocina": (225,),
    }
    assert wire.run()["pairs"] == dict(
        escritorio=_totals(2, missing=1, observed=750, bracket=10),
        hall=_totals(missing=1, skipped=2),
        living=_totals(3, missing=1, skipped=1, observed=750, bracket=7),
        cocina=_totals(2, missing=1, observed=749, bracket=9),
    )


def test_only_two_bounded_edges_can_close_a_window():
    wire = Pair(escritorio=(1, 217), living=(2, 218), hall=(2, 222), cocina=(1, 219))
    wire.missing = {"cocina": range(100, 219)}
    assert wire.run()["pairs"] == dict(
        escritorio=_totals(skipped=1),  # 742
        living=_totals(2, observed=743, bracket=7),
        hall=_totals(2, observed=757, voice=379, bracket=7),
        cocina=_totals(skipped=1, missing=119),
    )
    # One extra frame between the two boundaries. Both brackets still fit.
    wire = Pair(hall=(2, 222))
    wire.delay = 80
    assert wire.run()["pairs"]["hall"] == _totals(skipped=1)  # 758


def test_observed_is_a_delta_of_guard_cells_including_blocked_voice():
    wire = Pair(living=(2, 220))
    wire.blocked = True
    out = wire.run()
    assert out["levels"]["living"]["blocked_voice"] == 1
    assert out["pairs"]["living"] == _totals(2, observed=751, voice=1, bracket=7)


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
    "stop,sent,probes",
    [
        (4, 1, 0),
        (5, 1, 1),
        (5753, 2396, 480),
        (5762, 2400, 480),
        (5763, 2400, 480),
    ],
)
def test_permission_must_cover_both_rpcs_and_the_final_report(stop, sent, probes):
    wire = Pair(hall=(2, 220, 438))
    wire.before_stop = stop
    if stop == 5:
        guard = wire.guard
        wire.guard = lambda: guard() or 1  # Truthy is not a grant.
    with pytest.raises(ValueError, match="^room_energy_invalid$") as caught:
        wire.run()
    assert wire.checked == stop and wire.sent == sent and len(wire.probes) == probes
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
        if fault == "absent_room":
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

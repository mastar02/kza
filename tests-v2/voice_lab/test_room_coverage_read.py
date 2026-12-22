"""HF216. In-memory wires and independent scripted clocks, never a service."""

from asyncio import CancelledError
from builtins import BaseExceptionGroup
from itertools import permutations
import json
import sys

import pytest

import room_coverage_read as lab
from test_room_energy_read import Dense, _field, _mic, watch
from test_room_pair_read import Pair

_MODES = ("hf4", "hf5", "hf6", "hf9", "hf10", "hf12", "hf16", "hf18", "hf20")


def _children(n, data=b""):
    return b"".join(_field(i + 1, data) for i in range(n))


def _projection(mode, frames):
    # One measured zero-opportunity block is distinguishable from no block.
    base = _field(1, frames)
    if mode == "pc2":
        return base + _field(11, b"")
    # A valid private subblock count must not become a public statistic.
    tags = {12: _field(7, 2997), 14: _children(4), 15: _children(3, _children(3))}
    floor = _field(1, frames)
    for tag in range(8, 8 + _MODES.index(mode)):
        floor += _field(tag, tags.get(tag, b""))
    return base + _field(12, floor)


class Matrix(Pair):
    def __init__(self):
        super().__init__()
        self.route = lambda _room, _i, _mode: 750
        self.project = _projection

    def unary_unary(self, name):
        public = Dense.unary_unary(self, name)

        def call(body, *, timeout, wait_for_ready, metadata=None):
            if metadata is None:
                return public(body, timeout=timeout, wait_for_ready=wait_for_ready)
            assert body == b"" and timeout == 2 and wait_for_ready is False
            i = len(self.probes)
            mode = ("hf12", "pc2", _MODES[(i // 5) % 9], "pc2", "hf12")[i % 5]
            assert metadata == (("x-nexa-probe-coverage", mode),)
            self.probes.append((self.sent, self.checked))
            lag = self.delays.get(i, 0)
            self.delay += lag
            self.time += lag * 1_000_000
            result = bytearray()
            for room in ("hall", "living", "cocina", "escritorio"):
                frames = self.route(room, i, mode)
                block = None if frames is None else self.project(mode, frames)
                n, age = divmod(self.elapsed(), 80)
                result += _mic(0, room, {6: 1280 + n, 10: age, 18: block})
            return bytes(result)

        return call

    def run(self):
        return lab.measure(
            watch, self, self.guard, now=lambda: self.time, wait=self.wait
        )


@pytest.mark.parametrize("start, skipped", [(15, 0), (124, 2)])
def test_same_96_missing_out_of_480_have_different_effects_at_block_changes(
    start, skipped
):
    # Exercise the unchanged HF172 decoder and scorer. Only field 18 is
    # withheld, for 96 consecutive private queries in one room.
    wire = Pair(hall=(2, 220, 438), cocina=(2, 220, 438))
    wire.missing = {"hall": range(start, start + 96)}
    out = wire.run()
    assert wire.sent == 2400 and len(wire.probes) == 480
    assert out["levels"]["hall"]["gaps"] == 0
    assert out["levels"]["hall"]["voice_observations"] > 0
    hall = out["pairs"]["hall"]
    assert (hall["missing"], hall["skipped"], hall["accepted"]) == (
        96,
        skipped,
        2 - skipped,
    )
    assert out["pairs"]["cocina"]["accepted"] == 2


def test_actual_watch_decodes_each_projection_with_same_budget_and_public_flow():
    wire = Matrix()

    # A meter-wide gap, an unavailable raw extension, and a transient read.
    def route(room, i, mode):
        if room == "hall" and i < 96:
            return None
        if room == "living" and mode in ("hf12", "hf16", "hf18", "hf20"):
            return None
        if room == "cocina" and i == 4:
            return None
        return 750

    wire.route = route
    out = wire.run()
    assert wire.sent == 2400 and wire.checked == 5763
    assert wire.probes == [(5 * i + 1, 12 * i + 4) for i in range(480)]
    assert set(out) == {"hall", "living", "cocina", "escritorio"}
    for room in out.values():
        assert set(room) == {"public", "probes", "batches", "brackets", "pc2_progress"}
        assert room["public"]["gaps"] == 0 and room["public"]["span_frames"] == 1649
        assert sum(sum(v.values()) for v in room["probes"].values()) == 480
        assert sum(sum(v.values()) for v in room["batches"].values()) == 96
        assert room["brackets"] == dict(n=96, with_gap=0)
    assert out["escritorio"]["probes"]["pc2"] == dict(present=192, missing=0)
    assert out["escritorio"]["probes"]["hf12"] == dict(present=203, missing=0)
    for i, mode in enumerate(_MODES):
        assert out["escritorio"]["batches"][mode]["both"] == 10 + int(i < 6)
        key = "center_only" if i < 5 else "neither"
        assert out["living"]["batches"][mode][key] == 10 + int(i < 6)
    assert out["cocina"]["batches"]["hf4"]["intermittent_hf12"] == 1
    hall = out["hall"]
    assert sum(p["missing"] for p in hall["probes"].values()) == 96
    assert sum(v["missing_anchor"] for v in hall["batches"].values()) == 19
    assert hall["pc2_progress"]["successive"] == dict(same=153, advanced=0, decreased=0)
    assert not any(hall["pc2_progress"]["after_missing"].values())
    # One bracket with a single endpoint must not disclose that interval's
    # voice activity. Only the full-run public count reaches the result.
    assert hall["public"] == dict(
        span_frames=1649,
        observations=1649,
        voice_observations=825,
        gaps=0,
        gap_frames=0,
    )
    assert (
        watch.coverage_block(_projection("hf12", 750), raw_pairs=True)[
            "raw_live_varying"
        ]
        == 2997
    )
    encoded = json.dumps(out)
    for field in (
        "2997",
        "measured_frames",
        "raw_",
        "starts",
        "discard",
        "ignored",
        "unix",
        "rms",
    ):
        assert field not in encoded


def test_real_wire_distinguishes_block_transition_and_missing_version_from_public_gap():
    wire = Matrix()
    wire.delays[2] = 160

    def route(room, i, mode):
        if room == "cocina" and mode == "hf4":
            return None
        if room == "hall":
            return 750 if i < 3 else 1500
        return 750

    wire.route = route
    out = wire.run()
    assert out["hall"]["pc2_progress"]["successive"] == dict(
        same=190, advanced=1, decreased=0
    )
    assert out["hall"]["batches"]["hf4"]["transition"] == 1
    assert out["hall"]["batches"]["hf4"]["both"] == 10
    assert out["hall"]["brackets"] == dict(n=96, with_gap=1)
    assert out["cocina"]["public"]["gaps"] == 1
    assert out["cocina"]["batches"]["hf4"]["hf12_only"] == 11
    assert out["living"]["batches"]["hf4"]["both"] == 11


@pytest.mark.parametrize("index", range(5))
def test_no_visible_member_of_the_bracket_may_disagree_on_position(index):
    statuses = [750] * 5
    statuses[index] = 1500
    assert lab._status(*statuses) == "transition"
    statuses[index] = None
    assert (
        lab._status(*statuses)
        == (
            "intermittent_hf12",
            "missing_anchor",
            "hf12_only",
            "missing_anchor",
            "intermittent_hf12",
        )[index]
    )


def _opaque(wire, error, message):
    with pytest.raises(error, match=f"^{message}$") as exc:
        wire.run()
    assert exc.value.__context__ is exc.value.__cause__ is None
    tb = exc.value.__traceback__
    while tb:
        if tb.tb_frame.f_globals is vars(lab):
            local = tb.tb_frame.f_locals
            assert not local.get("rooms") and not local.get("result")
            assert "rows" not in local
        tb = tb.tb_next


@pytest.mark.parametrize("stop", [4, 5, 16, 17, 28, 29, 40, 41, 52, 53, 5753, 5763])
def test_revocation_before_or_after_each_private_read_and_at_publication(stop):
    wire = Matrix()
    wire.guard = lambda: True if Pair.guard(wire) else 1
    wire.before_stop = stop
    _opaque(wire, ValueError, "room_energy_invalid")
    assert wire.checked == stop
    assert len(wire.probes) == min(480, (stop + 7) // 12)


@pytest.mark.parametrize("mode", ("pc2", *_MODES))
def test_global_absence_is_not_a_room_or_a_zero(mode):
    wire = Matrix()
    wire.route = lambda _r, _i, m: None if m == mode else 750
    _opaque(wire, ValueError, "room_energy_invalid")


def test_partial_invalid_payload_and_failure_abort_even_when_other_rooms_respond():
    wire = Matrix()
    wire.route = lambda r, _i, _m: 751 if r == "living" else 750
    _opaque(wire, ValueError, "room_energy_invalid")

    def fail(room, i, _mode):
        if room == "cocina" and i == 17:
            raise OSError("synthetic-sentinel")
        return 750

    wire = Matrix()
    wire.route = fail
    _opaque(wire, OSError, "room_energy_transport")
    wire = Matrix()
    wire.delays[0] = 630
    _opaque(wire, ValueError, "room_energy_invalid")


def test_pc2_after_unobserved_period_distinguishes_progress_from_old_position():
    wire = Matrix()

    def route(room, i, _mode):
        if room == "escritorio":
            return 1500 if i < 32 else 750
        if 32 <= i < 128:
            return None
        if i < 32:
            return 1500
        return dict(hall=1500, cocina=2250, living=750)[room]

    wire.route = route
    result = wire.run()
    for room, outcome in [
        ("hall", "same"),
        ("cocina", "advanced"),
        ("living", "decreased"),
    ]:
        progress = result[room]["pc2_progress"]
        assert (
            sum(progress["after_missing"].values())
            == progress["after_missing"][outcome]
            == 1
        )
        assert result[room]["public"]["gaps"] == 0
    progress = result["escritorio"]["pc2_progress"]
    assert sum(progress["after_missing"].values()) == 0
    assert progress["successive"] == dict(same=190, advanced=0, decreased=1)


def test_exception_during_final_guard_discards_the_entire_aggregate():
    wire = Matrix()

    def guard():
        if wire.checked == 5762:
            raise RuntimeError("synthetic-sentinel")
        return Pair.guard(wire)

    wire.guard = guard
    _opaque(wire, RuntimeError, "room_energy_unavailable")
    assert len(wire.probes) == 480 and wire.sent == 2400


@pytest.mark.parametrize(
    "delays,affected", [([0], 1), ([4], 1), ([479], 1), ([0, 1, 2, 3, 4, 479], 2)]
)
def test_both_private_edges_are_inside_and_each_bracket_counts_at_most_once(
    delays, affected
):
    wire = Matrix()
    wire.delays = dict.fromkeys(delays, 160)
    out = wire.run()
    assert (wire.sent, len(wire.probes), wire.checked) == (2400, 480, 5763)
    for room in out.values():
        assert room["brackets"] == dict(n=96, with_gap=affected)
        assert room["public"]["gaps"] == len(delays)


def test_delay_between_brackets_only_counts_towards_the_public_total():
    wire = Matrix()

    def wait(amount):
        Pair.wait(wire, amount)
        if wire.sent == 22:  # Public poll 22 already closed the first bracket.
            wire.delay += 160
            wire.time += 160_000_000

    wire.wait = wait
    for room in wire.run().values():
        assert room["public"]["gaps"] == 1
        assert room["brackets"] == dict(n=96, with_gap=0)


@pytest.mark.parametrize("mode,other", tuple(permutations(("pc2", *_MODES), 2)))
def test_wrong_projection_on_actual_wire_is_invalid_for_every_version(mode, other):
    wire = Matrix()
    wire.project = lambda m, n: _projection(other if mode == m else m, n)
    _opaque(wire, ValueError, "room_energy_invalid")


@pytest.mark.parametrize("mode", ("pc2", *_MODES))
def test_invalid_block_multiple_for_every_version(mode):
    wire = Matrix()
    wire.route = lambda room, _i, m: 751 if room == "hall" and m == mode else 750
    _opaque(wire, ValueError, "room_energy_invalid")


def test_last_complete_pc2_position_below_six_hours_on_the_actual_wire():
    wire = Matrix()
    last = 270_000 - 750
    # Dense adds 1280 frames to the synthetic source clock.
    wire.elapsed = lambda: (last - 1280) * 80 + (wire.sent - 1) * 55
    wire.route = lambda *_: last
    for room in wire.run().values():
        assert room["probes"]["pc2"] == dict(present=192, missing=0)
        assert room["pc2_progress"]["successive"] == dict(
            same=191, advanced=0, decreased=0
        )
    assert (wire.sent, len(wire.probes), wire.checked) == (2400, 480, 5763)


def test_sixth_probe_without_public_close_cannot_change_counts():
    room = lab._Room()
    for mode in ("hf12", "pc2", "hf4", "pc2", "hf12"):
        room.private(watch, None, mode, "hf4")
    assert room.batches["hf4"]["missing_anchor"] == 1
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        room.private(watch, dict(measured_frames=750), "pc2", "hf4")
    assert room.window == [None] * 5
    assert room.probes["pc2"] == dict(present=0, missing=2)
    assert room.anchor is None


@pytest.mark.parametrize("bad", [0, -750, 270000, True, None, "750", 750.0])
def test_pc2_obeys_the_same_strict_horizon_and_types_as_the_hf_views(monkeypatch, bad):
    get = watch.coverage_snapshot

    def corrupt(channel, **kwargs):
        rows = get(channel, **kwargs)
        if kwargs.get("starts"):
            if bad is None:
                del rows["hall"]["measured_frames"]
            else:
                rows["hall"]["measured_frames"] = bad
        return rows

    monkeypatch.setattr(watch, "coverage_snapshot", corrupt)
    wire = Matrix()
    _opaque(wire, ValueError, "room_energy_invalid")
    assert len(wire.probes) == 2


@pytest.mark.parametrize(
    "mutation", ("non_dict", "missing", "extra", "wrong_block", "empty")
)
def test_bad_decoded_room_table_fails_before_counting(monkeypatch, mutation):
    get = watch.coverage_snapshot

    def corrupt(channel, **kwargs):
        rows = get(channel, **kwargs)
        if mutation == "non_dict":
            return list(rows.values())
        if mutation == "missing":
            del rows["hall"]
        if mutation == "extra":
            rows["extra"] = None
        if mutation == "wrong_block":
            rows["hall"] = []
        if mutation == "empty":
            return dict.fromkeys(rows)
        return rows

    monkeypatch.setattr(watch, "coverage_snapshot", corrupt)
    wire = Matrix()
    _opaque(wire, ValueError, "room_energy_invalid")
    assert len(wire.probes) == 1


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), CancelledError(), SystemExit(4)])
def test_cancellation_survives_without_retaining_decoded_private_rows(exc):
    wire = Matrix()

    def guard():
        if wire.checked == 4:  # First post-private permission check.
            raise exc
        return Pair.guard(wire)

    wire.guard = guard
    with pytest.raises(type(exc)) as caught:
        wire.run()
    assert caught.value is exc and len(wire.probes) == 1
    tb = exc.__traceback__
    while tb:
        if tb.tb_frame.f_globals is vars(lab):
            assert not {"levels", "rows", "state", "result", "block"}.intersection(
                tb.tb_frame.f_locals
            )
            assert not tb.tb_frame.f_locals.get("rooms")
        tb = tb.tb_next


def _assert_detached(exc):
    assert exc.__cause__ is exc.__context__ is None
    assert not vars(exc)
    assert "synthetic-sentinel" not in str(exc)
    trace = exc.__traceback__
    while trace:
        frame = trace.tb_frame
        if frame.f_globals is vars(lab):
            assert frame.f_code is lab.measure.__code__
            assert not frame.f_locals.get("rooms")
            assert {
                "result",
                "accept",
                "stop",
                "now",
                "wait",
                "failure",
                "state",
            }.isdisjoint(frame.f_locals)
            assert all(
                frame.f_locals[k] is None for k in ("channel", "watch", "allowed")
            )
        assert {"block", "rows", "levels", "raw", "payload"}.isdisjoint(frame.f_locals)
        trace = trace.tb_next


@pytest.mark.parametrize("link", ["cause", "context", "suppressed"])
def test_cancellation_during_error_handling_detaches_the_private_failure(
    monkeypatch, link
):
    def interrupt(self, reader, block, mode, center):
        assert mode == "hf12" and block["raw_live_varying"] == 2997
        try:
            raise ValueError("synthetic-sentinel")
        except ValueError as original:
            if link == "cause":
                raise KeyboardInterrupt() from original
            if link == "suppressed":
                raise KeyboardInterrupt() from None
            raise KeyboardInterrupt()

    monkeypatch.setattr(lab._Room, "private", interrupt)
    wire = Matrix()
    with pytest.raises(KeyboardInterrupt) as exc:
        wire.run()
    assert (wire.sent, len(wire.probes), wire.checked) == (1, 1, 5)
    _assert_detached(exc.value)


def test_nested_interruption_preserves_cancellation_without_reusing_group_children(
    monkeypatch,
):
    source = []

    def interrupt(self, reader, block, mode, center):
        assert block["raw_live_varying"] == 2997
        for stop in (CancelledError(), OSError("synthetic-sentinel")):
            try:
                raise stop
            except BaseException as error:
                source.append((error, error.__traceback__))
        child = BaseExceptionGroup("synthetic-sentinel", [e for e, _ in source])
        raise BaseExceptionGroup("synthetic-sentinel", [SystemExit(4), child])

    monkeypatch.setattr(lab._Room, "private", interrupt)
    wire = Matrix()
    with pytest.raises(BaseExceptionGroup) as exc:
        wire.run()
    assert len(wire.probes) == 1
    exit_, nested = exc.value.exceptions
    cancel, transport = nested.exceptions
    assert type(exit_) is SystemExit and exit_.code == 4
    assert type(cancel) is CancelledError
    assert type(transport) is OSError and transport.args == ("room_energy_transport",)
    for child in (exit_, nested, cancel, transport):
        assert child.__traceback__ is None
        _assert_detached(child)
    _assert_detached(exc.value)
    # A plain cancellation can itself be a shared group member. Cleaning
    # either origin in place would destroy its independent traceback.
    for original, trace in source:
        assert original.__traceback__ is trace and trace is not None
        assert trace.tb_frame.f_code is interrupt.__code__
    assert source[1][0].args == ("synthetic-sentinel",)


def _interrupt_private_probe(monkeypatch, stop):
    def interrupt(self, reader, block, mode, center):
        assert mode == "hf12" and block["raw_live_varying"] == 2997
        raise stop

    monkeypatch.setattr(lab._Room, "private", interrupt)
    wire = Matrix()
    with pytest.raises(BaseException) as caught:
        wire.run()
    assert (wire.sent, len(wire.probes), wire.checked) == (1, 1, 5)
    _assert_detached(caught.value)
    return caught.value


def test_small_group_at_the_budget_keeps_all_cancellations(monkeypatch):
    leaf = CancelledError("synthetic-sentinel")
    group = BaseExceptionGroup("synthetic-sentinel", [leaf] * 31)
    clean = _interrupt_private_probe(monkeypatch, group)
    assert type(clean) is BaseExceptionGroup and len(clean.exceptions) == 31
    for child in clean.exceptions:
        assert type(child) is CancelledError and not child.args
        assert child.__traceback__ is None
        _assert_detached(child)


@pytest.mark.parametrize("shape", ["deep", "wide", "shared", "hidden"])
def test_unreadable_or_excessive_group_aborts_without_trace_or_partial_tree(
    monkeypatch, shape
):
    visits = 0

    class Group(BaseExceptionGroup):
        @property
        def exceptions(self):
            nonlocal visits
            visits += 1
            if shape == "hidden":
                raise RuntimeError("synthetic-sentinel")
            return super().exceptions

    stop = CancelledError()
    if shape == "deep":
        for _ in range(sys.getrecursionlimit() + 1):
            stop = BaseExceptionGroup("synthetic-sentinel", [stop])
    elif shape == "wide":
        stop = BaseExceptionGroup("synthetic-sentinel", [stop] * 32)
    elif shape == "shared":
        # Only nine distinct groups. Rebuilding every reference would visit
        # 511 groups and clone another 512 leaves.
        for _ in range(9):
            stop = Group("synthetic-sentinel", [stop, stop])
    else:
        stop = Group("synthetic-sentinel", [stop])
    clean = _interrupt_private_probe(monkeypatch, stop)
    assert visits <= 32
    assert type(clean) is BaseException and clean.args == ("room_energy_interrupted",)


@pytest.mark.parametrize(
    "kind,args,expected",
    [
        (CancelledError, ("synthetic-sentinel",), ()),
        (KeyboardInterrupt, (), ()),
        (GeneratorExit, ("synthetic-sentinel",), ()),
        (SystemExit, ("synthetic-sentinel",), (1,)),
        (SystemExit, (4,), (4,)),
        (BaseException, ("synthetic-sentinel",), ("room_energy_interrupted",)),
    ],
)
def test_interruption_does_not_publish_messages_notes_or_attributes(
    kind, args, expected
):
    wire = Matrix()
    error = kind(*args)
    if args == expected:  # A safe exit code or no args can still carry data.
        error.add_note("synthetic-sentinel")
        error.detail = "synthetic-sentinel"

    def guard():
        if wire.checked == 4:
            raise error
        return Pair.guard(wire)

    wire.guard = guard
    with pytest.raises(type(error)) as exc:
        wire.run()
    assert type(exc.value) is kind and exc.value.args == expected
    assert exc.value is not error and error.args == args
    if args == expected:
        assert error.detail == "synthetic-sentinel"
    _assert_detached(exc.value)


@pytest.mark.parametrize("error", [CancelledError, OSError])
def test_caller_handling_an_unrelated_failure_keeps_its_own_exception(error):
    wire = Matrix()

    def guard():
        if wire.checked == 4:
            raise error()
        return Pair.guard(wire)

    wire.guard = guard
    try:
        raise LookupError("synthetic-sentinel")
    except LookupError as caller:
        before = caller.__traceback__
        with pytest.raises(error) as exc:
            wire.run()
        assert sys.exception() is caller and caller.__traceback__ is before
        _assert_detached(exc.value)


@pytest.mark.parametrize(
    "owner,attr",
    [
        (lab.voice, "POLLS"),
        (lab.voice, "INTERVAL_MS"),
        (lab, "STRIDE"),
        (lab.monitor, "FRAMES"),
    ],
)
def test_polling_contract_drift_fails_before_any_rpc(monkeypatch, owner, attr):
    monkeypatch.setattr(owner, attr, getattr(owner, attr) + 1)
    wire = Matrix()
    _opaque(wire, ValueError, "room_energy_invalid")
    assert not wire.sent and not wire.probes

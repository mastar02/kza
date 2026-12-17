"""HF20. Synthetic protobufs and a private RPC double, no capture or model."""

from itertools import product
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from test_private_floor import floor
from test_private_soft_voice import cli
import test_private_voice_pairs as hf18
from test_watch_audio import coverage, field, mic, observe, watch

BANDS = ("early", "sustained", "soft")
STATES = ("quiet", "brief", "sustained")
NAMES = ("known", "peer_known", "active", "both")
ZERO = (0, 0, 0, 0)
# HF18 soft has (N, P) = (5, 3), (3, 1), (6, 4). Incomplete reset
# coverage leaves one positive and one negative in different categories.
CELLS = (
    ((1, 0, 1, 0), ZERO, (1, 1, 1, 1)),
    ((1, 1, 0, 0), ZERO, ZERO),
    ((4, 2, 3, 1), (3, 1, 2, 1), (5, 4, 2, 1)),
)
EMPTY_ROW = hf18.message([b""] * 3)
EMPTY = hf18.message([EMPTY_ROW] * 3)
FULL = hf18.message(hf18.message(floor(*cell) for cell in band) for band in CELLS)
PREFIX = hf18.PREFIX + field(14, hf18.FULL)


def block(reset=FULL, *, prefix=PREFIX, n=750):
    return coverage(n) + field(12, prefix + field(15, reset))


def read(wire):
    return watch.coverage_block(wire, reset_pairs=True)


OTHER = b"".join(mic(room, more=field(18, block())) for room in watch.ROOMS[1:])
ALL = OTHER + mic(more=field(18, block()))


def test_one_explicit_private_read_preserves_hf18_including_mixed(capsys):
    previous = hf18.read(hf18.VALID)
    assert previous["pair_mixed_peer_known"] == 1
    expected = {
        **previous,
        **{
            f"reset_{band}_{state}_{name}": value
            for band, rows in zip(BANDS, CELLS, strict=True)
            for state, cell in zip(STATES, rows, strict=True)
            for name, value in zip(NAMES, cell, strict=True)
        },
    }
    assert read(block()) == expected
    assert len(expected) == len(previous) + 36
    for payload, code in (
        (ALL, 0),
        (OTHER + mic(), 3),
        (OTHER + mic(age=2000, more=field(18, block())), 1),
        (OTHER + mic(state=1, more=field(18, block())), 1),
        (OTHER + mic(more=field(18, block(n=123750))), 1),
        (OTHER + mic(more=field(18, hf18.VALID)), 1),
        (OTHER + mic(more=field(18, block(EMPTY[:-1]))), 1),
        (b"".join(mic(room) for room in watch.ROOMS), 1),
        (RuntimeError("private_do_not_return"), 1),
    ):
        connect = MagicMock()
        channel = connect.return_value.__enter__.return_value
        call = channel.unary_unary.return_value
        if isinstance(payload, Exception):
            call.side_effect = payload
        else:
            call.return_value = payload
        assert watch.private_coverage(connect, reset_pairs=True) == code
        connect.assert_called_once_with("audio")
        channel.unary_unary.assert_called_once_with(
            "/nexa.v1.AudioService/GetMicrophones"
        )
        call.assert_called_once_with(
            b"",
            timeout=2,
            wait_for_ready=False,
            metadata=(("x-nexa-probe-coverage", "hf20"),),
        )
        rooms = {room.decode(): expected for room in watch.ROOMS}
        if code == 3:
            rooms["escritorio"] = None
        output = "" if code == 1 else json.dumps(rooms, separators=(",", ":")) + "\n"
        assert capsys.readouterr() == (output, "")


def test_no_cli_public_export_or_splicing_modes(monkeypatch, capsys):
    def reject(*args, **kwargs):
        pytest.fail("unexpected transport")

    transport = SimpleNamespace(insecure_channel=reject)
    for arg in ("private-reset-pairs", "hf20"):
        assert cli(monkeypatch, transport, arg) == 2
    for mode in (
        None,
        "starts",
        "floor",
        "peer_voice",
        "early_voice",
        "soft",
        "soft_voice",
        "raw_pairs",
        "mixed_voice",
        "voice_pairs",
    ):
        flags = {mode: True} if mode else {}
        with pytest.raises(ValueError):
            watch.coverage_block(block(), **flags)
        if mode:
            assert watch.private_coverage(reject, reset_pairs=True, **flags) == 1
    for value in (None, 0, 1, "true"):
        assert watch.private_coverage(reject, reset_pairs=value) == 1
    plain = b"".join(mic(room) for room in watch.ROOMS)
    assert observe(ALL + field(5, 1)) == observe(plain + field(5, 1))
    assert capsys.readouterr() == ("", "")


def test_explicit_zero_is_distinct_from_missing_or_unknown():
    base = hf18.PREFIX + field(14, hf18.EMPTY)
    expected = read(block(EMPTY, prefix=base))
    assert expected["soft_assessed"] == 17 and expected["pair_soft_known"] == 0
    assert all(
        expected[f"reset_{b}_{s}_{k}"] == 0 for b, s, k in product(BANDS, STATES, NAMES)
    )
    # Field order does not matter, including unelided zero counters.
    cell = b"".join(field(k, 0) for k in (4, 3, 2, 1))
    row = b"".join(field(k, cell) for k in (3, 2, 1))
    assert (
        read(block(b"".join(field(k, row) for k in (3, 1, 2)), prefix=base)) == expected
    )
    for wire in (
        hf18.VALID,
        block(EMPTY, prefix=hf18.PREFIX),
        block(EMPTY, prefix=PREFIX + field(14, hf18.FULL)),
        block(EMPTY, prefix=PREFIX + field(15, EMPTY)),
        block(EMPTY, prefix=hf18.PREFIX + field(14, hf18.FULL + field(5, b""))),
        block(prefix=base),
        block(n=270000),
    ):
        with pytest.raises(ValueError):
            read(wire)
    assert read(block(n=269250))["measured_frames"] == 269250


def test_no_homogeneous_row_can_borrow_another_band_or_unknown_windows():
    # One positive in sustained/quiet fits there, but not in early/quiet
    # (one negative). Early also contains a positive with unknown live VAD.
    rows = hf18.message([floor(1, 1), b"", b""])
    valid = hf18.message([EMPTY_ROW, rows, EMPTY_ROW])
    assert read(block(valid))["reset_sustained_quiet_peer_known"] == 1
    with pytest.raises(ValueError):
        read(block(hf18.message([rows, EMPTY_ROW, EMPTY_ROW])))
    # Soft/brief contains precisely one positive and two negatives.
    for known, positives in ((3, 1), (3, 0), (2, 2)):
        rows = hf18.message([b"", floor(known, positives), b""])
        wire = block(hf18.message([EMPTY_ROW, EMPTY_ROW, rows]))
        if positives == 1:
            assert read(wire)["reset_soft_brief_known"] == 3
        else:
            with pytest.raises(ValueError):
                read(wire)


def test_last_full_block_all_soft_still_requires_every_predecessor():
    n = 269250
    opportunities = n // 25
    all_positive = floor(opportunities, opportunities, opportunities)
    active = floor(opportunities, 0, opportunities, opportunities, 0, opportunities)
    pairs = hf18.message([b"", b"", active, b""])
    cell = floor(*([opportunities] * 4))
    resets = hf18.message([EMPTY_ROW, EMPTY_ROW, hf18.message([b"", b"", cell])])
    base = [b"", b"", floor(n), all_positive, b"", b"", pairs]
    for omit in (None, *range(8, 15)):
        prefix = floor(n) + b"".join(
            field(k, v) for k, v in enumerate(base, 8) if k != omit
        )
        wire = block(resets, prefix=prefix, n=n)
        if omit is None:
            assert read(wire)["reset_soft_sustained_both"] == 10770
        else:
            with pytest.raises(ValueError):
                read(wire)


def test_each_nested_table_is_closed_and_all_messages_are_required():
    for tag in (1, 2, 3):
        for zero, wrap in (
            (EMPTY_ROW, block),
            (b"", lambda rows: block(hf18.message([EMPTY_ROW, rows, EMPTY_ROW]))),
        ):
            rest = b"".join(field(i, zero) for i in (1, 2, 3) if i != tag)
            valid = rest + field(tag, zero)
            assert read(wrap(valid)) == read(block(EMPTY))
            for invalid in (
                rest,
                valid + field(tag, zero),
                valid + field(4, zero),
                rest + field(tag, 0),
                rest + field(tag, 0.0),
            ):
                with pytest.raises(ValueError):
                    read(wrap(invalid))
    for invalid in (b"", 0, 0.0, EMPTY[:-1], hf18.message([b""] * 3)):
        with pytest.raises(ValueError):
            read(block(invalid))


def test_nested_counts_are_canonical_uint64_and_cannot_overflow_a_cell():
    for tag in range(1, 5):
        for malformed in (
            field(tag, b"private_do_not_return"),
            field(tag, 0.0),
            field(tag, 0) * 2,
            field(tag, (1 << 64) - 1),
            field(tag, 1 << 64),
            field(5, 0),
            b"\x08\x80\x00",
        ):
            rows = hf18.message([b"", malformed, b""])
            with pytest.raises(ValueError):
                read(block(hf18.message([EMPTY_ROW, EMPTY_ROW, rows])))


def possible_pairs():
    # Enumerate outcomes per window without subtracting any residual totals.
    possible = set()
    for pair in product(product((0, 1), (None, 0, 1)), repeat=2):
        known = [(peer, live) for peer, live in pair if live is not None]
        possible.add(
            (
                sum(peer for peer, _ in pair),
                len(known),
                sum(peer for peer, _ in known),
                sum(live for _, live in known),
                sum(peer * live for peer, live in known),
            )
        )
    return possible


@pytest.mark.parametrize("band", range(3), ids=BANDS)
@pytest.mark.parametrize("state", range(3), ids=STATES)
def test_every_two_window_partition_in_each_live_category(band, state):
    allowed = possible_pairs()
    assert len(allowed) == 21
    quiet, sustained = state == 0, state == 2
    for peer in range(3):
        known = [b""] * 4
        known[band] = floor(
            2, 2 * quiet, 2 * sustained, peer, peer * quiet, peer * sustained
        )
        prefix = hf18.isolated_prefix(band + 1, peer) + field(14, hf18.message(known))
        for values in product(range(3), repeat=4):
            cells = [b""] * 3
            cells[state] = floor(*values)
            bands = [EMPTY_ROW] * 3
            bands[band] = hf18.message(cells)
            wire = block(hf18.message(bands), prefix=prefix)
            if (peer, *values) in allowed:
                row = read(wire)
                name = f"reset_{BANDS[band]}_{STATES[state]}_"
                assert tuple(row[name + key] for key in NAMES) == values
            else:
                with pytest.raises(ValueError):
                    read(wire)

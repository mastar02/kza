"""AM1. Synthetic wire and RPC doubles only. No private endpoints or data."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from test_private_reset_pairs import block as hf20
from test_private_soft_voice import cli
from test_watch_audio import coverage, encode, field, mic, observe, pc_client, watch

# PrivateAmbientCoverage, fields 1..15 in wire order.
ROUTES = dict(
    unknown=4,
    excluded=13,
    cooldown=12,
    cooldown_voice=9,
    vad_rejected=240,
    level_rejected=55,
    opened=21,
    ongoing=405,
    too_short=7,
    near_minimum=5,
    published=8,
    unsent=1,
    interrupted=3,
    censored=2,
    bridgeable_pairs=2,
)
EXPECTED = dict(measured_frames=750, **ROUTES)
MODES = (
    "starts",
    "floor",
    "peer_voice",
    "early_voice",
    "soft",
    "soft_voice",
    "raw_pairs",
    "mixed_voice",
    "voice_pairs",
    "reset_pairs",
)


def routes(**changes):
    assert changes.keys() <= ROUTES.keys()
    return b"".join(
        field(t, v) for t, v in enumerate((ROUTES | changes).values(), 1) if v
    )


def block(**changes):
    return coverage() + field(13, routes(**changes))


def read(wire):
    return watch.coverage_block(wire, ambient=True)


OTHER = b"".join(mic(room, more=field(18, block())) for room in watch.ROOMS[1:])
ALL = OTHER + mic(more=field(18, block()))
PLAIN = b"".join(mic(room) for room in watch.ROOMS)


def test_am1_one_private_rpc_and_only_the_fixed_counters(capsys):
    assert read(block()) == EXPECTED
    assert read(field(13, routes()) + field(1, 750)) == EXPECTED
    for snapshot, code in ((ALL, 0), (OTHER + mic(), 3)):
        connect = MagicMock()
        channel = connect.return_value.__enter__.return_value
        call = channel.unary_unary.return_value
        call.return_value = snapshot
        assert watch.private_coverage(connect, ambient=True) == code
        connect.assert_called_once_with("audio")
        channel.unary_unary.assert_called_once_with(
            "/nexa.v1.AudioService/GetMicrophones"
        )
        call.assert_called_once_with(
            b"",
            timeout=2,
            wait_for_ready=False,
            metadata=(("x-nexa-probe-coverage", "am1"),),
        )
        rooms = {room: EXPECTED for room in ("escritorio", "cocina", "living", "hall")}
        if code == 3:
            rooms["escritorio"] = None
        assert capsys.readouterr() == (
            json.dumps(rooms, separators=(",", ":")) + "\n",
            "",
        )


def test_out_of_order_microphones_keep_their_own_block_and_room():
    # Use different counts while retaining the same PC1 readings.
    payload = b"".join(
        mic(room, more=field(18, block(near_minimum=i)))
        for i, room in reversed(list(enumerate(watch.ROOMS)))
    )
    with pc_client(payload, "am1")("audio") as audio:
        result = watch.coverage_snapshot(audio, ambient=True)
    assert result == {
        room.decode(): EXPECTED | {"near_minimum": i}
        for i, room in enumerate(watch.ROOMS)
    }


def test_no_cli_default_output_or_negotiation_with_other_modes(monkeypatch, capsys):
    def reject(*args, **kwargs):
        pytest.fail("unexpected transport")

    for arg in ("am1", "private-ambient", "private-ambient-coverage"):
        assert cli(monkeypatch, SimpleNamespace(insecure_channel=reject), arg) == 2
    assert observe(ALL + field(5, 1)) == observe(PLAIN + field(5, 1))
    for flag in (None, 0, 1, "am1", b""):
        assert watch.private_coverage(reject, ambient=flag) == 1
        with pytest.raises(ValueError):
            watch.coverage_block(block(), ambient=flag)
    for mode in MODES:
        options = {mode: True}
        assert watch.private_coverage(reject, ambient=True, **options) == 1
        with pytest.raises(ValueError):
            watch.coverage_block(block(), **options)
        with pytest.raises(ValueError):
            watch.coverage_snapshot(SimpleNamespace(), ambient=True, **options)
    with pytest.raises(ValueError):
        watch.coverage_block(block())
    for old in (coverage(), coverage() + field(11, b""), hf20()):
        with pytest.raises(ValueError):
            read(old)
    assert watch.coverage_block(coverage(), ambient=False) == watch.coverage_block(
        coverage()
    )
    assert capsys.readouterr() == ("", "")


def test_elided_zeroes_and_single_unresolved_are_not_missing_data():
    # Zero openings and a single opening at the last measured frame.
    for opened in (0, 1):
        empty = dict.fromkeys(ROUTES, 0) | dict(
            unknown=1, excluded=749 - opened, opened=opened
        )
        expected = {"measured_frames": 750, **empty}
        minimal = routes(**empty)
        explicit = b"".join(
            field(i, v) for i, v in reversed(list(enumerate(empty.values(), 1)))
        )
        for data in (minimal, explicit):
            assert read(coverage() + field(13, data)) == expected
    assert read(block(published=7)) == EXPECTED | {"published": 7}
    assert (
        read(block(cooldown_voice=12, near_minimum=7, unknown=3, excluded=14))[
            "unknown"
        ]
        == 3
    )
    # 7*8 + 5*6 for short closures and 9*17 for the complete ones.
    assert read(block(ongoing=239, excluded=179))["ongoing"] == 239
    assert read(block(excluded=3, ongoing=415))["interrupted"] == 3
    # Distinguish tags 14 and 15, even when both values are nonzero.
    assert read(block(bridgeable_pairs=1)) == EXPECTED | {"bridgeable_pairs": 1}
    # Three pairs and four near closures require two 7+3 and one 7+7,
    # plus 9 complete closures. An unpaired short adds eight quiet frames.
    assert (
        read(block(bridgeable_pairs=3, near_minimum=4, ongoing=237, excluded=181))[
            "bridgeable_pairs"
        ]
        == 3
    )
    assert (
        read(block(near_minimum=0, bridgeable_pairs=3, ongoing=233, excluded=185))[
            "ongoing"
        ]
        == 233
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"unknown": 0, "excluded": 17, "interrupted": 5, "censored": 0},
        {"unknown": 2, "excluded": 15},
        {"excluded": 14},
        {"vad_rejected": 239},
        {"cooldown_voice": 13},
        {"near_minimum": 8},
        {"bridgeable_pairs": 4},
        {"bridgeable_pairs": 3, "near_minimum": 4, "ongoing": 236, "excluded": 182},
        {"bridgeable_pairs": (1 << 64) - 1},
        {"near_minimum": 0, "bridgeable_pairs": 3, "ongoing": 232, "excluded": 186},
        {"ongoing": 238, "excluded": 180},
        {"excluded": 2, "ongoing": 416},
        {"published": 6},
        {"unsent": 2},
        {"interrupted": 4},
        {"censored": 3},
        {"ongoing": 15, "excluded": 403},
        {"opened": 0, "excluded": 34},
        {"too_short": (1 << 64) - 1},
    ],
)
def test_invalid_partition_subsets_censoring_and_closures(changes):
    with pytest.raises(ValueError):
        read(block(**changes))


def test_every_pc1_invariant_is_checked_before_hiding_detector_fields():
    for n in (749, 751):
        with pytest.raises(ValueError):
            read(coverage(n=n) + field(13, field(1, n)))
    # Three joint groups and one censored joint fit four probe frames.
    # Increasing only the joint count must then fail PC1.
    assert read(coverage(q=4, b=0, cb=0, pair=3) + field(13, routes())) == EXPECTED
    for pc1 in (
        coverage(n=0),
        coverage(both=9),
        coverage(p=746),
        coverage(a=8),
        coverage(b=4),
        coverage(pair=6),
        coverage(q=4, b=0, cb=0, pair=4),
        coverage(pair=(1 << 64) - 1),
        coverage() + field(10, 0),
        coverage() + field(11, b""),
        coverage() + field(12, b""),
        coverage() + field(13, b""),
        coverage() + field(14, b""),
        coverage() + field(2, b""),
        b"\x08\xee\x85\x00",
        field(1, 1 << 64),
    ):
        with pytest.raises(ValueError):
            read(pc1 + field(13, routes()))


def test_am1_has_no_floor_mode_ceiling_and_unsigned_sums_do_not_wrap():
    for n in (750, 270000, ((1 << 64) - 1) // 750 * 750):
        result = read(field(1, n) + field(13, field(1, 1) + field(2, n - 1)))
        assert result == dict(
            measured_frames=n,
            **(dict.fromkeys(ROUTES, 0) | dict(unknown=1, excluded=n - 1)),
        )
    with pytest.raises(ValueError):
        read(coverage() + field(13, field(1, (1 << 64) - 1) + field(2, 751)))


@pytest.mark.parametrize("tag", range(1, 16))
def test_every_ambient_field_is_singular_canonical_uint64(tag):
    rest = routes(**{list(ROUTES)[tag - 1]: 0})
    for data in (
        routes() + field(tag, 0),
        rest + field(tag, 0.0),
        rest + field(tag, b"private_do_not_return"),
        rest + field(tag, 1 << 64),
        rest + encode(tag << 3) + b"\x80\x00",
    ):
        with pytest.raises(ValueError):
            read(coverage() + field(13, data))


def test_required_envelope_and_strict_snapshot_reject_without_any_output(capsys):
    bad_routes = (
        b"",
        0,
        0.0,
        routes() + field(16, 0),
        routes() + field(0, 0),
        routes()[:-1],
    )
    snapshots = [
        OTHER + mic(more=field(18, coverage() + field(13, data))) for data in bad_routes
    ]
    snapshots.extend(
        (
            PLAIN,
            OTHER,
            ALL + mic(),
            OTHER + mic(b"private_do_not_return"),
            OTHER + mic(more=field(18, coverage())),
            OTHER + mic(more=field(18, block()) * 2),
            OTHER + mic(age=2000, more=field(18, block())),
            OTHER + mic(state=4, more=field(18, block())),
            OTHER + mic(more=field(18, block()) + field(19, field(1, 123457))),
            OTHER + mic(more=field(18, block()) + field(20, 1)),
            ALL + field(1, 1) * 2,
            ALL + field(2, 2),
            ALL + field(5, 1 << 32),
            ALL + field(6, 0),
            ALL[:-1],
            RuntimeError("private_do_not_return"),
        )
    )
    for payload in snapshots:
        assert watch.private_coverage(pc_client(payload, "am1"), ambient=True) == 1
        assert capsys.readouterr() == ("", "")


def test_bounds_of_current_capture_and_microphone_fields(capsys):
    core = field(1, b"escritorio") + field(18, block()) + field(10, 1999)
    for captured, state, stale, degraded, code in (
        (750, 2, 0, 1, 0),
        (749, 2, 0, 1, 1),
        (750, 2, 1, 0, 1),
        (750, 2, 0, 2, 1),
    ):
        row = (
            core
            + field(6, captured)
            + field(4, state)
            + field(9, stale)
            + field(14, degraded)
        )
        assert (
            watch.private_coverage(
                pc_client(OTHER + field(3, row), "am1"), ambient=True
            )
            == code
        )
        output = capsys.readouterr()
        assert not output.err
        if code:
            assert not output.out
        else:
            assert json.loads(output.out)["escritorio"] == EXPECTED

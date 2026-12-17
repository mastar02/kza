"""HF12. Only synthetic protobufs, a fake local channel and aggregate counts."""

from itertools import product
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from test_private_floor import floor
from test_private_soft_voice import PREFIX, VALID as HF10, cli
from test_watch_audio import coverage, field, mic, observe, pc_client, watch


RAW = dict(
    raw_live_zero=92,
    raw_live_unit=55,
    raw_peer_zero=13,
    raw_peer_unit=101,
    raw_both_floor=61,
    raw_mismatch=31,
    raw_live_varying=450,
    raw_live_raised=360,
    raw_live_strong=70,
    raw_peer_varying=703,
    raw_peer_raised=421,
    raw_peer_strong=212,
    raw_during_floor_varying=260,
    raw_during_floor_raised=100,
    raw_during_floor_strong=40,
    raw_during_zero_varying=137,
)
MODE = "private-raw-pairs"
BASE = PREFIX + field(11, floor(23, 17, 9))


def block(raw, base=BASE):
    return coverage() + field(12, base + field(12, raw))


VALID = block(floor(*RAW.values()))
OTHER = b"".join(mic(room, more=field(18, VALID)) for room in watch.ROOMS[1:])
ALL = OTHER + mic(more=field(18, VALID))


def decode(*values, paired=6, low=3, tags=(8, 9, 10, 11)):
    base = floor(paired, low) + b"".join(field(k, b"") for k in tags)
    return watch.coverage_block(block(floor(*values), base), raw_pairs=True)


def test_cli_requests_hf12_once_over_uds_and_only_adds_aggregate_counters(
    monkeypatch, capsys
):
    expected = {**watch.coverage_block(HF10, soft_voice=True), **RAW}
    for payload, code in (
        (ALL, 0),
        (OTHER + mic(), 3),
        (OTHER + mic(more=field(18, HF10)), 1),
        (OTHER + mic(age=2000, more=field(18, VALID)), 1),
        (RuntimeError("private_do_not_return"), 1),
    ):
        connect = MagicMock()
        channel = connect.return_value.__enter__.return_value
        call = channel.unary_unary.return_value
        if isinstance(payload, Exception):
            call.side_effect = payload
        else:
            call.return_value = payload
        assert cli(monkeypatch, SimpleNamespace(insecure_channel=connect), MODE) == code
        connect.assert_called_once()
        assert connect.call_args.args == (
            f"unix:///run/user/{watch.os.getuid()}/nexa/audio.sock",
        )
        channel.unary_unary.assert_called_once_with(
            "/nexa.v1.AudioService/GetMicrophones"
        )
        call.assert_called_once_with(
            b"",
            timeout=2,
            wait_for_ready=False,
            metadata=(("x-nexa-probe-coverage", "hf12"),),
        )
        rows = {room.decode(): expected for room in watch.ROOMS}
        if code == 3:
            rows["escritorio"] = None
        out = "" if code == 1 else json.dumps(rows, separators=(",", ":")) + "\n"
        assert capsys.readouterr() == (out, "")


def test_only_explicit_hf12_can_request_or_display_the_extension(monkeypatch, capsys):
    def reject(*args, **kwargs):
        pytest.fail("unexpected channel")

    assert cli(monkeypatch, None, MODE) == 1
    for args in (
        (MODE, MODE),
        ("private-soft-voice", MODE),
        (MODE, "human"),
        ("1", "2", MODE),
    ):
        assert cli(monkeypatch, SimpleNamespace(insecure_channel=reject), *args) == 2
    for flag in (None, "true", 0, 1):
        assert watch.private_coverage(reject, raw_pairs=flag) == 1
    for version, flags in (
        ("pc1", {}),
        ("pc2", {"starts": True}),
        ("hf4", {"floor": True}),
        ("hf5", {"peer_voice": True}),
        ("hf6", {"early_voice": True}),
        ("hf9", {"soft": True}),
        ("hf10", {"soft_voice": True}),
    ):
        with pytest.raises(ValueError):
            watch.coverage_block(VALID, **flags)
        assert watch.private_coverage(pc_client(ALL, version), **flags) == 1
        if flags:
            assert watch.private_coverage(reject, raw_pairs=True, **flags) == 1
    plain = b"".join(mic(room) for room in watch.ROOMS)
    assert observe(ALL + field(5, 1)) == observe(plain + field(5, 1))
    assert capsys.readouterr() == ("", "")


def test_zero_needs_a_pair_and_every_capability_including_explicit_raw():
    measured = decode(paired=1, low=0)
    assert {k: measured[k] for k in RAW} == dict.fromkeys(RAW, 0)
    assert measured == decode(paired=1, low=0, tags=(11, 10, 9, 8))
    with pytest.raises(ValueError):
        decode(paired=0, low=0)
    for missing in range(8, 12):
        with pytest.raises(ValueError):
            decode(paired=1, low=0, tags=[k for k in range(8, 12) if k != missing])
    # An observed raw floor of zero still needs a mismatch for every low frame.
    with pytest.raises(ValueError):
        decode()
    assert decode(0, 0, 0, 0, 0, 3)["raw_mismatch"] == 3


def test_hf12_rejects_wire_substitutions_and_unavailable_predecessors(capsys):
    valid = floor(*RAW.values())
    malformed = [
        HF10,
        block(valid, PREFIX + field(11, floor(24))),
        block(valid, BASE + field(12, b"")),
        block(0),
        block(0.0),
        block(valid + field(17, 0)),
        block(valid + field(1, 0)),
        block(b"\x08\xdc\x00" + valid[2:]),
        VALID + field(12, b""),
    ]
    for tag in range(1, 17):
        for bad in (b"private_do_not_return", 0.0, 1 << 64, (1 << 64) - 1):
            wire = b"".join(
                field(k, bad if k == tag else v) for k, v in enumerate(RAW.values(), 1)
            )
            malformed.append(block(wire))
    for bad in malformed:
        with pytest.raises(ValueError):
            watch.coverage_block(bad, raw_pairs=True)
        assert (
            watch.private_coverage(
                pc_client(OTHER + mic(more=field(18, bad)), "hf12"), raw_pairs=True
            )
            == 1
        )
        assert capsys.readouterr() == ("", "")


def test_small_floor_intersections_and_mismatches_match_all_actual_frame_masks():
    for paired in range(1, 5):
        possible = {
            (
                a.bit_count(),
                b.bit_count(),
                low.bit_count(),
                (a & b).bit_count(),
                (a ^ low).bit_count(),
            )
            for a, b, low in product(range(1 << paired), repeat=3)
        }
        for case in product(range(paired + 1), repeat=5):
            a, b, low, both, mismatch = case
            args = (0, a, 0, b, both, mismatch)
            if case in possible:
                row = decode(*args, paired=paired, low=low)
                assert tuple(row[k] for k in list(RAW)[:6]) == args
            else:
                with pytest.raises(ValueError):
                    decode(*args, paired=paired, low=low)


def test_subblocks_inside_and_outside_the_raw_floor_must_both_fit():
    # T=6, A=B=L=3, both=2. Peer zero is outside A. Of twelve varying
    # subblocks inside A, four coincide with exact live zero.
    limits = (1, 2, 1, 2, 2, 0, 20, 12, 12, 20, 12, 12, 12, 4, 4, 4)
    row = decode(*limits)
    assert tuple(row[k] for k in RAW) == limits
    for changes in (
        {1: 5, 2: 2},
        {3: 5, 4: 2},
        {7: 21},
        {8: 13},
        {9: 13},
        {7: 11},
        {10: 21},
        {11: 13},
        {12: 13},
        {13: 13},
        {14: 5, 15: 5},
        {15: 5},
        {16: 5},
        {16: 3},
        {10: 12, 11: 6, 12: 3, 13: 3, 14: 2, 15: 1},
        # Subtracting the during-floor counts must leave a feasible triplet.
        {12: 3},
        {15: 3},
        {10: 19},
        {13: 7, 16: 3},
        {13: 10, 14: 3, 15: 3},
    ):
        with pytest.raises(ValueError):
            decode(*(changes.get(k, v) for k, v in enumerate(limits, 1)))


def test_peer_zero_and_unit_restrict_activity_in_whole_frames():
    # One peer zero and one peer unit. Only the unit can vary, and it
    # cannot be both inside and outside the live floor in the same frame.
    args = (1, 0, 1, 1, 1, 0, 0, 0, 0)
    assert decode(*args, 4, 0, 0, 4, 0, 0, 4, paired=2, low=1)["raw_peer_varying"] == 4
    with pytest.raises(ValueError):
        decode(*args, 2, 0, 0, 1, 0, 0, 1, paired=2, low=1)
    # Within the live floor, two varying subblocks occupy separate frames.
    # Only one of the peer frames can rise above the unit floor.
    args = (1, 1, 0, 1, 1, 0, 0, 0, 0, 2)
    assert (
        decode(*args, 1, 1, 2, 1, 1, 1, paired=2, low=2)["raw_during_floor_strong"] == 1
    )
    with pytest.raises(ValueError):
        decode(*args, 2, 1, 2, 2, 1, 1, paired=2, low=2)


def test_two_frame_partition_matches_concrete_counts_of_varying_and_raised_subblocks():
    # Independent construction, coding each frame as zero, unit or above.
    possible = {}
    for live, peer in product(product(range(3), repeat=2), repeat=2):
        both = sum(a < 2 and b < 2 for a, b in zip(live, peer, strict=True))
        key = (live.count(0), live.count(1), peer.count(0), peer.count(1), both)
        feasible = possible.setdefault(key, set())
        for varying in product(*(range(5 if frame else 1) for frame in peer)):
            groups = [0, 0, 0]
            raised = 0
            for a, b, count in zip(live, peer, varying, strict=True):
                groups[a] += count
                if a < 2 and b == 2:
                    raised += count
            feasible.update((*groups, n) for n in range(raised + 1))

    for key, feasible in possible.items():
        zero, unit = key[:2]
        low = zero + unit
        for vz, vu, outside in product(
            *(range(4 * n + 1) for n in (zero, unit, 2 - low))
        ):
            during = vz + vu
            total = during + outside
            for raised in range(during + 1):
                args = (
                    *key,
                    0,
                    0,
                    0,
                    0,
                    total,
                    raised,
                    raised,
                    during,
                    raised,
                    raised,
                    vz,
                )
                if (vz, vu, outside, raised) in feasible:
                    assert decode(*args, paired=2, low=low)["raw_peer_strong"] == raised
                else:
                    with pytest.raises(ValueError):
                        decode(*args, paired=2, low=low)

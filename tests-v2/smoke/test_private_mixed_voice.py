"""HF16. Synthetic wire messages only, with a local RPC test double."""

from itertools import product
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from test_private_floor import floor
from test_private_raw_pairs import RAW, VALID as HF12
from test_private_soft_voice import PREFIX, cli
from test_watch_audio import coverage, field, mic, observe, pc_client, watch


MODE = "private-mixed-voice"
MIXED = ("mixed_opportunities", "mixed_assessed", "mixed_speech_like")
# Eight floor pairs and 57 soft pairs remain after the other opportunities.
BASE = PREFIX + field(11, floor(21, 17, 9)) + field(12, floor(*RAW.values()))


def block(mixed=b"", *, base=BASE, n=750):
    return coverage(n) + field(12, base + field(13, mixed))


VALID = block(floor(2, 1, 1))
OTHER = b"".join(mic(room, more=field(18, VALID)) for room in watch.ROOMS[1:])
ALL = OTHER + mic(more=field(18, VALID))


def test_cli_one_local_call_preserves_hf12_and_fails_without_printing_on_error(
    monkeypatch, capsys
):
    previous = watch.coverage_block(coverage() + field(12, BASE), raw_pairs=True)
    expected = dict(
        previous, mixed_opportunities=2, mixed_assessed=1, mixed_speech_like=1
    )
    for payload, code in (
        (OTHER + mic(age=1999, more=field(18, VALID)), 0),
        (OTHER + mic(), 3),
        (OTHER + mic(age=2000, more=field(18, VALID)), 1),
        (OTHER + mic(age=None, more=field(18, VALID)), 1),
        (OTHER + mic(state=1, more=field(18, VALID)), 1),
        (OTHER + mic(more=field(18, block(n=123750))), 1),
        (OTHER + mic(more=field(18, HF12)), 1),
        (OTHER + mic(more=field(18, block(floor(3)))), 1),
        (OTHER, 1),
        (ALL + mic(), 1),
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
        assert cli(monkeypatch, SimpleNamespace(insecure_channel=connect), MODE) == code
        # Check outside the catch-all for transport failures.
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
            metadata=(("x-nexa-probe-coverage", "hf16"),),
        )
        rows = {room.decode(): expected for room in watch.ROOMS}
        if code == 3:
            rows["escritorio"] = None
        out = "" if code == 1 else json.dumps(rows, separators=(",", ":")) + "\n"
        assert capsys.readouterr() == (out, "")


def test_only_hf16_accepts_mixed_and_only_alone(monkeypatch, capsys):
    def reject(*args, **kwargs):
        pytest.fail("unexpected connection")

    assert cli(monkeypatch, None, MODE) == 1
    for args in (
        (MODE, MODE),
        ("private-raw-pairs", MODE),
        (MODE, "human"),
        ("1", "2", MODE),
    ):
        assert cli(monkeypatch, SimpleNamespace(insecure_channel=reject), *args) == 2
    for flag in (None, "true", 0, 1):
        assert watch.private_coverage(reject, mixed_voice=flag) == 1
    for flag in (
        None,
        "starts",
        "floor",
        "peer_voice",
        "early_voice",
        "soft",
        "soft_voice",
        "raw_pairs",
    ):
        flags = {flag: True} if flag else {}
        with pytest.raises(ValueError):
            watch.coverage_block(VALID, **flags)
        if flags:
            assert watch.private_coverage(reject, mixed_voice=True, **flags) == 1
    plain = b"".join(mic(room) for room in watch.ROOMS)
    assert observe(ALL + field(5, 1)) == observe(plain + field(5, 1))
    assert capsys.readouterr() == ("", "")


def test_observed_frame_limit_and_freshness_are_independent():
    def snapshot(n, stale):
        status = (
            field(1, b"escritorio")
            + field(4, 2)
            + field(6, 270000)
            + field(9, stale)
            + field(10, 20)
            + field(18, block(n=n))
        )
        with pc_client(OTHER + field(3, status), "hf16")("audio") as channel:
            return watch.coverage_snapshot(channel, mixed_voice=True)

    # Exactly one complete block before expiry, still within acquired frames.
    assert snapshot(269250, 0)["escritorio"]["measured_frames"] == 269250
    with pytest.raises(ValueError):
        snapshot(270000, 0)
    with pytest.raises(ValueError):
        snapshot(269250, 1)


def test_explicit_empty_message_is_distinct_from_unassessed_and_negative():
    values = (b"", floor(1), floor(1, 1), floor(2, 1, 1))
    payload = b"".join(
        mic(room, more=field(18, block(value)))
        for room, value in zip(watch.ROOMS, values, strict=True)
    )
    with pc_client(payload, "hf16")("audio") as channel:
        rows = watch.coverage_snapshot(channel, mixed_voice=True)
    assert [tuple(row[k] for k in MIXED) for row in rows.values()] == [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (2, 1, 1),
    ]
    explicit = b"".join(field(tag, 0) for tag in (3, 1, 2))
    assert watch.coverage_block(
        block(explicit), mixed_voice=True
    ) == watch.coverage_block(block(), mixed_voice=True)
    # The empty extension does not replace any required predecessor.
    full = {tag: b"" for tag in range(8, 14)}
    for missing in (None, *full):
        wire = floor(1) + b"".join(
            field(k, v) for k, v in reversed(full.items()) if k != missing
        )
        msg = coverage() + field(12, wire)
        if missing is None:
            row = watch.coverage_block(msg, mixed_voice=True)
            assert row["mixed_opportunities"] == row["raw_live_zero"] == 0
        else:
            with pytest.raises(ValueError):
                watch.coverage_block(msg, mixed_voice=True)


def test_disjoint_opportunities_debit_both_bands_even_without_assessment():
    # One sustained, two early and one soft opportunity, all unassessed.
    # A mixed set of k windows can spend k..24*k low pairs, the rest soft.
    for f, s in product(
        (0, 1, 2, 12, 13, 23, 24, 25, 26, 47, 48, 49, 50, 74, 96), repeat=2
    ):
        low, soft = 75 + f, 25 + s
        base = (
            floor(low + soft, low, 1, 0, 0, 0, 1)
            + field(8, floor(1))
            + field(9, floor(2))
            + field(10, floor(soft))
            + field(11, floor(1))
            + field(12, floor(low))
        )
        for k in range(9):
            message = block(floor(k), base=base)
            if any(used <= f and 25 * k - used <= s for used in range(k, 24 * k + 1)):
                row = watch.coverage_block(message, mixed_voice=True)
                assert tuple(row[key] for key in MIXED) == (k, 0, 0)
            else:
                with pytest.raises(ValueError):
                    watch.coverage_block(message, mixed_voice=True)


def test_nested_counts_and_wrong_wire_types_rejected_without_partial_rows(capsys):
    for opportunities, assessed, speech in product(range(4), repeat=3):
        data = (opportunities, assessed, speech)
        msg = block(floor(*data))
        if speech <= assessed <= opportunities <= 2:
            row = watch.coverage_block(msg, mixed_voice=True)
            assert tuple(row[k] for k in MIXED) == data
        else:
            with pytest.raises(ValueError):
                watch.coverage_block(msg, mixed_voice=True)
    bad = [
        block(0),
        block(0.0),
        block(field(4, 0)),
        block(b"\x08\x81\x00"),
        block(field(1, 1) + field(1, 1)),
        block(base=BASE + field(13, b"")),
        block(base=BASE + field(14, b"")),
        block(base=PREFIX + field(11, b"") + field(12, b"")),
        block(n=749),
        block(base=floor(0) + b"".join(field(k, b"") for k in range(8, 13))),
    ]
    for tag in (1, 2, 3):
        for replacement in (b"private_do_not_return", 0.0, 1 << 64, (1 << 64) - 1):
            bad.append(
                block(
                    b"".join(
                        field(k, replacement if k == tag else 1) for k in (1, 2, 3)
                    )
                )
            )
    for message in bad:
        with pytest.raises(ValueError):
            watch.coverage_block(message, mixed_voice=True)
        assert (
            watch.private_coverage(
                pc_client(OTHER + mic(more=field(18, message)), "hf16"),
                mixed_voice=True,
            )
            == 1
        )
        assert capsys.readouterr() == ("", "")

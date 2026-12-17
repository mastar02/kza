"""HF10. Synthetic byte strings and a single local RPC double only."""

from itertools import product
import json
import runpy
import sys
from types import SimpleNamespace

import pytest

import test_quiet_levels as qd
from test_private_floor import EXPECTED, floor
from test_private_peer_voice import COUNTS
from test_private_soft import VALID as HF9
from test_watch_audio import SCRIPTS, coverage, field, mic, observe, pc_client, watch


VOICE = ("soft_opportunities", "soft_assessed", "soft_speech_like")
PREVIOUS = {8: floor(2, 1, 1), 9: floor(4, 3, 2), 10: floor(582, 210, 111)}
PREFIX = COUNTS + b"".join(field(k, v) for k, v in PREVIOUS.items())


def hf10(voice=b"", *, prefix=PREFIX, n=750):
    return coverage(n) + field(12, prefix + field(11, voice))


VALID = hf10(floor(23, 17, 9))
OTHER = b"".join(mic(room, more=field(18, VALID)) for room in watch.ROOMS[1:])
ALL = OTHER + mic(more=field(18, VALID))


def cli(monkeypatch, transport, *args):
    monkeypatch.setitem(sys.modules, "grpc", transport)
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", *args])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    return result.value.code


def test_explicit_local_snapshot_preserves_hf9_and_only_adds_three_counts(
    monkeypatch, capsys
):
    opened = []

    def connect(target, *, options):
        opened.append(target)
        assert ("grpc.default_authority", "localhost") in options
        return pc_client(ALL, "hf10")("audio")

    transport = SimpleNamespace(insecure_channel=connect)
    assert cli(monkeypatch, transport, "private-soft-voice") == 0
    assert opened == [f"unix:///run/user/{watch.os.getuid()}/nexa/audio.sock"]
    row = dict(
        EXPECTED,
        opportunities=2,
        assessed=1,
        speech_like=1,
        early_opportunities=4,
        early_assessed=3,
        early_speech_like=2,
        soft_frames=582,
        soft_peer_raised=210,
        soft_peer_strong=111,
        soft_opportunities=23,
        soft_assessed=17,
        soft_speech_like=9,
    )
    assert {k: v for k, v in row.items() if k not in VOICE} == watch.coverage_block(
        HF9, soft=True
    )
    expected = {room.decode(): row for room in watch.ROOMS}
    assert capsys.readouterr() == (
        json.dumps(expected, separators=(",", ":")) + "\n",
        "",
    )


def test_cli_is_exclusive_and_silent_without_transport(monkeypatch, capsys):
    mode = "private-soft-voice"
    assert cli(monkeypatch, None, mode) == 1
    for args in ((mode, "private-soft"), ("human", mode), (mode, "2", "1")):
        assert cli(monkeypatch, None, *args) == 2
    assert capsys.readouterr() == ("", "")


def test_cli_rejects_mixed_modes_before_opening_a_transport(monkeypatch, capsys):
    def reject(*args, **kwargs):
        pytest.fail("invalid arguments opened a channel")

    transport = SimpleNamespace(insecure_channel=reject)
    mode = "private-soft-voice"
    for args in (
        (mode, "private-soft"),
        ("private-soft", mode),
        (mode, mode),
        ("human", mode),
        (mode, "human"),
        (mode, "2", "1"),
        ("2", "1", mode),
    ):
        assert cli(monkeypatch, transport, *args) == 2
        assert capsys.readouterr() == ("", "")


def test_cli_failure_and_partial_snapshot_use_one_local_call(monkeypatch, capsys):
    from unittest.mock import MagicMock

    for payload, code in (
        (RuntimeError("private_do_not_return"), 1),
        (OTHER + mic(more=field(18, HF9)), 1),
        (OTHER + mic(), 3),
    ):
        # Check the call outside the exception-silencing CLI, including on
        # code 1. An assertion inside a transport double could also return 1.
        connect = MagicMock()
        channel = connect.return_value.__enter__.return_value
        call = channel.unary_unary.return_value
        if isinstance(payload, Exception):
            call.side_effect = payload
        else:
            call.return_value = payload
        transport = SimpleNamespace(insecure_channel=connect)
        assert cli(monkeypatch, transport, "private-soft-voice") == code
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
            metadata=(("x-nexa-probe-coverage", "hf10"),),
        )
        out, err = capsys.readouterr()
        assert err == ""
        if code == 1:
            assert out == ""
        else:
            valid = watch.coverage_block(VALID, soft_voice=True)
            expected = {name.decode(): valid for name in watch.ROOMS}
            expected["escritorio"] = None
            assert out == json.dumps(expected, separators=(",", ":")) + "\n"


def test_absent_room_zero_incomplete_and_measured_are_distinct(capsys):
    blocks = (None, hf10(), hf10(floor(1)), VALID)
    payload = b"".join(
        mic(room, more=field(18, block) if block is not None else b"")
        for room, block in zip(watch.ROOMS, blocks, strict=True)
    )
    assert watch.private_coverage(pc_client(payload, "hf10"), soft_voice=True) == 3
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert not err and result["escritorio"] is None
    assert [
        tuple(result[room.decode()][k] for k in VOICE) for room in watch.ROOMS[1:]
    ] == [(0, 0, 0), (1, 0, 0), (23, 17, 9)]
    # An explicitly present zero-valued submessage may omit every scalar.
    zeros = b"".join(field(i, 0) for i in range(1, 4))
    assert watch.coverage_block(hf10(zeros), soft_voice=True) == watch.coverage_block(
        hf10(), soft_voice=True
    )
    with pytest.raises(ValueError):
        watch.coverage_block(HF9, soft_voice=True)


def test_windows_use_only_soft_frames_even_when_the_peer_is_quiet():
    prefix = COUNTS + field(8, PREVIOUS[8]) + field(9, PREVIOUS[9])
    for frames in (0, 24, 25, 26, 49, 50, 74, 75, 582):
        maximum = frames // 25
        base = prefix + field(10, floor(frames))
        for n, assessed, speech in product({0, 1, 2, maximum, maximum + 1}, repeat=3):
            block = hf10(floor(n, assessed, speech), prefix=base)
            if speech <= assessed <= n <= maximum:
                row = watch.coverage_block(block, soft_voice=True)
                assert tuple(row[k] for k in VOICE) == (n, assessed, speech)
            else:
                with pytest.raises(ValueError):
                    watch.coverage_block(block, soft_voice=True)


@pytest.mark.parametrize(
    "sustained,early,pairs,soft",
    [
        ((2, 0, 0), (4, 4, 4), (75, 1, 0), (3, 3, 3)),
        ((2, 2, 2), (4, 0, 0), (50, 1, 1), (2, 2, 2)),
        ((2, 2, 1), (4, 2, 0), (75, 75, 1), (3, 2, 2)),
        ((2, 1, 0), (4, 4, 3), (582, 582, 582), (23, 0, 0)),
    ],
)
def test_three_voice_bands_are_independent_of_peer_energy(
    sustained, early, pairs, soft
):
    prefix = (
        COUNTS
        + field(8, floor(*sustained))
        + field(9, floor(*early))
        + field(10, floor(*pairs))
    )
    row = watch.coverage_block(hf10(floor(*soft), prefix=prefix), soft_voice=True)
    for name, expected in (("", sustained), ("early_", early), ("soft_", soft)):
        assert (
            tuple(row[name + k] for k in ("opportunities", "assessed", "speech_like"))
            == expected
        )
    assert (
        row["soft_frames"],
        row["soft_peer_raised"],
        row["soft_peer_strong"],
    ) == pairs


def test_empty_submessages_require_every_capability_and_at_least_one_pair():
    def decode(paired, tags):
        data = floor(paired) + b"".join(field(tag, b"") for tag in tags)
        return watch.coverage_block(coverage() + field(12, data), soft_voice=True)

    tags = (8, 9, 10, 11)
    row = decode(1, tags)
    assert row == decode(1, reversed(tags))
    assert tuple(row[k] for k in VOICE) == (0, 0, 0)
    with pytest.raises(ValueError):
        decode(0, tags)
    for missing in tags:
        with pytest.raises(ValueError):
            decode(1, (tag for tag in tags if tag != missing))


def test_each_capability_is_required_and_wire_types_are_closed(capsys):
    invalid = [
        HF9,
        hf10(prefix=PREFIX + field(11, b"")),
        hf10(prefix=PREFIX + field(12, b"")),
        coverage() + field(12, PREFIX + field(11, 0)),
        coverage() + field(12, PREFIX + field(11, 0.0)),
        HF9 + field(11, b""),
        VALID + field(11, b""),
        hf10(n=751),
        hf10(n=270000),
    ]
    for key in PREVIOUS:
        rest = COUNTS + b"".join(field(k, v) for k, v in PREVIOUS.items() if k != key)
        invalid.extend([hf10(prefix=rest), hf10(prefix=rest + field(key, 0))])
    # Keep all tags and valid soft voice counters. An impossible predecessor
    # still invalidates the entire snapshot, even if its own wire type is valid.
    for key, value in (
        (8, floor(1)),
        (9, floor(3)),
        (10, floor(583)),
        (10, floor(582, 583)),
        (10, floor(582, 1, 2)),
    ):
        bad = {**PREVIOUS, key: value}
        prefix = COUNTS + b"".join(field(k, v) for k, v in bad.items())
        invalid.append(hf10(floor(23, 17, 9), prefix=prefix))
    for tag in (1, 2, 3):
        invalid.extend(
            [
                hf10(field(tag, 0) * 2),
                hf10(field(tag, 1 << 64)),
                hf10(field(tag, 0.0)),
                hf10(field(tag, b"private_do_not_return")),
            ]
        )
    invalid.extend(hf10(data) for data in (field(4, 0), bytes((8, 129, 0))))
    for block in invalid:
        with pytest.raises(ValueError):
            watch.coverage_block(block, soft_voice=True)
        connect = pc_client(OTHER + mic(more=field(18, block)), "hf10")
        with connect("audio") as channel, pytest.raises(ValueError):
            watch.coverage_snapshot(channel, soft_voice=True)
        assert watch.private_coverage(connect, soft_voice=True) == 1
        assert capsys.readouterr() == ("", "")


def test_truncated_varint_fails_at_the_reader_and_remains_private(capsys):
    # A missing continuation byte reaches the end of the wire buffer.
    # Keep this distinct from a complete but noncanonical varint.
    block = hf10(bytes((8, 128)))
    with pytest.raises(IndexError) as error:
        watch.coverage_block(block, soft_voice=True)
    assert error.traceback[-1].name == "varint"
    connect = pc_client(OTHER + mic(more=field(18, block)), "hf10")
    assert watch.private_coverage(connect, soft_voice=True) == 1
    assert capsys.readouterr() == ("", "")


def test_block_size_is_bounded_again_by_the_rooms_captured_frames(capsys):
    # Both are legal block lengths. Only the second exceeds this mic's
    # 123456 captured frames. The other three rooms are unchanged.
    for n in (123000, 123750):
        block = hf10(n=n)
        row = watch.coverage_block(block, soft_voice=True)
        assert row["measured_frames"] == n
        connect = pc_client(OTHER + mic(more=field(18, block)), "hf10")
        with connect("audio") as channel:
            if n == 123000:
                assert (
                    watch.coverage_snapshot(channel, soft_voice=True)["escritorio"]
                    == row
                )
            else:
                with pytest.raises(ValueError):
                    watch.coverage_snapshot(channel, soft_voice=True)
                assert watch.private_coverage(connect, soft_voice=True) == 1
    assert capsys.readouterr() == ("", "")


def test_rpc_failure_or_stale_snapshot_never_prints_partial_results(capsys):
    for payload in (
        RuntimeError("private_do_not_return"),
        OTHER,
        ALL + mic(),
        b"".join(mic(room) for room in watch.ROOMS),
        OTHER + mic(age=2000, more=field(18, VALID)),
        OTHER + mic(state=1, more=field(18, VALID)),
    ):
        connect = pc_client(payload, "hf10")
        error = RuntimeError if isinstance(payload, RuntimeError) else ValueError
        with connect("audio") as channel, pytest.raises(error):
            watch.coverage_snapshot(channel, soft_voice=True)
        assert watch.private_coverage(connect, soft_voice=True) == 1
        assert capsys.readouterr() == ("", "")


def test_no_earlier_projection_can_request_or_display_soft_voice(capsys):
    for version, flags in (
        ("pc1", {}),
        ("pc2", {"starts": True}),
        ("hf4", {"floor": True}),
        ("hf5", {"peer_voice": True}),
        ("hf6", {"early_voice": True}),
        ("hf9", {"soft": True}),
    ):
        with pytest.raises(ValueError):
            watch.coverage_block(VALID, **flags)
        assert watch.private_coverage(pc_client(ALL, version), **flags) == 1
        if flags:
            with pytest.raises(ValueError):
                watch.coverage_snapshot(None, soft_voice=True, **flags)
    for flag in (0, 1, None, "true"):
        assert (
            watch.private_coverage(
                lambda _: pytest.fail("transport opened"), soft_voice=flag
            )
            == 1
        )
    plain = b"".join(mic(room) for room in watch.ROOMS)
    assert observe(ALL + field(5, 1)) == observe(plain + field(5, 1))

    def inject(_, rows):
        rows[0][18] = VALID

    survey = qd.Channel(lambda i: qd.snapshot(i, inject))
    assert survey.run() == 1 and survey.calls == 1
    assert capsys.readouterr() == ("", "")

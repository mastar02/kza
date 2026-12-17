"""HF18. Synthetic coverage blocks and isolated RPC doubles only."""

from itertools import product
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from test_private_floor import floor
from test_private_mixed_voice import BASE, VALID as HF16
from test_private_soft_voice import cli
from test_watch_audio import coverage, field, mic, observe, pc_client, watch


BANDS = ("early", "sustained", "soft", "mixed")
FIELDS = ("known", "quiet", "sustained", "peer_known", "peer_quiet", "both")
# HF16 (assessed, speech_like) = (3, 2), (1, 1), (17, 9), (1, 1).
MATCHES = (
    (2, 1, 1, 1, 0, 1),
    (1, 1, 0, 1, 1, 0),
    (14, 5, 6, 8, 3, 4),
    (1, 0, 0, 1, 0, 0),
)
PREFIX = BASE + field(13, floor(2, 1, 1))


def message(rows):
    return b"".join(field(tag, row) for tag, row in enumerate(rows, 1))


def block(pairs, *, base=PREFIX):
    return coverage() + field(12, base + field(14, pairs))


def read(data):
    return watch.coverage_block(data, voice_pairs=True)


EMPTY = message([b""] * 4)
FULL = message(floor(*counts) for counts in MATCHES)
VALID = block(FULL)
OTHER = b"".join(mic(room, more=field(18, VALID)) for room in watch.ROOMS[1:])
ALL = OTHER + mic(more=field(18, VALID))


def test_opt_in_sends_only_hf18_and_preserves_the_hf16_projection(capsys):
    previous = watch.coverage_block(HF16, mixed_voice=True)
    expected = {
        **previous,
        **{
            f"pair_{band}_{name}": value
            for band, counts in zip(BANDS, MATCHES, strict=True)
            for name, value in zip(FIELDS, counts, strict=True)
        },
    }
    assert read(VALID) == expected
    assert len(expected) == len(previous) + 24
    for payload, code in ((ALL, 0), (OTHER + mic(), 3)):
        connect = MagicMock()
        channel = connect.return_value.__enter__.return_value
        call = channel.unary_unary.return_value
        call.return_value = payload
        assert watch.private_coverage(connect, voice_pairs=True) == code
        connect.assert_called_once_with("audio")
        channel.unary_unary.assert_called_once_with(
            "/nexa.v1.AudioService/GetMicrophones"
        )
        call.assert_called_once_with(
            b"",
            timeout=2,
            wait_for_ready=False,
            metadata=(("x-nexa-probe-coverage", "hf18"),),
        )
        rooms = {room.decode(): expected for room in watch.ROOMS}
        if code == 3:
            rooms["escritorio"] = None
        output = capsys.readouterr()
        assert not output.err and "private_do_not_return" not in output.out
        assert json.loads(output.out) == rooms


def test_no_cli_public_projection_or_legacy_opt_in(monkeypatch, capsys):
    def reject(*args, **kwargs):
        pytest.fail("unexpected connection")

    transport = SimpleNamespace(insecure_channel=reject)
    for args in (("private-voice-pairs",), ("hf18",), ("human", "private-voice-pairs")):
        assert cli(monkeypatch, transport, *args) == 2
    for old in (
        None,
        "starts",
        "floor",
        "peer_voice",
        "early_voice",
        "soft",
        "soft_voice",
        "raw_pairs",
        "mixed_voice",
    ):
        flags = {old: True} if old else {}
        with pytest.raises(ValueError):
            watch.coverage_block(VALID, **flags)
        if old:
            assert watch.private_coverage(reject, voice_pairs=True, **flags) == 1
    for value in (1, 0, None, "true"):
        assert watch.private_coverage(reject, voice_pairs=value) == 1
    plain = b"".join(mic(room) for room in watch.ROOMS)
    assert observe(ALL + field(5, 1)) == observe(plain + field(5, 1))
    assert capsys.readouterr() == ("", "")


def test_empty_counts_witness_unknown_live_vad_but_never_replace_missing_bands():
    # All assessments may lack valid live evidence, even peer-positive ones.
    expected = read(block(EMPTY))
    assert expected["soft_speech_like"] == 9
    assert all(expected[f"pair_{b}_{k}"] == 0 for b in BANDS for k in FIELDS)
    zeros = b"".join(field(k, 0) for k in range(6, 0, -1))
    assert read(block(b"".join(field(k, zeros) for k in range(4, 0, -1)))) == expected
    # All predecessor messages are required even without opportunities.
    base = floor(1)
    for missing in (None, *range(8, 14)):
        prefix = base + b"".join(field(k, b"") for k in range(8, 14) if k != missing)
        wire = block(EMPTY, base=prefix)
        if missing is None:
            assert read(wire)["pair_mixed_known"] == 0
            with pytest.raises(ValueError):
                read(block(message([floor(1), b"", b"", b""]), base=prefix))
        else:
            with pytest.raises(ValueError):
                read(wire)
    for missing in range(1, 5):
        with pytest.raises(ValueError):
            read(block(b"".join(field(k, b"") for k in range(1, 5) if k != missing)))
    for invalid in (HF16, block(b""), block(FULL, base=BASE)):
        with pytest.raises(ValueError):
            read(invalid)


def enumerate_windows():
    # Generate realizable observations from two individual assessments.
    # This oracle never subtracts totals or reconstructs residual cells.
    observations = set()
    for windows in product(
        product(("?", "quiet", "brief", "sustained"), (0, 1)), repeat=2
    ):
        known = [s for s, _ in windows if s != "?"]
        positive = [s for s, present in windows if present]
        observations.add(
            (
                len(positive),
                len(known),
                known.count("quiet"),
                known.count("sustained"),
                len(positive) - positive.count("?"),
                positive.count("quiet"),
                positive.count("sustained"),
            )
        )
    return observations


def isolated_prefix(tag, speech):
    # Only the selected band is assessed. Two 75-frame floor runs,
    # two soft windows, two mixed and one unused pair.
    def meter(band, total):
        return floor(total, 2, speech) if tag == band else floor(total)

    return (
        floor(251, 175, 2, 0, 0, 0, 2)
        + field(8, meter(2, 2))
        + field(9, meter(1, 4))
        + field(10, floor(76))
        + field(11, meter(3, 2))
        + field(12, floor(175))
        + field(13, meter(4, 2))
    )


@pytest.mark.parametrize("tag", range(1, 5), ids=BANDS)
def test_all_two_window_tables_against_individual_assignments(tag):
    possible = enumerate_windows()
    assert len(possible) == 36
    for candidate in product(range(3), repeat=7):
        speech, *counters = candidate
        rows = [b""] * 4
        rows[tag - 1] = floor(*counters)
        data = block(message(rows), base=isolated_prefix(tag, speech))
        if candidate in possible:
            row = read(data)
            assert [row[f"pair_{BANDS[tag-1]}_{k}"] for k in FIELDS] == counters
        else:
            with pytest.raises(ValueError):
                read(data)


def test_bad_nested_wires_never_release_an_earlier_room(capsys):
    bad = [
        block(1),
        block(0.0),
        block(FULL + field(5, b"")),
        block(FULL, base=PREFIX + field(14, EMPTY)),
        block(EMPTY + field(1, b"")),
        block(FULL[:-1]),
        block(message([b"\x08\x80\x00", b"", b"", b""])),
        block(message([field(7, 0), b"", b"", b""])),
    ]
    for band in range(1, 5):
        for value in (1, 0.0):
            bad.append(block(message(value if k == band else b"" for k in range(1, 5))))
        for tag in range(1, 7):
            for scalar in (
                field(tag, 0) * 2,
                field(tag, b"private_do_not_return"),
                field(tag, 0.0),
                field(tag, (1 << 64) - 1),
                field(tag, 1 << 64),
            ):
                bad.append(
                    block(message(scalar if k == band else b"" for k in range(1, 5)))
                )
    for data in bad:
        with pytest.raises(ValueError):
            read(data)
        payload = OTHER + mic(more=field(18, data))
        assert watch.private_coverage(pc_client(payload, "hf18"), voice_pairs=True) == 1
        assert capsys.readouterr() == ("", "")


def test_unassessed_opportunities_do_not_count_as_known_live_windows():
    # All three early quiet observations would fit in the four opportunities,
    # but the producer only assessed two. This must fail even without positives.
    prefix = isolated_prefix(1, 0)
    for n in (2, 3):
        data = block(message([floor(n, n), b"", b"", b""]), base=prefix)
        if n == 2:
            assert read(data)["pair_early_quiet"] == n
        else:
            with pytest.raises(ValueError):
                read(data)


def test_last_complete_block_does_not_extend_the_grant():
    wire = field(12, PREFIX + field(14, FULL))
    assert read(coverage(269250) + wire)["measured_frames"] == 269250
    for n in (749, 269251, 270000):
        with pytest.raises(ValueError):
            read(coverage(n) + wire)


def test_expiry_and_transport_fail_closed(capsys):
    for result in (
        OTHER + mic(age=2000, more=field(18, VALID)),
        OTHER
        + mic(more=field(18, coverage(123750) + field(12, PREFIX + field(14, FULL)))),
        OTHER + mic(state=1, more=field(18, VALID)),
        OTHER + mic(more=field(18, HF16)),
        OTHER + mic(more=field(18, block(EMPTY[:-1]))),
        b"".join(mic(room) for room in watch.ROOMS),
        RuntimeError("private_do_not_return"),
    ):
        assert watch.private_coverage(pc_client(result, "hf18"), voice_pairs=True) == 1
        assert capsys.readouterr() == ("", "")

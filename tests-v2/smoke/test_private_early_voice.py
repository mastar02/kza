"""HF6. Synthetic frame partitions and private RPC doubles only."""

from itertools import product
import json
import runpy
import sys
from types import SimpleNamespace

import pytest

import test_quiet_levels as qd
from test_private_floor import EXPECTED, FULL, floor
from test_private_peer_voice import COUNTS, VALID as HF5
from test_watch_audio import SCRIPTS, coverage, field, mic, observe, pc_client, watch


def hf6(counts=b"", peer=b"", early=b"", *, n=750):
    return coverage(n) + field(12, counts + field(8, peer) + field(9, early))


VALID = hf6(COUNTS, floor(2, 1, 1), floor(4, 3, 2))
OTHERS = b"".join(mic(room, more=field(18, VALID)) for room in watch.ROOMS[1:])
ALL = OTHERS + mic(more=field(18, VALID))


@pytest.mark.parametrize("extra", [[], ["private-peer-voice"]])
def test_single_local_opt_in_and_exact_output(extra, monkeypatch, capsys):
    opened = []

    def connect(target, *, options):
        opened.append(target)
        assert ("grpc.default_authority", "localhost") in options
        return pc_client(ALL, "hf6")("audio")

    monkeypatch.setitem(sys.modules, "grpc", SimpleNamespace(insecure_channel=connect))
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", "private-early-voice", *extra])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    output = capsys.readouterr()
    if extra:
        assert result.value.code == 2 and not opened and output == ("", "")
        return
    assert result.value.code == 0
    assert opened == [f"unix:///run/user/{watch.os.getuid()}/nexa/audio.sock"]
    row = dict(
        EXPECTED,
        opportunities=2,
        assessed=1,
        speech_like=1,
        early_opportunities=4,
        early_assessed=3,
        early_speech_like=2,
    )
    expected = {room.decode(): row for room in watch.ROOMS}
    assert output.err == ""
    assert output.out == json.dumps(expected, separators=(",", ":")) + "\n"


def test_missing_transport_fails_silently(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "grpc", None)
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", "private-early-voice"])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    assert result.value.code == 1 and capsys.readouterr() == ("", "")


def test_hf6_distinguishes_missing_empty_unassessed_and_assessed_zero(capsys):
    payload = (
        mic()
        + mic(b"living", more=field(18, hf6(floor(24, 24))))
        + mic(b"cocina", more=field(18, hf6(floor(49, 49), early=floor(1))))
        + mic(b"hall", more=field(18, hf6(floor(74, 74), early=floor(2, 2))))
    )
    assert watch.private_coverage(pc_client(payload, "hf6"), early_voice=True) == 3
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert not err and result["escritorio"] is None
    assert [
        (
            r["early_opportunities"],
            r["early_assessed"],
            r["early_speech_like"],
            r["opportunities"],
        )
        for r in (result["living"], result["cocina"], result["hall"])
    ] == [(0, 0, 0, 0), (1, 0, 0, 0), (2, 2, 0, 0)]
    assert watch.coverage_block(hf6(), early_voice=True)["early_opportunities"] == 0


def test_hf6_bounds_match_ticks_in_every_short_run_partition():
    # Enumerate possible totals by appending one uninterrupted run. The
    # unobserved interruptions between runs need not consume measured frames.
    partitions = [{0}]
    for size in range(1, 151):
        partitions.append(
            {
                previous + sum(length >= tick for tick in (25, 50))
                for length in range(1, min(size, 74) + 1)
                for previous in partitions[size - length]
            }
        )
    for lengths in ((), (75,), (99, 100, 125)):
        sustained = sum(len(range(75, n + 1)) for n in lengths)
        peer = floor(sum(len(range(75, n + 1, 25)) for n in lengths))
        required = sum(n >= tick for n in lengths for tick in (25, 50))
        for size, totals in enumerate(partitions):
            low = size + sum(lengths)
            counts = floor(low, low, sustained, 0, 0, 0, len(lengths))
            for seen in range(required + max(totals) + 2):
                block = hf6(counts, peer, floor(seen))
                if seen - required in totals:
                    row = watch.coverage_block(block, early_voice=True)
                    assert row["early_opportunities"] == seen
                else:
                    with pytest.raises(ValueError):
                        watch.coverage_block(block, early_voice=True)


def test_hf6_inclusions_and_grant_bounds_are_independent_of_late_window():
    for assessed, speech_like in product(range(6), repeat=2):
        # Missing late assessments impose no lower bound on early assessments.
        block = hf6(COUNTS, floor(2), floor(4, assessed, speech_like))
        if speech_like <= assessed <= 4:
            row = watch.coverage_block(block, early_voice=True)
            assert row["early_speech_like"] == speech_like and not row["assessed"]
        else:
            with pytest.raises(ValueError):
                watch.coverage_block(block, early_voice=True)
    for n in (750, 1500, 269250):
        late = len(range(75, n + 1, 25))
        counts = floor(n, n, n - 74, 0, 0, 0, 1)
        for early in (1, 2, 3):
            block = hf6(counts, floor(late, late, late), floor(early), n=n)
            if early == 2:
                assert (
                    watch.coverage_block(block, early_voice=True)["speech_like"] == late
                )
            else:
                with pytest.raises(ValueError):
                    watch.coverage_block(block, early_voice=True)
    for n in (0, 749, 751, 270000, 270750):
        with pytest.raises(ValueError):
            watch.coverage_block(hf6(n=n), early_voice=True)


def test_hf6_rejects_missing_corrupt_or_mixed_extensions_without_partial_rows(capsys):
    invalid = [
        RuntimeError("private_do_not_return"),
        b"".join(mic(room) for room in watch.ROOMS),
        OTHERS,
        ALL + mic(),
        ALL + field(2, 2),
        OTHERS + mic(age=2000, more=field(18, VALID)),
        OTHERS + mic(state=1, more=field(18, VALID)),
    ]
    for data in [
        coverage(),
        FULL,
        HF5,
        coverage() + field(12, b""),
        coverage() + field(12, field(8, b"")),
        coverage() + field(12, field(9, b"")),
        VALID + field(11, b""),
        VALID + field(12, b""),
        coverage() + field(12, field(8, b"") + field(9, 0)),
        hf6(field(8, b"")),
        hf6(field(9, b"")),
        hf6(field(10, b"")),
        hf6(floor(75, 75, 2, 0, 0, 0, 1), floor(1), floor(2)),
        hf6(COUNTS, floor(3), floor(4)),
        hf6(COUNTS, floor(2, 1, 2), floor(4)),
        hf6(COUNTS, field(4, 0), floor(4)),
        hf6(n=123750),
    ]:
        invalid.append(OTHERS + mic(more=field(18, data)))
    for early in [
        b"",
        field(1, 4) * 2,
        field(1, 4) + field(2, 0) * 2,
        field(1, 4) + field(4, 1),
        field(1, 4) + field(3, b"private_do_not_return"),
        field(1, 4.0),
        field(1, 1 << 64),
        bytes([8, 132, 0]),
        bytes([8, 128]),
    ]:
        invalid.append(OTHERS + mic(more=field(18, hf6(COUNTS, floor(2), early))))
    for index, data in enumerate(invalid):
        assert (
            watch.private_coverage(pc_client(data, "hf6"), early_voice=True) == 1
        ), index
        assert capsys.readouterr() == ("", ""), index


def test_hf6_never_changes_earlier_views(capsys):
    for version, flags in (
        ("pc1", {}),
        ("pc2", {"starts": True}),
        ("hf4", {"floor": True}),
        ("hf5", {"peer_voice": True}),
    ):
        assert watch.private_coverage(pc_client(ALL, version), **flags) == 1
        if flags:
            with pytest.raises(ValueError):
                watch.coverage_snapshot(None, early_voice=True, **flags)
    for value in (1, 0, None, "true"):
        with pytest.raises(ValueError):
            watch.coverage_block(VALID, early_voice=value)
    ordinary = b"".join(mic(room) for room in watch.ROOMS)
    assert observe(ALL + field(5, 1)) == observe(ordinary + field(5, 1))

    def change(_, rows):
        rows[0][18] = VALID

    survey = qd.Channel(lambda i: qd.snapshot(i, change))
    assert survey.run() == 1 and survey.calls == 1
    assert capsys.readouterr() == ("", "")

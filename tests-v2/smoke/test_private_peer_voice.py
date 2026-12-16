"""HF5 on synthetic wire messages and a local RPC double."""

from itertools import combinations, pairwise, product
import json
import runpy
import sys
from types import SimpleNamespace

import pytest

import test_quiet_levels as qd
from test_private_floor import EXPECTED, FULL, floor
from test_watch_audio import SCRIPTS, coverage, field, mic, observe, pc_client, watch


def hf5(counts, voice, *, n=750):
    return coverage(n) + field(12, counts + field(8, voice))


def measured(sustained, runs, *peer, n=750):
    low = 74 * runs + sustained
    return hf5(floor(low, low, sustained, 0, 0, 0, runs), floor(*peer), n=n)


COUNTS = floor(740, 158, 10, 1, 7, 5, 2)
VALID = hf5(COUNTS, floor(2, 1, 1))
OTHERS = b"".join(mic(room, more=field(18, VALID)) for room in watch.ROOMS[1:])
ALL = OTHERS + mic(more=field(18, VALID))


@pytest.mark.parametrize("extra", [[], ["private-floor"]])
def test_hf5_cli_reads_only_one_local_snapshot_or_rejects_extra_args(
    extra, monkeypatch, capsys
):
    opened = []

    def connect(target, *, options):
        opened.append(target)
        assert ("grpc.default_authority", "localhost") in options
        return pc_client(ALL, "hf5")("audio")

    monkeypatch.setitem(sys.modules, "grpc", SimpleNamespace(insecure_channel=connect))
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", "private-peer-voice", *extra])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    output = capsys.readouterr()
    if extra:
        assert result.value.code == 2 and not opened and output == ("", "")
        return
    assert result.value.code == 0
    assert opened == [f"unix:///run/user/{watch.os.getuid()}/nexa/audio.sock"]
    row = dict(EXPECTED, opportunities=2, assessed=1, speech_like=1)
    expected = {room.decode(): row for room in watch.ROOMS}
    assert output.err == ""
    assert output.out == json.dumps(expected, separators=(",", ":")) + "\n"


@pytest.mark.parametrize(("extra", "code"), [([], 1), (["private-floor"], 2)])
def test_hf5_unavailable_transport_is_silent(extra, code, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "grpc", None)
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", "private-peer-voice", *extra])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    assert result.value.code == code and capsys.readouterr() == ("", "")


def test_absent_no_opportunity_unassessed_and_assessed_zero_are_distinct(capsys):
    payload = (
        mic()
        + mic(b"living", more=field(18, hf5(floor(74, 74), b"")))
        + mic(b"cocina", more=field(18, measured(1, 1, 1)))
        + mic(b"hall", more=field(18, measured(26, 1, 2, 2)))
    )
    assert watch.private_coverage(pc_client(payload, "hf5"), peer_voice=True) == 3
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert not err and result["escritorio"] is None
    assert [
        (
            result[room]["opportunities"],
            result[room]["assessed"],
            result[room]["speech_like"],
        )
        for room in ("living", "cocina", "hall")
    ] == [(0, 0, 0), (1, 0, 0), (2, 2, 0)]


def test_hf5_bounds_match_explicit_ticks_in_all_short_run_partitions():
    # Split sustained frames into positive runs. Restore the initial 74
    # in each run and visit actual 75th, 100th, ... frame positions.
    for runs in range(1, 4):
        for sustained in range(runs, 77):
            possible = {
                sum(
                    len(range(75, 74 + end - start + 1, 25))
                    for start, end in pairwise((0, *cuts, sustained))
                )
                for cuts in combinations(range(1, sustained), runs - 1)
            }
            for count in range(max(possible) + 2):
                data = measured(sustained, runs, count)
                if count in possible:
                    assert (
                        watch.coverage_block(data, peer_voice=True)["opportunities"]
                        == count
                    )
                else:
                    with pytest.raises(ValueError):
                        watch.coverage_block(data, peer_voice=True)


def test_hf5_inclusion_and_elapsed_frame_limits():
    for assessed, speech_like in product(range(5), repeat=2):
        data = measured(51, 1, 3, assessed, speech_like)
        if speech_like <= assessed <= 3:
            assert (
                watch.coverage_block(data, peer_voice=True)["speech_like"]
                == speech_like
            )
        else:
            with pytest.raises(ValueError):
                watch.coverage_block(data, peer_voice=True)
    for n in (750, 1500, 269250):
        ticks = len(range(75, n + 1, 25))
        data = measured(n - 74, 1, ticks, ticks, ticks, n=n)
        assert watch.coverage_block(data, peer_voice=True)["speech_like"] == ticks
    for n in (0, 749, 751, 270000, 270750):
        with pytest.raises(ValueError):
            watch.coverage_block(measured(1, 1, 1, n=n), peer_voice=True)


def test_hf5_refuses_malformed_extensions_and_mixed_results_without_output(capsys):
    invalid = [
        RuntimeError("private_do_not_return"),
        b"".join(mic(room) for room in watch.ROOMS),
        OTHERS,
        ALL + mic(),
        ALL + field(2, 3),
        OTHERS + mic(age=2000, more=field(18, VALID)),
        OTHERS + mic(state=1, more=field(18, VALID)),
    ]
    for block in [
        coverage(),
        FULL,
        VALID + field(11, b""),
        VALID + field(12, b""),
        coverage() + field(12, field(8, 1)),
        hf5(COUNTS + field(8, b""), floor(2)),
        hf5(COUNTS + field(9, 1), floor(2)),
        hf5(floor(74, 74, 1, 0, 0, 0, 1), floor(1)),
        hf5(floor(75, 75, 1, 0, 0, 1, 1), floor(1)),
        measured(0, 0, 1),
        measured(1, 0, 1),
        measured(1, 2, 2),
        measured(1, 1, 1, n=123750),
    ]:
        invalid.append(OTHERS + mic(more=field(18, block)))
    for extension in [
        b"",
        field(1, 2) * 2,
        field(1, 2) + field(2, 0) * 2,
        field(1, 2) + field(4, 1),
        field(1, 2) + field(3, b"private_do_not_return"),
        field(1, 2.0),
        field(1, 1 << 64),
        bytes([8, 130, 0]),
        bytes([8, 128]),
    ]:
        invalid.append(OTHERS + mic(more=field(18, hf5(COUNTS, extension))))
    for index, payload in enumerate(invalid):
        assert (
            watch.private_coverage(pc_client(payload, "hf5"), peer_voice=True) == 1
        ), index
        assert capsys.readouterr() == ("", ""), index


def test_hf5_cannot_enter_other_views(capsys):
    for version, flags in (
        ("pc1", {}),
        ("pc2", {"starts": True}),
        ("hf4", {"floor": True}),
    ):
        assert watch.private_coverage(pc_client(ALL, version), **flags) == 1
    for args in (dict(floor=True), dict(starts=True)):
        with pytest.raises(ValueError):
            watch.coverage_block(VALID, peer_voice=True, **args)
        with pytest.raises(ValueError):
            watch.coverage_snapshot(None, peer_voice=True, **args)
    ordinary = b"".join(mic(room) for room in watch.ROOMS)
    assert observe(ALL + field(5, 1)) == observe(ordinary + field(5, 1))

    def change(_, rows):
        rows[0][18] = VALID

    survey = qd.Channel(lambda i: qd.snapshot(i, change))
    assert survey.run() == 1 and survey.calls == 1
    assert capsys.readouterr() == ("", "")

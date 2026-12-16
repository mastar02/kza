"""HF4 against synthetic protobufs and an isolated GetMicrophones double."""

from itertools import product
import json
import runpy
import sys
from types import SimpleNamespace

import pytest

import test_quiet_levels as qd
from test_watch_audio import (
    SCRIPTS,
    coverage,
    encode,
    field,
    mic,
    observe,
    pc_client,
    watch,
)


def floor(*counts):
    return b"".join(field(k, n) for k, n in enumerate(counts, 1) if n)


def hf4(*counts, n=750):
    return coverage(n) + field(12, floor(*counts))


FULL = hf4(740, 158, 10, 1, 7, 5, 2)
EXPECTED = dict(
    measured_frames=750,
    paired_frames=740,
    low_frames=158,
    sustained=10,
    peer_quiet=1,
    peer_raised=7,
    peer_strong=5,
    runs=2,
)
OTHER = b"".join(mic(room, more=field(18, FULL)) for room in watch.ROOMS[1:])


@pytest.mark.parametrize("extra", [[], ["pc2"]])
def test_one_hf4_uds_call_or_none_on_invalid_args(extra, monkeypatch, capsys):
    payload = OTHER + mic(more=field(19, field(3, 881)) + field(18, FULL))
    opened = []

    def connect(target, *, options):
        opened.append(target)
        assert ("grpc.default_authority", "localhost") in options
        return pc_client(payload, "hf4")("audio")

    monkeypatch.setitem(sys.modules, "grpc", SimpleNamespace(insecure_channel=connect))
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", "private-floor", *extra])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    output = capsys.readouterr()
    if extra:
        assert result.value.code == 2 and not opened and output == ("", "")
        return
    assert result.value.code == 0
    assert opened == [f"unix:///run/user/{watch.os.getuid()}/nexa/audio.sock"]
    assert output.err == ""
    expected = {room: EXPECTED for room in ("escritorio", "cocina", "living", "hall")}
    assert output.out == json.dumps(expected, separators=(",", ":")) + "\n"


def test_unavailable_transport_fails_silently(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "grpc", None)
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", "private-floor"])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    assert result.value.code == 1
    assert capsys.readouterr() == ("", "")


def test_absent_room_block_unpaired_frames_and_low_runs_are_distinct(capsys):
    payload = (
        mic(b"living", more=field(18, hf4(74, 74)))
        + mic(b"escritorio", more=field(18, hf4()))
        + mic(b"cocina", more=field(18, hf4(75, 75, 1, 0, 1, 1, 1)))
        + mic(b"hall", state=4)
    )
    assert watch.private_coverage(pc_client(payload, "hf4"), floor=True) == 3
    out, err = capsys.readouterr()
    assert not err
    empty = dict.fromkeys(EXPECTED, 0) | {"measured_frames": 750}
    assert json.loads(out) == {
        "hall": None,
        "escritorio": empty,
        "living": dict(empty, paired_frames=74, low_frames=74),
        "cocina": dict(
            empty,
            paired_frames=75,
            low_frames=75,
            sustained=1,
            peer_raised=1,
            peer_strong=1,
            runs=1,
        ),
    }


def test_hf4_counts_cross_block_boundaries_and_can_restart_after_unmeasured_gaps():
    for n in (750, 1500, 269250):
        assert (
            watch.coverage_block(hf4(n, n, n - 74, n - 74, 0, 0, 1, n=n), floor=True)[
                "peer_quiet"
            ]
            == n - 74
        )
    exact = hf4(750, 750, 10, 10, 0, 0, 10)
    assert watch.coverage_block(exact, floor=True)["runs"] == 10


def test_peer_subgroups_match_all_possible_selections_of_three_sustained_frames():
    # Enumerate the four disjoint ranges for each frame, including the middle.
    feasible = {
        (tags.count("q"), tags.count("r") + tags.count("s"), tags.count("s"))
        for tags in product("qmrs", repeat=3)
    }
    for counts in product(range(5), repeat=3):
        data = hf4(77, 77, 3, *counts, 1)
        if counts in feasible:
            assert watch.coverage_block(data, floor=True)["sustained"] == 3
        else:
            with pytest.raises(ValueError):
                watch.coverage_block(data, floor=True)


def test_hf4_failures_do_not_print_even_an_earlier_valid_room(capsys):
    block = field(18, FULL)
    invalid = [
        RuntimeError("private_do_not_return"),
        b"".join(mic(room) for room in watch.ROOMS),
        OTHER,
        OTHER + mic(b"living"),
        OTHER + mic(b"other"),
        OTHER + mic(state=6),
        OTHER + field(3, field(1, b"escritorio") + field(9, 2)),
        OTHER + field(3, field(1, b"escritorio") + field(14, 2)),
        OTHER + mic(more=block) + field(2, 2),
        OTHER + mic(more=block) + field(5, 1 << 32),
        OTHER + mic(state=4, more=block),
        OTHER + mic(age=None, more=block),
        OTHER + mic(age=2000, more=block),
        OTHER + mic(more=block + block),
        OTHER + mic(more=block + field(20, b"private_do_not_return")),
        OTHER + mic(more=block + field(19, field(2, 123457))),
        OTHER + mic(more=block) + field(5, 1) * 2,
        OTHER + mic(more=block) + field(6, 0),
    ]
    for data in [
        coverage(),
        coverage() + field(11, b""),
        FULL + field(11, b""),
        FULL + field(12, b""),
        FULL + field(13, 0),
        coverage() + field(12, 1),
        coverage() + encode(12 << 3 | 5) + field(1, 1) * 2,
        coverage(both=9) + field(12, b""),
        coverage(p=700, q=100) + field(12, b""),
        hf4(n=123750),  # The mock microphone has only 123456 captured frames.
        hf4(751),
        hf4(749, 750),
        hf4(75, 74, 1, 0, 0, 0, 1),
        hf4(150, 149, 2, 0, 0, 0, 2),
        hf4(150, 150, 1, 0, 0, 0, 2),
        hf4(100, 100, 1),
        hf4(100, 100, 0, 0, 0, 0, 1),
    ]:
        invalid.append(OTHER + mic(more=field(18, data)))
    for data in [
        field(0, 0),
        field(1, b"private_do_not_return"),
        field(1, 1.0),
        field(1, 0) * 2,
        field(7, 1 << 64),
        field(8, 1),
        bytes([8, 128]),
        bytes([8, 129, 0]),
    ]:
        invalid.append(OTHER + mic(more=field(18, coverage() + field(12, data))))
    for i, payload in enumerate(invalid):
        assert watch.private_coverage(pc_client(payload, "hf4"), floor=True) == 1, i
        assert capsys.readouterr() == ("", ""), i


@pytest.mark.parametrize("n", [0, 749, 751, 270000, 270750, 1 << 64])
def test_reject_invalid_denominator_independent_of_capture_count(n):
    with pytest.raises(ValueError):
        watch.coverage_block(hf4(n=n), floor=True)


def test_no_legacy_projection_or_quiet_survey_can_consume_the_private_floor(capsys):
    payload = OTHER + mic(more=field(18, FULL))
    for starts, version in ((True, "pc2"), (False, "pc1")):
        assert watch.private_coverage(pc_client(payload, version), starts=starts) == 1
    with pytest.raises(ValueError):
        watch.coverage_block(FULL, starts=True, floor=True)
    with pytest.raises(ValueError):
        watch.coverage_snapshot(None, starts=True, floor=True)
    public = b"".join(mic(room) for room in watch.ROOMS)
    assert observe(payload + field(5, 1)) == observe(public + field(5, 1))

    def change(_, rows):
        rows[0][18] = FULL

    survey = qd.Channel(lambda i: qd.snapshot(i, change))
    assert survey.run() == 1 and survey.calls == 1
    assert capsys.readouterr() == ("", "")

"""HF9 uses only synthetic protobufs and a local transport double."""

from itertools import product
import json
import runpy
import sys
from types import SimpleNamespace

import pytest

import test_quiet_levels as qd
from test_private_early_voice import VALID as HF6, hf6
from test_private_floor import EXPECTED, floor
from test_private_peer_voice import COUNTS
from test_watch_audio import SCRIPTS, coverage, field, mic, observe, pc_client, watch


def hf9(soft=b"", *, counts=COUNTS, peer=floor(2, 1, 1), early=floor(4, 3, 2), n=750):
    return hf6(counts + field(10, soft), peer, early, n=n)


NAMES = ("soft_frames", "soft_peer_raised", "soft_peer_strong")
VALID = hf9(floor(582, 210, 111))
OTHER = b"".join(mic(room, more=field(18, VALID)) for room in watch.ROOMS[1:])
ALL = OTHER + mic(more=field(18, VALID))


@pytest.mark.parametrize("extra", [[], ["private-early-voice"], ["1", "1"]])
def test_hf9_cli_is_exclusive_and_reuses_one_local_snapshot(extra, monkeypatch, capsys):
    opened = []

    def connect(target, *, options):
        opened.append(target)
        assert ("grpc.default_authority", "localhost") in options
        return pc_client(ALL, "hf9")("audio")

    monkeypatch.setitem(sys.modules, "grpc", SimpleNamespace(insecure_channel=connect))
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", "private-soft", *extra])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    out = capsys.readouterr()
    if extra:
        assert result.value.code == 2 and not opened and out == ("", "")
        return
    assert result.value.code == 0 and not out.err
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
    )
    expected = {room.decode(): row for room in watch.ROOMS}
    assert out.out == json.dumps(expected, separators=(",", ":")) + "\n"


@pytest.mark.parametrize(
    "args",
    [
        ["private-starts", "private-soft"],
        ["human", "private-soft"],
        ["2", "private-soft"],
        ["private-soft", "1"],
        ["private-floor", "private-soft"],
    ],
)
def test_extra_mode_fails_before_importing_transport(monkeypatch, capsys, args):
    monkeypatch.setitem(sys.modules, "grpc", None)
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", *args])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    assert result.value.code == 2 and capsys.readouterr() == ("", "")


def test_no_transport_for_inconsistent_private_mode(capsys):
    for invalid in (
        {"soft": 1},
        {"soft": True, "early_voice": True},
        {"starts": True, "floor": True},
    ):
        assert (
            watch.private_coverage(lambda _: pytest.fail("transport opened"), **invalid)
            == 1
        )
    assert capsys.readouterr() == ("", "")


def test_hf9_missing_transport_is_silent(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "grpc", None)
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", "private-soft"])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    assert result.value.code == 1 and capsys.readouterr() == ("", "")


def test_hf9_distinguishes_absent_from_measured_zero_and_exact_upper_bound(capsys):
    cases = (None, hf9(), hf9(floor(1)), VALID)
    payload = b"".join(
        mic(room, more=field(18, block) if block else b"")
        for room, block in zip(watch.ROOMS, cases, strict=True)
    )
    assert watch.private_coverage(pc_client(payload, "hf9"), soft=True) == 3
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert not err and result["escritorio"] is None
    assert [
        tuple(result[room.decode()][name] for name in NAMES) for room in watch.ROOMS[1:]
    ] == [(0, 0, 0), (1, 0, 0), (582, 210, 111)]


def test_hf9_accepts_canonical_wire_order_at_both_extremes():
    for n in (750, 269250):
        for low in (0, n):
            counts = floor(n, low, max(0, low - 74), 0, 0, 0, int(low > 0))
            late = len(range(75, low + 1, 25))
            prefix = counts + field(8, floor(late)) + field(9, floor(2 if low else 0))
            data = prefix + field(10, floor(n - low, n - low, n - low))
            row = watch.coverage_block(coverage(n) + field(12, data), soft=True)
            assert tuple(row.pop(key) for key in NAMES) == (n - low,) * 3
            assert row == watch.coverage_block(
                coverage(n) + field(12, prefix), early_voice=True
            )


def test_hf9_soft_frames_are_disjoint_from_low_in_all_small_partitions():
    for paired, low, frames, raised, strong in product(range(5), repeat=5):
        counts = floor(paired, low)
        block = hf9(floor(frames, raised, strong), counts=counts, peer=b"", early=b"")
        if paired and strong <= raised <= frames <= paired - low:
            row = watch.coverage_block(block, soft=True)
            assert tuple(row[name] for name in NAMES) == (frames, raised, strong)
        else:
            with pytest.raises(ValueError):
                watch.coverage_block(block, soft=True)


def test_hf9_rejects_missing_corrupt_or_ambiguous_extensions_without_output(capsys):
    raw = field(10, b"")
    incompatible = [
        HF6,
        coverage() + field(12, COUNTS + raw),
        coverage() + field(12, COUNTS + field(8, floor(2)) + raw),
        coverage() + field(12, COUNTS + field(9, floor(4)) + raw),
        coverage()
        + field(12, COUNTS + field(8, floor(2)) + field(9, floor(4)) + field(10, 0)),
        hf9(counts=COUNTS + raw),
        hf9(counts=COUNTS + field(11, b"")),
        hf9(peer=floor(1)),
        hf9(early=floor(3)),
        hf9(n=751),
        hf9(n=270000),
        hf9(n=123750),
        VALID + field(11, b""),
        VALID + field(12, raw),
    ]
    for soft in [
        floor(583),
        field(1, 1 << 64),
        field(1, 1) * 2,
        field(2, 0) * 2,
        field(3, 0) * 2,
        field(3, 0.0),
        field(4, 0),
        field(1, b"private_do_not_return"),
        bytes((8, 129, 0)),
        bytes((8, 128)),
    ]:
        incompatible.append(hf9(soft))
    invalid = [
        RuntimeError("private_do_not_return"),
        OTHER,
        ALL + mic(),
        b"".join(mic(room) for room in watch.ROOMS),
        OTHER + mic(age=2000, more=field(18, VALID)),
        OTHER + mic(state=1, more=field(18, VALID)),
        *(OTHER + mic(more=field(18, row)) for row in incompatible),
    ]
    for index, payload in enumerate(invalid):
        assert watch.private_coverage(pc_client(payload, "hf9"), soft=True) == 1, index
        assert capsys.readouterr() == ("", ""), index


def test_hf9_orthogonal_to_previous_modes_and_never_public(capsys):
    for mode, flags in [
        ("pc1", {}),
        ("pc2", {"starts": True}),
        ("hf4", {"floor": True}),
        ("hf5", {"peer_voice": True}),
        ("hf6", {"early_voice": True}),
    ]:
        assert watch.private_coverage(pc_client(ALL, mode), **flags) == 1
        if flags:
            with pytest.raises(ValueError):
                watch.coverage_snapshot(None, soft=True, **flags)
    for invalid in (0, 1, None, "true"):
        with pytest.raises(ValueError):
            watch.coverage_block(VALID, soft=invalid)
    ordinary = b"".join(mic(room) for room in watch.ROOMS)
    assert observe(ALL + field(5, 1)) == observe(ordinary + field(5, 1))

    def add_coverage(_, rows):
        rows[0][18] = VALID

    survey = qd.Channel(lambda i: qd.snapshot(i, add_coverage))
    assert survey.run() == 1 and survey.calls == 1
    assert capsys.readouterr() == ("", "")

"""Exercise the reader and protocol. Native execution is reserved for Linux."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import raw_pairs_cross as cross


def test_real_literals_and_wires():
    reader, source = cross._sources()
    literal = cross._literal(
        cross.GRPC.read_bytes(), b"fn valid_raw_pairs(", "validator"
    )
    assert source.endswith(literal.encode())
    assert source.count(b"fn valid_raw_pairs(") == 1
    assert all(f"pub {name}: u64".encode() in source for name in reader["_RAW_PAIRS"])
    assert cross._varint(cross.MAX) == b"\xff" * 9 + b"\x01"
    assert cross._varint(16 << 3) == b"\x80\x01"
    assert cross._varint(0) == b"\0"
    for bad in (-1, cross.MAX + 1):
        with pytest.raises(ValueError, match="u64"):
            cross._varint(bad)


@pytest.mark.parametrize("pin", ["schema", "validator", "reader"])
def test_rejects_changed_code_before_compilation(monkeypatch, pin):
    monkeypatch.setitem(cross.PINS, pin, "0" * 64)
    with pytest.raises(ValueError, match="pin|reader"):
        cross._sources()


def test_empty_is_an_outer_guard():
    reader, _ = cross._sources()
    assert reader["_raw_pair_counts"](b"", 0, 0) == {
        "raw_" + k: 0 for k in reader["_RAW_PAIRS"]
    }
    assert not cross._accepted(reader, (0,) * 18)
    assert cross._accepted(reader, (1,) + (0,) * 17)


@pytest.mark.parametrize("bad", [False, 1, -1])
def test_acceptance_alone_cannot_hide_an_incorrect_dictionary(bad):
    reader, _ = cross._sources()
    real = reader["_raw_pair_counts"]
    reader["_raw_pair_counts"] = lambda *args: {
        **real(*args),
        "raw_during_zero_varying": bad,
    }
    with pytest.raises(ValueError, match="dictionary"):
        cross._accepted(reader, (1,) + (0,) * 17)


def test_complete_input_and_real_reader_with_transport_double(monkeypatch, capsys):
    reader, _ = cross._sources()

    def double(source, payload):
        assert b"fn valid_raw_pairs(" in source
        lines = payload.splitlines()
        assert len(lines) == 37906
        # Only simulate the transport here. The independent test for hard
        # cases uses integer outcomes fixed before evaluating either reader.
        return bytes(
            48 + cross._accepted(reader, tuple(map(int, line.split())))
            for line in lines
        )

    monkeypatch.setattr(cross, "_native", double)
    monkeypatch.setattr(cross.sys, "argv", ["raw_pairs_cross.py"])
    assert cross.main() == 0
    out, err = capsys.readouterr()
    assert not err and len(out.splitlines()) == 1
    report = json.loads(out)
    assert report["unique"] == 37894
    assert (
        report["input"]
        == "b9c054dbe64508451283f6d7f03361832c4c387e38b77dc28d4cd1a62c3d0e56"
    )
    assert (
        report["python"]
        == "2ebacf4c99f9430fda25cb7d924b998c09cacbb4f0c9a2aff476273387ceafe2"
    )
    counts = report["groups"]
    assert counts["frames"]["accepted"] == counts["scaled"]["accepted"] == 512
    assert all(
        counts[k]["accepted"] and counts[k]["rejected"]
        for k in counts
        if k not in ("frames", "scaled", "empty")
    )
    assert sum(v["accepted"] for v in counts.values()) == 21329
    assert sum(v["rejected"] for v in counts.values()) == 16577


def test_edges_are_anchored_and_a_single_difference_is_measured(monkeypatch):
    cases = list(cross._edges())
    reader, source = cross._sources()
    for _, row, expected in cases:
        assert cross._accepted(reader, row) is expected
    # Satisfy the minimum size and mixed outcomes independently of the veto.
    cases.extend(("steady", (n,) + (0,) * 17, True) for n in range(1, 10001))
    bits = bytearray(48 + expected for _, _, expected in cases)
    monkeypatch.setattr(cross, "_native", lambda *_: bytes(bits))
    assert cross._measure(cases, reader, source)["ok"]
    bits[1] ^= 1
    report = cross._measure(cases, reader, source)
    assert report["groups"]["partition"]["differences"] == 1
    assert report["rust"] != report["python"]
    assert not report["ok"]


@pytest.mark.parametrize("bits", [b"", b"11", b"2", b"1\n"])
def test_transport_rejects_missing_extra_or_malformed_bits(monkeypatch, bits):
    monkeypatch.setattr(cross, "_native", lambda *_: bits)
    with pytest.raises(ValueError, match="output"):
        cross._measure([next(cross._edges())], *cross._sources())


@pytest.mark.parametrize("compile_failed", [False, True])
def test_private_workdir_and_cleanup_without_rustc(monkeypatch, compile_failed):
    folders = []

    def run(cmd, **options):
        folder = Path(options["cwd"])
        folders.append(folder)
        assert options["env"]["TMPDIR"] == options["cwd"]
        assert folder.stat().st_mode & 0o777 == 0o700
        assert (folder / "main.rs").read_bytes() == b"source"
        assert options["check"] and options["stderr"] == cross.subprocess.DEVNULL
        if len(folders) == 1:
            assert cmd[0] == "rustc" and "-Coverflow-checks=yes" in cmd
            if compile_failed:
                raise cross.subprocess.CalledProcessError(1, cmd)
            return SimpleNamespace(stdout=b"")
        assert cmd == ["./main"] and options["input"] == b"payload"
        return SimpleNamespace(stdout=b"1")

    monkeypatch.setattr(cross.subprocess, "run", run)
    monkeypatch.setattr(cross.sys, "platform", "linux")
    if compile_failed:
        with pytest.raises(cross.subprocess.CalledProcessError):
            cross._native(b"source", b"payload")
    else:
        assert cross._native(b"source", b"payload") == b"1"
        assert folders[0] == folders[1]
    assert not folders[0].exists()


def test_reader_bytes_are_checked_before_loading(monkeypatch, tmp_path):
    path = tmp_path / "reader.py"
    path.write_bytes(cross.WATCH.read_bytes() + b"\nraise AssertionError\n")
    monkeypatch.setattr(cross, "WATCH", path)
    with pytest.raises(ValueError, match="^reader$"):
        cross._sources()

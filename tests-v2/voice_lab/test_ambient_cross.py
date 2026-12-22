"""AM337. Contract checks on synthetic counters only, without a service."""

from collections import Counter
import json

import pytest

import ambient_cross as cross


@pytest.mark.parametrize("key", ["reader", "schema", "validator"])
def test_all_three_source_pins_are_mandatory(monkeypatch, key):
    monkeypatch.setitem(cross.PINS, key, "0" * 64)
    with pytest.raises(ValueError, match="^pin$"):
        cross._sources()


def test_harness_keeps_exact_rust_functions_and_declared_tag_order(monkeypatch):
    reader, source = cross._sources()
    assert source.count(b"numbers.next().unwrap()") == 25
    assert source.count(b"fn valid_ambient_block(") == 1
    assert source.count(b"fn project_coverage(") == 1
    assert b'project_coverage(block, "am1")' in source
    assert b'project_coverage(extra, "am1") == result' in source
    original = cross.raw.GRPC.read_bytes()
    body = original[
        original.index(b"fn valid_raw_pairs(") : original.index(b"fn millis_u32(")
    ]
    assert source.endswith(body)
    assert cross.raw._sha(body) == cross.PINS["validator"]

    _, generated = cross.mixed._sources()
    reader["_AMBIENT"] = tuple(reversed(reader["_AMBIENT"]))
    monkeypatch.setattr(cross.mixed, "_sources", lambda: (reader, generated))
    with pytest.raises(ValueError, match="^schema$"):
        cross._sources()


def test_entire_python_reader_and_independent_bounds():
    reader, _ = cross._sources()
    rows = list(cross._cases())
    assert len(rows) == len({r for _, r, _ in rows}) == 21059
    counts = Counter()
    for group, row, want in rows:
        assert len(row) == 25 and all(
            type(x) is int and 0 <= x <= cross.raw.MAX for x in row
        )
        assert cross._accepted(reader, row) is want, group
        counts[group, want] += 1
    assert counts["blocks_750", True] == counts["blocks_1500", True] == 1728
    assert (
        counts["near", False]
        == counts["pairs", False]
        == counts["cooldown", False]
        == 3456
    )
    assert counts["interruption", False] == counts["censor", False] == 1728
    assert counts["two_pending", False] == 1728
    assert counts["extra_terminal", False] == 1726
    for group in (
        "short",
        "near_votes",
        "pair_votes",
        "shared",
        "both_near",
        "published",
        "unsent",
    ):
        assert counts[group, True] == 16 and counts[group, False] == 8
    assert counts["aggregate", True] == 12 and counts["aggregate", False] == 24
    assert counts["pc1", True] == 24
    assert counts["pc1_joint", False] == 8
    assert counts["pc1_subset", False] == 24
    assert counts["max", False] == 25 and counts["overflow", False] == 3


def test_coincident_votes_and_a_partial_terminal_do_not_consume_extra_frames():
    reader, _ = cross._sources()
    pc = (750,) + (0,) * 9
    # A 7+3 pair and an interrupted segment. Leave one opening unresolved.
    observed = cross._Ambient(
        unknown=1,
        excluded=1,
        opened=4,
        ongoing=24,
        too_short=2,
        near_minimum=1,
        interrupted=1,
        bridgeable_pairs=1,
    )

    def accepts(**changes):
        return cross._accepted(
            reader, pc + cross._fill(750, observed._replace(**changes))
        )

    assert accepts() and accepts(opened=3)
    assert not accepts(opened=2) and not accepts(opened=5)
    assert not accepts(ongoing=23)
    assert not accepts(near_minimum=2) and accepts(near_minimum=2, ongoing=28)
    assert not accepts(bridgeable_pairs=2, ongoing=40)
    assert not accepts(excluded=0)
    for cost in range(72, 78):
        assert accepts(
            opened=7, too_short=6, near_minimum=4, bridgeable_pairs=3, ongoing=cost
        ) is (cost >= 76)


def test_no_absent_ambient_or_sibling_can_be_decoded_as_am1():
    reader, _ = cross._sources()
    scalar, message = cross.mixed._scalars, cross.mixed._message
    pc = scalar((750, 2, 3, 0, 1, 1, 1))
    am = message(13, scalar((750,)))
    block = reader["coverage_block"]
    counts = block(pc + am, ambient=True)
    assert set(counts) == {"measured_frames", *cross._Ambient._fields}
    assert counts["unknown"] == counts["measured_frames"] == 750
    for wire in (
        pc,
        pc + am + am,
        pc + am + message(11, b""),
        pc + am + message(12, b""),
    ):
        with pytest.raises(ValueError):
            block(wire, ambient=True)
    with pytest.raises(ValueError):
        block(pc + am)


def test_projection_must_preserve_all_and_only_ambient_counts():
    reader, _ = cross._sources()
    row = (750,) + (0,) * 9 + cross._Ambient(unknown=1, excluded=749)
    assert cross._accepted(reader, row)
    with pytest.raises(ValueError, match="^size$"):
        cross._accepted(reader, row[:-1])
    block = reader["coverage_block"]
    for extra in (dict(unknown=True), dict(primary_frames=0), dict(bridgeable_pairs=1)):

        def project(wire, *, ambient):
            return dict(block(wire, ambient=ambient), **extra)

        with pytest.raises(ValueError, match="^projection$"):
            cross._accepted({"coverage_block": project}, row)


@pytest.mark.parametrize("corrupt", ["none", "rust", "shared"])
def test_aggregate_rejects_native_and_even_shared_mistakes(
    monkeypatch, capsys, corrupt
):
    rows = list(cross._cases())
    answers = bytearray(48 + want for _, _, want in rows)
    if corrupt != "none":
        assert rows[0][0] == "blocks_750" and rows[0][2]
        answers[0] = ord("0")
    if corrupt == "shared":
        accepted = cross._accepted
        monkeypatch.setattr(
            cross,
            "_accepted",
            lambda reader, row: row != rows[0][1] and accepted(reader, row),
        )
    # The Linux launcher is the only double on the nominal path.
    monkeypatch.setattr(cross.raw, "_native", lambda *_: bytes(answers))
    monkeypatch.setattr(cross.sys, "argv", ["ambient_cross.py"])
    assert cross.main() == int(corrupt != "none")
    output = capsys.readouterr()
    assert not output.err
    report = json.loads(output.out)
    assert report["ok"] is (corrupt == "none")
    assert report["cases"] == report["unique"] == len(rows)
    assert (
        report["input"]
        == "24aff691ff9864e567e793a542c0a7cf81856f5a6f2c8f0b6d25be6322c30778"
    )
    assert (
        report["oracle"]
        == "cb9fb1b368ee70acefc2e6f67b86abe5a2d0efbcb32d0e6bc8f2a1532145fea2"
    )
    assert (report["rust"] == report["python"]) is (corrupt != "rust")
    assert (report["oracle"] == report["rust"]) is (corrupt == "none")
    assert report["groups"]["blocks_750"]["differences"] == int(corrupt == "rust")
    assert report["groups"]["blocks_750"]["errors"] == int(corrupt == "shared")
    assert set(report) == {
        "cases",
        "unique",
        "input",
        "pins",
        "harness",
        "rust",
        "python",
        "oracle",
        "groups",
        "ok",
    }
    assert all(
        set(c) == {"accepted", "rejected", "errors", "differences"}
        for c in report["groups"].values()
    )


def test_short_native_output_produces_only_constant_error(monkeypatch, capsys):
    monkeypatch.setattr(cross.raw, "_native", lambda *_: b"canary")
    monkeypatch.setattr(cross.sys, "argv", ["ambient_cross.py"])
    assert cross.main() == 2
    assert capsys.readouterr() == ("", "AM337 failed\n")

"""HF20-D. Synthetic counters. The Rust process runs only on Linux."""

import itertools
import json

import pytest

import reset_pairs_cross as cross


@pytest.mark.parametrize(
    ("flags", "mode", "size"),
    [
        ({}, "hf16", 48),
        ({"voice_pairs": True}, "hf18", 72),
        ({"reset_pairs": True}, "hf20", 108),
    ],
)
def test_pinned_schema_builds_only_requested_projection(flags, mode, size):
    _, source = cross.mixed._sources(**flags)
    assert source.count(b"fn project_coverage(") == 1
    assert source.count(b"numbers.next().unwrap()") == size
    assert source.count(b"voice_pairs: Some(") == int(size >= 72)
    assert source.count(b"reset_pairs: Some(") == int(size == 108)
    assert f'project_coverage(block,"{mode}")'.encode() in source
    assert b"assert!(returned == block)" in source


def test_modes_are_exclusive_and_source_substitution_aborts_before_native(monkeypatch):
    with pytest.raises(ValueError, match="mode"):
        cross.mixed._sources(voice_pairs=True, reset_pairs=True)
    with pytest.raises(ValueError, match="mode"):
        cross.mixed._sources(reset_pairs=1)
    for pin in ("reader", "validator", "schema"):
        with monkeypatch.context() as patch:
            patch.setitem(cross.mixed.PINS, pin, "0" * 64)
            with pytest.raises(ValueError, match="pin"):
                cross.mixed._sources(reset_pairs=True)


def test_six_outcomes_per_cell_and_no_credit_from_mixed_or_unknown():
    for band, state in cross.SLOTS:
        for n, expected in ((1, 6), (2, 21)):
            counts = sum(
                len(cross._possible([(band, state, p) for p in peers]))
                for peers in itertools.combinations_with_replacement((0, 1), n)
            )
            assert counts == expected
    assert cross._possible([(3, 1, 1), (2, 3, 1)]) == {cross.EMPTY}


def test_a_known_peer_positive_cannot_move_to_a_sibling_row_or_another_band():
    reader, _ = cross.mixed._sources(reset_pairs=True)
    # Positive early/brief and negative early/sustained. A reset in each
    # gives the same totals even if their peer signs are wrongly swapped.
    prefix = cross._prefix([(0, 1, 1), (0, 2, 0)])
    yes, no = (1, 1, 0, 0), (1, 0, 0, 0)
    for slots, valid in [
        ((1, 2), True),
        ((2, 1), False),
        ((4, 2), False),
        ((1, 8), False),
    ]:
        cells = [(0,) * 4] * 9
        cells[slots[0]], cells[slots[1]] = yes, no
        row = prefix + tuple(itertools.chain.from_iterable(cells))
        assert cross._accepted(reader, row) is valid


def test_reader_must_keep_every_counter_as_an_integer():
    reader, _ = cross.mixed._sources(reset_pairs=True)
    row = cross._prefix([]) + cross.EMPTY
    assert cross._accepted(reader, row)
    with pytest.raises(ValueError, match="width"):
        cross._accepted(reader, row[:-1])
    decode = reader["coverage_block"]
    for key, value in (
        ("pair_mixed_known", 1),
        ("reset_early_quiet_both", False),
        ("reset_mixed_quiet_active", 0),
    ):

        def changed(*args, **kwargs):
            return {**decode(*args, **kwargs), key: value}

        reader["coverage_block"] = changed
        with pytest.raises(ValueError, match="projection"):
            cross._accepted(reader, row)


def test_full_reader_against_oracle_with_transport_double(monkeypatch, capsys):
    cases = list(cross._cases())
    verdicts = bytes(48 + expected for _, _, expected in cases)

    def native(source, payload):
        assert b"fn valid_reset_cell(" in source
        assert len(payload.splitlines()) == len(cases)
        return verdicts

    monkeypatch.setattr(cross.raw, "_native", native)
    monkeypatch.setattr(cross.sys, "argv", ["reset_pairs_cross.py"])
    assert cross.main() == 0
    out, err = capsys.readouterr()
    assert not err and len(out.splitlines()) == 1
    report = json.loads(out)
    assert report["pins"] == cross.mixed.PINS
    assert report["cases"] == report["unique"] == 27970
    assert (
        report["input"]
        == "dc13f05397b727c1c1c1e4b164c14a9f12e3e6dc7544cbfbba79183dea0b5b56"
    )
    assert (
        report["oracle"]
        == "40fd848f602cf1c76a6661879f4515c29ff22802ec8350292238f34158e83293"
    )
    assert report["ok"] and report["python"] == report["oracle"] == report["rust"]
    groups = report["groups"]
    assert sum(g["accepted"] for g in groups.values()) == 2410
    for b, s in itertools.product(cross.BANDS, cross.STATES):
        assert groups[f"{b}_{s}"] == dict(
            accepted=27, rejected=903, differences=0, errors=0
        )
    for name in ("mixed", "unknown", "same_band", "cross_band", "grant"):
        assert groups[name]["accepted"] and groups[name]["rejected"]
    assert groups["overflow"]["rejected"] == 108
    assert groups["inherited"]["rejected"] == 72


@pytest.mark.parametrize("both_wrong", [False, True])
def test_even_consensus_on_one_bad_row_fails_with_a_full_denominator(
    monkeypatch, capsys, both_wrong
):
    cases = list(itertools.islice(cross._cases(), 10_001))
    verdicts = {row: valid for _, row, valid in cases}
    assert len(verdicts) == len(cases)
    _, wrong, was_allowed = cases[1]
    assert not was_allowed
    bits = bytes(48 + (valid or row == wrong) for row, valid in verdicts.items())
    monkeypatch.setattr(cross, "_cases", lambda: cases)
    monkeypatch.setattr(cross.raw, "_native", lambda *_: bits)
    monkeypatch.setattr(
        cross,
        "_accepted",
        lambda _, row: verdicts[row] or (row == wrong and both_wrong),
    )
    monkeypatch.setattr(cross.sys, "argv", ["reset_pairs_cross.py"])
    assert cross.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"] and report["rust"] != report["oracle"]
    counts = report["groups"]["early_quiet"]
    assert counts["differences"] == int(not both_wrong)
    assert counts["errors"] == int(both_wrong)

"""HF16-D. Synthetic aggregate limits, no microphone or service."""

from collections import Counter
import pytest
import mixed_voice_cross as cross


@pytest.mark.parametrize("key", ["reader", "validator", "schema"])
def test_requires_exact_sources(key, monkeypatch):
    monkeypatch.setitem(cross.PINS, key, "0" * 64)
    with pytest.raises(ValueError, match="pin"):
        cross._sources()


def test_budget_counts_sticky_missing_evaluations_and_strict_outcomes():
    reader, source = cross._sources()
    assert source.count(b"fn project_coverage(") == 1
    assert source.count(b"numbers.next().unwrap()") == cross.SIZE
    cases = list(cross._cases())
    tally = Counter()
    for name, row, expected in cases:
        result = cross._accepted(reader, row)
        if expected is not None:
            assert result is expected
        tally[name, result] += 1
    assert len(cases) == 18342
    assert tally == {
        ("budget", True): 6860,
        ("budget", False): 2704,
        ("one_change", True): 370,
        ("one_change", False): 3000,
        ("assessed", False): 2704,
        ("positive", False): 2704,
    }
    with pytest.raises(ValueError, match="size"):
        cross._accepted(reader, cases[0][1][:-1])


def test_disjoint_detector_frames_can_still_belong_to_one_episode():
    reader, _ = cross._sources()
    base = cross._row(1, 24, 1)
    assert base[3] == 0 and base[6] == 1 and base[9] == 1
    assert cross._accepted(reader, base)
    # A fourth joint episode cannot be funded by either detector.
    assert not cross._accepted(reader, base[:6] + (3,) + base[7:])


def test_cross_changes_are_visible(monkeypatch):
    reader, source = cross._sources()
    select = list(cross._cases())[:3]
    answers = bytes(48 + cross._accepted(reader, r) for _, r, _ in select)
    monkeypatch.setattr(
        cross.raw, "_native", lambda *_: bytes([answers[0] ^ 1]) + answers[1:]
    )
    r = cross.raw._measure(
        select, reader, source, accept=cross._accepted, pins=cross.PINS
    )
    assert r["pins"] == cross.PINS
    assert r["python"] != r["rust"] and not r["ok"]
    assert r["groups"]["budget"]["differences"] == 1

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


@pytest.mark.parametrize(
    ("path", "before", "after"),
    [
        ("GRPC", b"counts.ambient = None;", b""),
        ("GRPC", b"a.censored < a.unknown", b"a.censored <= a.unknown"),
        (
            "PROTO",
            b"PrivateAmbientCoverage ambient = 13;",
            b"PrivateAmbientCoverage ambient = 14;",
        ),
        ("PROTO", b"uint64 cooldown_voice = 4;", b"uint64 cooldown_voice = 3;"),
    ],
)
def test_extension_substitution_cannot_change_the_native_contract(
    monkeypatch, tmp_path, path, before, after
):
    original = getattr(cross.raw, path).read_bytes()
    assert original.count(before) == 1
    changed = tmp_path / path
    changed.write_bytes(original.replace(before, after))
    monkeypatch.setattr(cross.raw, path, changed)
    # HF12 extracts just its own unchanged validator and message.
    cross.raw._sources()
    for flags in ({}, {"voice_pairs": True}, {"reset_pairs": True}):
        with pytest.raises(ValueError, match="^pin$"):
            cross._sources(**flags)


@pytest.mark.parametrize(
    ("mode", "flag", "width"),
    [
        ("hf12", "raw_pairs", 18),
        ("hf16", "mixed_voice", 48),
        ("hf18", "voice_pairs", 72),
        ("hf20", "reset_pairs", 108),
    ],
)
def test_ambient_has_no_column_and_cannot_ride_a_floor_projection(mode, flag, width):
    if mode == "hf12":
        reader, source = cross.raw._sources()
        assert b"[u64; 18]" in source and b"PrivateAmbientCoverage" not in source
    else:
        cfg = {} if mode == "hf16" else {flag: True}
        reader, source = cross._sources(**cfg)
        assert source.count(b"numbers.next().unwrap()") == width
        assert source.count(b"ambient: None") == 1
        assert b"pub ambient: Option<PrivateAmbientCoverage>" in source
        assert b'assert!(project_coverage(extra,"hf12") == raw)' in source
        assert (
            f'assert!(project_coverage(extra,"{mode}") == projected)'.encode() in source
        )

    # The nested HF16 field 13 is required there. Outer field 13 belongs
    # only to AM1, even when its seven-way partition is independently valid.
    message = cross._message
    top = cross._scalars((750,))
    floor = cross._scalars((1,))
    floor += b"".join(message(i, b"") for i in range(8, 13 if mode == "hf12" else 14))
    if mode in ("hf18", "hf20"):
        floor += message(14, b"".join(message(i, b"") for i in range(1, 5)))
    if mode == "hf20":
        cells = b"".join(message(i, b"") for i in range(1, 4))
        floor += message(15, b"".join(message(i, cells) for i in range(1, 4)))
    decode = reader["coverage_block"]
    body = top + message(12, floor)
    result = decode(body, **{flag: True})
    good = cross._scalars((1, 749))
    ambient = decode(top + message(13, good), ambient=True)
    assert ambient["excluded"] == 749
    assert not (result.keys() & ambient.keys()) - {"measured_frames"}
    for extra in (good, b""):
        with pytest.raises(ValueError):
            decode(body + message(13, extra), **{flag: True})
    with pytest.raises(ValueError):
        decode(body + message(13, good), ambient=True)

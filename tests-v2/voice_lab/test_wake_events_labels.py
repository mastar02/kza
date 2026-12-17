"""WN12-L. Compare every label with the WN8 agenda using scripts instead of PCM."""

from collections import Counter
from dataclasses import replace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_events_labels as labels


def _expected(e):
    # Independent of the labeler's test for the position of the spoken object.
    k = (e.group + e.group // 12 + 2 * e.voice) % 3
    d = {"on": 4, "off": 5}[e.direction]
    return {
        "on": (1, 4, 8),
        "on_polite": (1, 4, 8),
        "off": (1, 5, 8),
        "off_polite": (1, 5, 8),
        "payment": (1, 6, 8),
        "past": (1, 10, 8),
        "state": (1, 8, 11) if k == 1 else (1, 11, 8),
        "rival": (2, d, 8),
        "quote": (3, 1, d, 8),
        "negative": (1, 7, d, 8),
        "retract": (1, d, 8, 9),
        "continuation": (1, d, 8, 12),
    }[e.role]


def test_all_positions_match_wn8_without_audio(monkeypatch):
    assert labels.TOKENS == (
        "blank",
        "name",
        "rival",
        "lead",
        "on",
        "off",
        "payment",
        "neg",
        "tail",
        "retract",
        "past",
        "state",
        "continuation",
    )
    train, held = labels.build()
    assert type(train) is type(held) is list
    assert (len(train), len(held)) == (7344, 540)
    assert sha(encode([train, held])) == labels.SEQUENCES
    first = sorted(labels.wla._grid()[0], key=lambda e: e.key)
    first.extend(labels.pairs.grid()[0])
    new = labels.extra.grid()[0]
    monkeypatch.setattr(labels.complete.old.noise, "apply", lambda e, i: e)
    agenda = labels.complete._entries(((e, e) for e in first), ((e, e) for e in new))
    totals, classes = Counter(), Counter()
    streams = dict(train=iter(train), held=iter(held))
    for source, _, part, _, truth, e in agenda:
        actual = next(streams[part])
        assert type(actual) is tuple
        assert all(type(t) is int and 0 < t < 13 for t in actual)
        assert actual == (_expected(e) if source == "wn5x" else labels.ctc.labels(e))
        assert truth == {(1, 4, 8): "on", (1, 5, 8): "off"}.get(actual, "reject")
        totals[part, source] += 1
        classes[part, truth] += 1
    assert not any(list(stream) for stream in streams.values())
    assert totals == {
        ("train", "wn2"): 2916,
        ("held", "wn2"): 324,
        ("train", "wn4a"): 2916,
        ("train", "wn5x"): 1512,
        ("held", "wn5x"): 216,
    }
    assert classes == {
        ("train", "on"): 900,
        ("train", "off"): 900,
        ("train", "reject"): 5544,
        ("held", "on"): 72,
        ("held", "off"): 72,
        ("held", "reject"): 396,
    }


@pytest.fixture(scope="module")
def grids():
    return labels.wla._grid(), labels.pairs.grid(), labels.extra.grid()


@pytest.fixture
def sources(grids, monkeypatch):
    # Return the pinned lexical fixtures directly so a forged return value
    # exercises WN12 rather than a check inside the earlier generators.
    copy = list(grids)
    monkeypatch.setattr(labels.wla, "_grid", lambda: copy[0])
    monkeypatch.setattr(labels.pairs, "grid", lambda: copy[1])
    monkeypatch.setattr(labels.extra, "grid", lambda: copy[2])
    return copy


@pytest.mark.parametrize("i", [0, 1, 2])
def test_even_equal_labels_cannot_trade_source_positions(sources, i):
    rows, meta = sources[i]
    assert rows[0].line == rows[1].line and rows[0].key != rows[1].key
    sources[i] = (rows[1], rows[0], *rows[2:]), meta
    with pytest.raises(Invalid, match="wn12_sources"):
        labels.build()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("metadata", "sources"),
        ("words", "sources"),
        ("direction", "sources"),
        ("collision", "duplicate"),
        ("missing", "size"),
    ],
)
def test_forged_inventory(sources, change, reason):
    rows, meta = sources[2]
    if change == "metadata":
        meta = dict(meta, texts=0)
    elif change == "missing":
        rows = rows[:-1]
    elif change == "collision":
        rows = (*rows[:-1], sources[1][0][0])
    else:
        line = rows[0].line
        altered = (
            replace(line, text=line.text + "!")
            if change == "words"
            else replace(line, direction="off")
        )
        rows = (replace(rows[0], line=altered), *rows[1:])
    sources[2] = rows, meta
    with pytest.raises(Invalid, match="wn12_" + reason):
        labels.build()


@pytest.mark.parametrize(
    ("role", "substitute", "reason"),
    [
        ("on", (1, 5, 8), "label"),
        ("rival", (1, 4, 8), "label"),
        ("retract_off", (1, 5, 8), "label"),
        ("retract_on", (1, 4, 8, 12), "sequences"),
        ("payment", (1, 0, 8), "symbols"),
        ("payment", (1, 13, 8), "symbols"),
        ("payment", (True, 6, 8), "symbols"),
    ],
)
def test_changed_wn2_targets(sources, monkeypatch, role, substitute, reason):
    original = labels.ctc.labels
    monkeypatch.setattr(
        labels.ctc,
        "labels",
        lambda e: substitute if e.line.role == role else original(e),
    )
    with pytest.raises(Invalid, match="wn12_" + reason):
        labels.build()


@pytest.mark.parametrize(
    "hold,reason", [((1, 9), "partition"), ((2, 9, 17), "sequences")]
)
def test_held_movement_is_detected_even_at_constant_size(
    sources, monkeypatch, hold, reason
):
    monkeypatch.setattr(labels.complete, "HOLD", hold)
    with pytest.raises(Invalid, match="wn12_" + reason):
        labels.build()


def test_wn5_truncated_continuation_collides_with_command(sources, monkeypatch):
    original = labels._extra

    def drop_suffix(e, destinations):
        ids = original(e, destinations)
        return ids[:-1] if e.role == "continuation" else ids

    monkeypatch.setattr(labels, "_extra", drop_suffix)
    with pytest.raises(Invalid, match="wn12_label"):
        labels.build()


@pytest.mark.parametrize(
    ("role", "changes", "reason"),
    [
        ("on_polite", dict(direction="off"), "direction"),
        ("off", dict(role="unknown"), "role"),
        ("past", dict(direction="unknown"), "role"),
        ("state", dict(text="Nexa, ¿está prendida?"), "question"),
        (
            "state",
            dict(
                text="Nexa, ¿la luz del entrepiso está prendida la luz del entrepiso?"
            ),
            "question",
        ),
    ],
)
def test_wn5_requires_one_direction_and_unambiguous_word_order(
    grids, role, changes, reason
):
    e = next(e for e in grids[2][0] if e.role == role)
    malformed = replace(e, line=replace(e.line, **changes))
    with pytest.raises(Invalid, match="wn12_" + reason):
        labels._extra(malformed, labels.extra._table()[0])

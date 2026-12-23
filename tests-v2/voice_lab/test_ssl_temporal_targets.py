"""KS841. Synthetic WN3 templates and integer sample clocks, without models."""

from dataclasses import replace

import numpy as np
import pytest

from experiment import Invalid
import segmental_name
from ssl_temporal_targets import make
import wake_sequence_decode as dec


def _spans(example, start=4040, end=6600):
    first, *tail = dec.labels(example)
    return [[first, start, end]] + [
        [symbol, end + i * 640, end + (i + 1) * 640] for i, symbol in enumerate(tail)
    ]


@pytest.fixture(scope="module")
def training():
    raw = b"\x01\x00" * (21 * 1280)
    return [
        (e, raw, _spans(e))
        for e in segmental_name._catalog()
        if e.line.group not in segmental_name.HOLD
    ]


def test_all_templates_global_classes_and_local_quarters(training):
    # Frame 3 puts centers exactly at both ends and all internal boundaries.
    # Moving f earlier by one shifts targets right by four steps, even at f=0.
    firsts = [i % 7 for i in range(2916)]
    classes, parts = make(training, firsts)
    assert classes.shape == (2916,) and parts.shape == (2916, 63)
    for result in (classes, parts):
        assert result.dtype == np.int64 and not result.flags.writeable
        with pytest.raises(ValueError):
            result.setflags(write=True)
    assert np.bincount(classes).tolist() == [1944, 48, 48, 60, 54, 54, 60, 324, 324]
    rivals = {"Alexa": 1, "Nexo": 2, "Neza": 3, "Nexus": 4, "Mexa": 5, "Nela": 6}
    for i, (example, _, spans) in enumerate(training):
        role = example.line.role
        expected = [0] * 63
        if role == "quote":
            assert dec.TOKENS[spans[1][0]] == "name"
            label = 8
        elif role == "bare":
            label = 7
        else:
            label = rivals[example.line.text.split(",")[0]] if role == "rival" else 0
            start = 24 - 4 * firsts[i]
            expected[start : start + 8] = (
                [5, 5, 6, 6, 7, 7, 8, 8] if label else [1, 1, 2, 2, 3, 3, 4, 4]
            )
        assert classes[i] == label and parts[i].tolist() == expected
        assert spans == _spans(example)
    assert firsts == [i % 7 for i in range(2916)]


@pytest.mark.parametrize(
    "first,start,end,offset,phases",
    [
        (3, 4040, 5020, 12, [1, 2, 3, 4]),
        (3, 4040, 5320, 12, [1, 2, 3, 4]),
        (3, 4040, 5321, 12, [1, 1, 2, 3, 4]),
        (3, 4041, 6601, 13, [1, 1, 2, 2, 3, 3, 4, 4]),
        (6, 3840, 6400, 0, [1, 1, 2, 2, 3, 3, 4, 4]),
        (0, 15240, 16520, 59, [1, 2, 3, 4]),
    ],
)
def test_boundaries_padding_and_last_center(
    training, first, start, end, offset, phases
):
    rows = training.copy()
    i = next(i for i, (e, _, _) in enumerate(rows) if e.line.role == "negative")
    e, raw, _ = rows[i]
    rows[i] = (e, raw, _spans(e, start, end))
    firsts = [3] * len(rows)
    firsts[i] = first
    classes, parts = make(rows, firsts)
    assert classes[i] == 0
    assert parts[i].tolist() == [0] * offset + phases + [0] * (
        63 - offset - len(phases)
    )


@pytest.mark.parametrize("role", ["off", "rival"])
@pytest.mark.parametrize(
    "first,start,end",
    [
        (3, 4040, 5000),  # three centers only
        (3, 4000, 4820),  # phases 1, 2, 4 only
        (7, 4040, 6600),  # four centers but only phases 3, 4
        (0, 15241, 16521),  # final phase follows the last center
    ],
)
def test_all_four_distinct_parts_required(training, role, first, start, end):
    i = next(i for i, (e, _, _) in enumerate(training) if e.line.role == role)
    e, raw, _ = training[i]
    rows = training.copy()
    rows[i] = (e, raw, _spans(e, start, end))
    firsts = [3] * len(rows)
    firsts[i] = first
    with pytest.raises(Invalid, match="ks841_parts"):
        make(rows, firsts)


def test_complete_window_even_when_training_ends_in_partial_frame(training):
    e, raw, spans = training[0]
    firsts = [3] * len(training)
    for delta in (0, 2):
        rows = [(e, raw[: 16 * 2560 + delta], spans), *training[1:]]
        assert make(rows, firsts)[1][0, 12] == 1
    with pytest.raises(Invalid, match="ks841_window"):
        make([(e, raw[: 16 * 2560 - 2], spans), *training[1:]], firsts)


def test_bad_population_clock_and_pcm_are_closed(training):
    firsts = [3] * len(training)
    for rows, clocks in (
        (tuple(training), firsts),
        (training, tuple(firsts)),
        (training[:-1], firsts[:-1]),
        (training, firsts + [3]),
    ):
        with pytest.raises(Invalid, match="ks841_population"):
            make(rows, clocks)
    for bad in (True, None, -1, 3.0, np.int64(3), 9, 10**30):
        with pytest.raises(Invalid, match="ks841_window"):
            make(training, [bad, *firsts[1:]])
    e, raw, spans = training[0]
    for bad in (bytearray(raw), raw[:-1], b"", bytes(224002)):
        with pytest.raises(Invalid, match="ks841_pcm"):
            make([(e, bad, spans), *training[1:]], firsts)
    with pytest.raises(Invalid, match="ks841_row"):
        make([(e, raw), *training[1:]], firsts)


def test_mismatched_symbols_and_invalid_intervals_even_after_quote(training):
    e, raw, spans = next(row for row in training if row[0].line.role == "quote")
    firsts = [3] * len(training)
    rows = training.copy()
    i = rows.index((e, raw, spans))
    for index, column, bad in (
        (0, 0, 1),  # name instead of lead
        (1, 0, True),  # True compares equal to name
        (0, 1, 3839),
        (0, 1, 4040.0),
        (0, 2, 4040),
        (1, 1, 6599),  # overlap
        (-1, 0, 2),
        (-1, 2, len(raw) // 2 - 3839),
    ):
        damaged = [part.copy() for part in spans]
        damaged[index][column] = bad
        rows[i] = (e, raw, damaged)
        with pytest.raises(Invalid, match="wn3a_span"):
            make(rows, firsts)
    rows[i] = (e, raw, spans[:-1])
    with pytest.raises(Invalid, match="ks841_alignment"):
        make(rows, firsts)
    rogue = replace(e.line, text=e.line.text.replace("Nexa", "Nexo"))
    rows[i] = (replace(e, line=rogue), raw, spans)
    with pytest.raises(Invalid, match="wn2_lead"):
        make(rows, firsts)

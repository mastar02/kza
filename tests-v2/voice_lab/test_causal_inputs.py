"""Offline binding and origin tests for FT56-V."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import causal_inputs as v
from experiment import Invalid
from hybrid_run import sha
from test_initial_coverage import _inventory

F = v.voice.FRAME


@pytest.fixture(scope="module")
def inv():
    return _inventory([40])


def scores(inv):
    result = []
    for i, slot in enumerate(inv.slots):
        if slot[3] is None:
            result.append(None)
            continue
        hits = {8, 9, 17, 18} if i % 240 == 40 else {65, 66}
        result.append([float(j in hits) for j in range(68)])
    return result


def test_same_inputs_and_incomplete_tail_are_not_an_order(inv):
    pcm, columns = v.views(inv, scores(inv))
    assert set(columns) == {name + s for name in v.VIEWS for s in ("", "_160")}
    for name, column in columns.items():
        assert len(column) == 480 and column[90] is column[330] is None
        assert column[:240] == column[240:]
        for i, parts in enumerate(column):
            if parts is None:
                continue
            wave = inv.slots[i][3]
            for part in parts:
                expected = wave[part["start"] : part["end"]]
                if name.endswith("_160"):
                    expected = np.pad(expected, (2560, 0))
                assert sha(expected) == part["key"]
                assert not pcm[part["key"]].flags.writeable
                assert pcm[part["key"]].tobytes() == expected.tobytes()
    assert columns["native"][2] == []
    assert len(columns["native"][40]) == 2 and not columns["native"][40][0]["closed"]
    assert len(columns["short"][40]) == 2
    assert len(columns["pause"][40]) == 1
    clip = columns["pause"][40][0]
    assert clip["closed"] and clip["start"] == 2 * F and clip["end"] == 23 * F
    assert not columns["pause"][2][0]["closed"]
    assert columns["pause"][2][0]["end"] == 68 * F


@pytest.mark.parametrize(
    "bad", ("schedule", "missing", "fabricated", "nan", "width", "type", "mirror")
)
def test_invalid_scores_cannot_rebind_waves(inv, bad):
    s = scores(inv)
    if bad == "schedule":
        s.pop()
    if bad == "missing":
        s[12] = None
    if bad == "fabricated":
        s[90] = [0.1] * 68
    if bad == "nan":
        s[1][3] = float("nan")
    if bad == "width":
        s[0].pop()
    if bad == "type":
        s[0][0] = True
    if bad == "mirror":
        s[240][4] = 0.01
    with pytest.raises(Invalid):
        v.views(inv, s)


def test_reverse_is_a_new_pass_and_cannot_replace_first(inv):
    waves = [inv.slots[i] for i in (0, 90, 2)]
    with patch.object(v.voice, "Reader") as reader:
        read = reader.return_value.peaks
        read.side_effect = [(0.1,), (0.2,), (0.2,), (0.1,)]
        assert v._measure(Path("/fake"), waves) == [[0.1], None, [0.2]]
        assert [
            call.args[0] is waves[i][3]
            for call, i in zip(read.call_args_list, (0, 2, 2, 0), strict=True)
        ] == [True] * 4
        read.side_effect = [(0.1,), (0.2,), (0.1,)]
        with pytest.raises(Invalid, match="nondeterministic"):
            v._measure(Path("/fake"), waves)


def test_seal_rejects_a_changed_column_and_never_reads_a_real_source(inv, tmp_path):
    with (
        patch.object(v, "_load", return_value=inv),
        patch.object(v, "_measure", return_value=scores(inv)) as measure,
        patch.object(v, "_source", return_value={}),
    ):
        pin, _, a, c = v.load(tmp_path, None)
        _, _, b, d = v.load(tmp_path, pin)
        assert list(a) == list(b) and c == d
        assert measure.call_count == 1
        with pytest.raises(Invalid):
            v.load(tmp_path, None)
        p = tmp_path / v.FOLDER / "columns.json"
        p.write_bytes(p.read_bytes() + b" ")
        with pytest.raises(Invalid):
            v.load(tmp_path, pin)
        assert measure.call_count == 1

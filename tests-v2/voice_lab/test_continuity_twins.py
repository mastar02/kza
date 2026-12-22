"""Prove timing, the S16 twin intervention and the shape of raw model records."""

from types import SimpleNamespace
from copy import deepcopy

import numpy as np
import pytest
from experiment import Invalid
import continuity_twins as c

F = c.FRAME


def _voices():
    for i, (name, expected) in enumerate(c.f.CLIPS.items()):
        x = np.zeros(128 * F, dtype="<i2")
        x[30 * F : 30 * F + 19] = [-32768, 32767, -1, 0, 1, i + 2] + [5] * 13
        row = dict(
            id=name,
            expected=expected,
            samples=len(x),
            onset=30 * F + 17,
            end=len(x) - 66 * F,
        )
        yield c.f.Voice(row, x)


def test_size_markers_join_and_grid():
    voices = list(_voices())
    cases = c.validate(voices)
    assert len(cases) == 104
    assert sum(k[3] is None for k in cases) == 24
    for (level, hz, t, name, gap), pcm in cases.items():
        assert not pcm.flags.writeable
        s16 = (pcm * 32768).astype("<i2").reshape(-1, F)
        k = 160 if name is None else 76 + gap
        other = 8 if level == 22 else int(np.flatnonzero(s16[0] == 0)[0])
        assert s16[0, 0] == 1 and s16[0, other] == 0
        assert np.array_equal(s16[:k:2], np.tile(s16[0], (k // 2, 1)))
        assert np.array_equal(s16[1:k:2], np.tile(s16[1], (k // 2, 1)))
        assert (np.count_nonzero(s16[0] != s16[1]) == 2) == (t == "moving")
        if t == "moving":
            assert (s16[1, 0], s16[1, other]) == (0, 1)
        if name is None:
            assert len(s16) == 160 and gap is None
        else:
            original = next(v.samples for v in voices if v.row["id"] == name)
            assert hz == 1000 and level in (22, 64) and gap in (0, 26)
            assert s16[k:].tobytes() == original[30 * F :].tobytes()


@pytest.mark.parametrize(
    "field,value",
    [("onset", 31 * F), ("end", 62 * F + 1), ("samples", 0), ("expected", "bad")],
)
def test_source_chronology(field, value):
    voices = list(_voices())
    voices[-1].row[field] = value
    with pytest.raises(Invalid):
        c.validate(voices)


def test_bank_frozen(monkeypatch):
    monkeypatch.setattr(c, "BANK", "0" * 64)
    with pytest.raises(Invalid, match="bank"):
        c._tones()


def _workers(monkeypatch, corrupt=False):
    calls = []

    def vad(_, pcm):
        calls.append(("vad", len(pcm) // F))
        return np.full(len(pcm) // F, 0.125, dtype="<f4").view("<u4")

    def scan(pcm, lane, heads):
        n = len(pcm) // F
        calls.append(("mel", n))
        x = np.pad(c.q.t.native(pcm), (480, 0))
        if corrupt:
            x[0] = np.float32(-0.0)
        for start in range(0, len(pcm), F):
            lane.mel.run([], {"input": x[None, start : start + 480 + F]})
        return {k: [None] * w + [0.5] * (n - w) for k, w in c.COUNTS.items()}

    monkeypatch.setattr(c.q.t.vad, "silero", vad)
    monkeypatch.setattr(c.q.t.q.qf, "scan", scan)
    return calls, (
        None,
        SimpleNamespace(mel=SimpleNamespace(run=lambda *_: None)),
        {k: SimpleNamespace(window=w + 1) for k, w in c.COUNTS.items()},
    )


def test_last_short_session_still_runs_vad_and_preserves_absent_scores(monkeypatch):
    x = next(iter(c.waves(list(_voices()))))
    calls, models = _workers(monkeypatch)
    (row,), raw = c.measure(dict([x]), False, workers=models)
    assert calls == [
        ("vad", 160),
        ("mel", 160),
        ("vad", 75),
        ("mel", 75),
        ("vad", 75),
        ("mel", 75),
        ("vad", 8),
    ]
    for head, delay in (("vad", 0), ("primary", 15), ("probe", 11)):
        score = 0.125 if head == "vad" else 0.5
        assert row["keep"][head] == [None] * delay + [score] * (160 - delay)
        assert row["reset"][head] == (
            [None] * delay + [score] * (75 - delay) + [None]
        ) * 2 + ([None] * 8 if delay else [score] * 8)
    assert raw[0]["reset"][-1]["primary"] == raw[0]["reset"][-1]["probe"] == ""
    assert c.measure(dict([x]), False, saved=raw) == ([row], raw)


def test_signed_zero_matters(monkeypatch):
    case = next(iter(c.waves(list(_voices()))))
    _, models = _workers(monkeypatch, True)
    with pytest.raises(Invalid, match="mel_alignment"):
        c.measure(dict([case]), False, workers=models)


def test_voice_kept_across_second_boundary_and_replay_is_bound(monkeypatch):
    matrix = dict(list(c.waves(list(_voices())))[:3])
    _, models = _workers(monkeypatch)
    cells, rows = c.measure(matrix, False, workers=models)
    assert c.measure(matrix, True, workers=models) == (cells, rows[::-1])
    assert c.measure(matrix, True, saved=rows[::-1]) == (cells, rows[::-1])
    assert {row["gap"] for row in cells[1:]} == {0, 26}
    for row in cells[1:]:
        assert row["reset"]["vad"].count(None) == 1
        assert row["reset"]["vad"][75] is None
        assert row["reset"]["primary"][151] == 0.5
    for field, value in (("extra", 0), ("gap", False), ("pcm", "1" * 64), ("hz", 1001)):
        bad = deepcopy(rows)
        bad[1][field] = value
        with pytest.raises(Invalid, match="match"):
            c.measure(matrix, False, saved=bad)
    with pytest.raises(Invalid):
        c.measure(matrix, True, saved=rows)
    with pytest.raises(Invalid):
        c.measure(matrix, False, saved=rows, workers=models)


@pytest.mark.parametrize(
    "blob",
    ["", "0000803f" * 2, "0000 000", "0000803F", "0000a07f", "000080bf", "0100803f", 1],
)
def test_reject_noncanonical_or_nonprobability(blob):
    with pytest.raises(Invalid):
        c._unpack(blob, 1)

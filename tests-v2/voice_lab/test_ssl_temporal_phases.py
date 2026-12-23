"""KS846. Differential replay over synthetic WN3 templates and a fake Silero."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import segmental_name as wn3
import ssl_temporal_phases as audit
import ssl_temporal_targets as targets


def _wave(first, frames=22):
    # Extra sample exercises KS818's training-only partial final frame.
    pcm = np.zeros(frames * 1280 + 1, dtype="<i2")
    if first is not None:
        pcm[first * 1280] = 32767
    return pcm.tobytes()


class _Silero:
    def __init__(self):
        self.starts = 0

    def run(self, names, feeds):
        state = feeds["state"]
        if state[0, 0, 0] == 0:
            self.starts += 1
        hit = np.any(feeds["input"][0, -512:] > 0)
        return np.array([[hit]], np.float32), state + 1


def _row(e, wave, start, end):
    first, *rest = wn3.dec.labels(e)
    spans = [[first, start, end]]
    for token in rest:
        spans.append([token, end, end + 640])
        end += 640
    return e, wave, spans


@pytest.fixture(scope="module")
def sample():
    # Reuse pulses in the authenticated-bank double. Each real KS818 call
    # still has to find the edge from cold, with the correct padding.
    waves = {first: _wave(first) for first in (0, 3, 7)}
    special = {
        "on": [(7, 5119, 7680)],  # clipped by one sample, all quarters observed
        "rival": [(0, 14000, 16641)],  # first rival, clipped on the right
        "bare": [(7, 3840, 5120), (7, 3840, 5121), (7, 5120, 7680)],
        "quote": [(0, 16640, 17300), (0, 16639, 17300), (0, 13000, 16640)],
    }
    rows, firsts = [], []
    for e in wn3._catalog():
        if e.line.group in wn3.HOLD:
            continue
        choices = special.get(e.line.role)
        first, start, end = choices.pop(0) if choices else (3, 4040, 6601)
        firsts.append(first)
        rows.append(_row(e, waves[first], start, end))
    classes, parts = targets.make(rows, firsts)
    exposures = {pin for raw in waves.values() for pin in wn3.dec.pairs._hashes(raw)}
    exposures.add(sha(b"reserved synthetic exposure"))
    fit = dict(
        exposures=sha(encode(sorted(exposures))),
        labels=dict(
            classes=sha(classes.astype("<i8").tobytes()),
            parts=sha(parts.astype("<i8").tobytes()),
        ),
    )
    return rows, exposures, fit, classes, parts


@pytest.fixture
def study(sample, monkeypatch, tmp_path):
    rows, exposures, fit, classes, parts = sample
    reader = _Silero()
    data = SimpleNamespace(
        root=tmp_path,
        vad=reader,
        rows=rows.copy(),
        exposures=exposures.copy(),
        fit=deepcopy(fit),
        classes=classes,
        parts=parts,
    )

    def learn(root):
        assert root == tmp_path
        return data.rows, data.exposures

    def engine(root):
        assert root == tmp_path
        return reader

    monkeypatch.setattr(audit.banks, "_learn", learn)
    monkeypatch.setattr(audit.ssl_window.front, "engine", engine)
    monkeypatch.setattr(
        targets, "make", lambda *_: pytest.fail("training labels reused")
    )
    return data


def test_independent_replay_and_half_open_coverage(study):
    original = deepcopy(study.fit)
    result = audit.verify(study.root, study.fit)
    rival = next(int(c) for c in study.classes if 1 <= c <= 6)
    expected = [1, 0, 0, 0, 0, 0, 0, 1, 1]
    expected[rival] = 1
    assert result == {
        "classes": [1944, 48, 48, 60, 54, 54, 60, 324, 324],
        "parts": np.bincount(study.parts.ravel()).tolist(),
        "partial": expected,
        "outside": [0, 0, 0, 0, 0, 0, 0, 1, 1],
    }
    assert sum(result["parts"]) == 2916 * 63
    assert all(type(n) is int for counts in result.values() for n in counts)
    assert study.vad.starts == 2916 and study.fit == original


@pytest.mark.parametrize("key", ["classes", "parts"])
def test_big_endian_receipt_is_not_int64le(study, key):
    study.fit["labels"][key] = sha(getattr(study, key).astype(">i8").tobytes())
    with pytest.raises(Invalid, match=f"ks846_{key}"):
        audit.verify(study.root, study.fit)


def test_order_changes_digest_even_if_counts_and_grid_match(study):
    a, b = (int(np.flatnonzero(study.classes == i)[0]) for i in (7, 8))
    study.rows[a], study.rows[b] = study.rows[b], study.rows[a]
    with pytest.raises(Invalid, match="ks846_classes"):
        audit.verify(study.root, study.fit)


def test_phase_shift_changes_digest_despite_identical_global_class(study):
    i = next(i for i, (e, _, _) in enumerate(study.rows) if e.line.role == "on")
    e, _, spans = study.rows[i]
    study.rows[i] = e, _wave(3), spans
    with pytest.raises(Invalid, match="ks846_parts"):
        audit.verify(study.root, study.fit)


def test_missing_padding_or_reserved_exposure(study):
    for pin in (
        sha(_wave(0).ljust(23 * 2560, b"\0")),
        sha(b"reserved synthetic exposure"),
    ):
        study.exposures.remove(pin)
        with pytest.raises(Invalid, match="ks846_exposures"):
            audit.verify(study.root, study.fit)
        study.exposures.add(pin)
    assert study.vad.starts == 0


def test_bad_receipt_or_duplicate_training_cell_never_starts_vad(study):
    for labels in (None, {"classes": "a" * 64}, study.fit["labels"] | {"extra": 1}):
        with pytest.raises(Invalid, match="ks846_labels"):
            audit.verify(study.root, study.fit | {"labels": labels})
    study.rows[0] = study.rows[1]
    with pytest.raises(Invalid, match="ks819_strata"):
        audit.verify(study.root, study.fit)
    assert study.vad.starts == 0


@pytest.mark.parametrize("first", [None, 10])
def test_absent_or_truncated_windows_abort(study, first):
    e, _, spans = study.rows[0]
    study.rows[0] = e, _wave(first), spans
    with pytest.raises(Invalid, match="ks846_window"):
        audit.verify(study.root, study.fit)


@pytest.mark.parametrize("role", ["rival", "on"])
def test_four_distinct_quarters_are_mandatory_even_if_clipped(study, role):
    i = next(i for i, row in enumerate(study.rows) if row[0].line.role == role)
    e = study.rows[i][0]
    study.rows[i] = _row(e, _wave(7), 4040, 6600)
    with pytest.raises(Invalid, match="ks846_quarters"):
        audit.verify(study.root, study.fit)


def test_quoted_name_cannot_be_marked_as_a_direct_call(study):
    i = next(i for i, row in enumerate(study.rows) if row[0].line.role == "quote")
    e, raw, spans = study.rows[i]
    study.rows[i] = (e, raw, [[1, *spans[0][1:]], *spans[1:]])
    with pytest.raises(Invalid, match="ks846_symbol"):
        audit.verify(study.root, study.fit)


def test_replacing_one_valid_rival_with_another_breaks_the_script(study):
    i = next(i for i, row in enumerate(study.rows) if row[0].line.role == "rival")
    e, raw, spans = study.rows[i]
    old, tail = e.line.text.split(", ", 1)
    new = "Nexo" if old == "Alexa" else "Alexa"
    line = replace(e.line, text=f"{new}, {tail}")
    study.rows[i] = replace(e, line=line), raw, spans
    with pytest.raises(Invalid, match="ks846_rival"):
        audit.verify(study.root, study.fit)


def test_center_on_boundary_and_one_sample_shift():
    # The 13th center is sample 4040. Width 1281 moves each interior
    # boundary past a center that the 1280-wide interval would own.
    exact = audit._steps(0, 20480, 4040, 5320, 0)
    shifted = audit._steps(0, 20480, 4040, 5321, 6)
    assert exact == [0] * 12 + [1, 2, 3, 4] + [0] * 47
    assert shifted == [0] * 12 + [5, 5, 6, 7, 8] + [0] * 46

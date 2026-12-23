"""AP954. Invented OFF PCM and the miniature sealed KS826/BA14 fixture only."""

from copy import deepcopy
import io
import json
import math
import re
import wave

import pytest

import acoustic_off_bank as bank
from experiment import Invalid
from hybrid_run import sha
import test_ssl_guard as history
import test_ssl_panel as panel

lab = history.lab
F = panel.F
KEY = history.OFF
GRID = tuple(bank.off_bank.grid())
TWIN = next(i for i, c in enumerate(GRID) if c.group == "removed_quote")
VALIDATION = next(i for i, c in enumerate(GRID) if c.split == "validation")


def _wav(raw):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(raw)
    return buf.getvalue()


def _replace(data, i, raw):
    key = GRID[i].key
    data.files[key] = _wav(raw)
    data.rows[i]["wave"] = data.pins[key] = sha(data.files[key])


@pytest.fixture
def data(lab, monkeypatch):
    lab.pins, lab.rows, lab.files = {}, [], {}
    for i, case in enumerate(GRID):
        token = i - int(case.group == "removed_quote" and not case.target)
        lab.rows.append(dict(id=case.key, turbo=token % 2 == 0))
        _replace(lab, i, (token + 1).to_bytes(2, "little") * F)

    directory = lab.root / "rc27off1"

    def inputs(folder, prior):
        assert folder == directory / "off-bank"
        assert prior == directory / "off-rc27t1"
        return lab.pins, lab.rows

    def checked(path, pin):
        assert path == directory / "off-bank" / (path.stem + ".wav")
        blob = lab.files[path.stem]
        assert sha(blob) == pin
        return blob

    monkeypatch.setattr(bank.we, "inputs", inputs)
    # Exercise the real OFF signed PCM decoder without 960 files.
    monkeypatch.setattr(bank.off_bank.ctc, "checked_bytes", checked)
    monkeypatch.setitem(bank.banks._SIZES, "ba1", len(lab.bank))
    lab.waves[KEY] = b"".join(
        i.to_bytes(2, "little", signed=True) * (F // 2)
        for i in range(-panel.N, panel.N)
    )
    lab.events = lab.batches["tune"][1]
    for arm, group in lab.events.items():
        event = group[KEY]
        trace = event["trace"]
        trace[27][1], trace[63][1] = trace[63][1], trace[27][1]
        if arm in ("original", "normal"):
            panel._publish(event, 47 * F + F // 2, 80 * F)
            event["clips"][0].update(kind=1, score=event["peak"])
            event["clips"][1]["start"] = 48 * F
    # The strict run also delivered an unrelated control that must not leak.
    panel._publish(lab.events["strict"][history.CONTROL], 55 * F)
    return lab


def test_full_off_grid_with_twins_and_original_publications_only(data):
    before = deepcopy((data.rows, data.batches, data.bank, data.waves))
    read = bank.prepare(data.root)
    assert read.rows == data.rows and list(read.off) == [c.key for c in GRID]
    assert len(read.off) == 960 and len(set(read.off.values())) == 940
    for c in GRID:
        assert read.off[c.key] == data.files[c.key][44:]
    assert read.cases == data.bank and read.waves == data.waves
    assert (
        list(read.cases)
        == list(read.waves)
        == list(read.clips)
        == [KEY, history.CONTROL, history.OTHER, history.NAMED]
    )
    assert read.cases[KEY]["goal"] == "f02"
    assert read.cases[history.NAMED]["control"] == "prohibition"
    raw = data.waves[KEY]
    assert read.clips == {
        KEY: (raw[16 * F : 95 * F], raw[96 * F : 160 * F]),
        history.CONTROL: (),
        history.OTHER: (),
        history.NAMED: (),
    }
    assert re.fullmatch("[a-f0-9]{64}", read.binding())
    assert read.binding() == bank.prepare(data.root).binding()
    assert before == (data.rows, data.batches, data.bank, data.waves)


def test_original_is_the_only_source_even_when_other_views_are_unavailable(
    data, monkeypatch
):
    # KS826 already verified parity. Retain only the authorized projection
    # of its snapshots here so a fallback to normal cannot pass unnoticed.
    first = bank.prepare(data.root)
    snapshots = []
    for split, snapshot in bank.guard.prepare(data.root).splits:
        cases, run, pcm = json.loads(snapshot)
        projected = (cases, {"original": run["original"]}, pcm)
        snapshots.append((split, json.dumps(projected).encode()))
    monkeypatch.setattr(
        bank.guard, "prepare", lambda _: bank.guard._Prepared(tuple(snapshots))
    )
    assert bank.prepare(data.root).binding() == first.binding()


@pytest.mark.parametrize("i,part", [(0, "wave"), (1, "clip")])
def test_exact_exposure_checks_both_signs_and_every_delivery(data, i, part):
    raw = data.waves[KEY]
    _replace(data, i, raw if part == "wave" else raw[96 * F : 160 * F])
    with pytest.raises(Invalid, match=f"^ap954_{part}_overlap$"):
        bank.prepare(data.root)


def test_validation_wave_is_not_in_primary_fit(data):
    _replace(data, VALIDATION, data.waves[KEY])
    read = bank.prepare(data.root)
    assert read.off[GRID[VALIDATION].key] == read.waves[KEY]


@pytest.mark.parametrize(
    "change", ["order", "turbo", "pin", "extra", "twin", "reuse", "size"]
)
def test_invalid_off(data, change):
    if change == "order":
        data.rows.reverse()
    elif change == "turbo":
        data.rows[0]["turbo"] = 1
    elif change == "pin":
        data.rows[0]["wave"] = "1" * 64
    elif change == "extra":
        data.rows[-1]["extra"] = 0
    elif change == "twin":
        data.rows[TWIN + 1]["turbo"] = not data.rows[TWIN]["turbo"]
    elif change == "reuse":
        _replace(data, 1, data.files[GRID[0].key][44:])
    else:
        _replace(data, 0, bytes(2 * F - 2))
    with pytest.raises(Invalid):
        bank.prepare(data.root)


@pytest.mark.parametrize(
    "change", ["end", "start", "half", "column", "adjacent", "f64"]
)
def test_invalid_intervals_or_unwitnessed_native_score(data, change):
    for arm in ("original", "normal"):
        event = data.events[arm][KEY]
        clip = event["clips"][1]
        if change == "end":
            clip["end"] = (panel.N + 1) * F
        elif change == "start":
            clip["start"] = False
        elif change == "half":
            clip["end"] -= 1
        elif change == "column":
            clip["score"] = event["peak"]
        elif change == "adjacent":
            clip["score"] -= 2**-24
        else:
            score = math.nextafter(clip["score"], 1)
            clip["score"] = event["secondary"] = event["trace"][63][1] = score
    with pytest.raises(Invalid):
        bank.prepare(data.root)


@pytest.mark.parametrize("change", ["order", "label", "same_size", "short"])
def test_fj1_reopening_agrees_with_sealed_snapshot(data, monkeypatch, change):
    snapshot = bank.guard.prepare(data.root)
    monkeypatch.setattr(bank.guard, "prepare", lambda _: snapshot)
    if change == "order":
        data.waves[KEY] = data.waves.pop(KEY)
    elif change == "label":
        data.bank[KEY]["goal"] = "f04"
    elif change == "same_size":
        data.waves[KEY] = data.waves[KEY][::-1]
    else:
        data.waves[KEY] = data.waves[KEY][:-2]
    with pytest.raises(Invalid):
        bank.prepare(data.root)


def test_binding_separates_equal_samples_at_different_offsets(data):
    data.waves[KEY] = bytes(len(data.waves[KEY]))
    for arm in ("original", "normal"):
        data.events[arm][KEY]["clips"][0]["end"] = 40 * F
    first = bank.prepare(data.root)
    assert first.clips[KEY] == (bytes(64 * F),) * 2
    for arm in ("original", "normal"):
        second = data.events[arm][KEY]["clips"][1]
        second["start"] += F
        second["end"] += F
    changed = bank.prepare(data.root)
    assert first.clips == changed.clips
    assert first.binding() != changed.binding()


def test_binding_recomputes_all_ordered_views_and_seals(data, monkeypatch):
    read = bank.prepare(data.root)
    before = read.binding()
    for field in ("cases", "waves", "clips", "off"):
        other = deepcopy(read)
        mapping = getattr(other, field)
        key = next(iter(mapping))
        mapping[key] = mapping.pop(key)
        assert other.binding() != before
    for field in ("waves", "off"):
        other = deepcopy(read)
        mapping = getattr(other, field)
        key = next(iter(mapping))
        mapping[key] = mapping[key][::-1]
        assert other.binding() != before
    other = deepcopy(read)
    other.clips[KEY] = tuple(reversed(other.clips[KEY]))
    assert other.binding() != before
    other = deepcopy(read)
    other.cases[KEY]["expected"] = "on"
    assert other.binding() != before
    other = deepcopy(read)
    other.rows[0]["turbo"] = not other.rows[0]["turbo"]
    assert other.binding() != before
    monkeypatch.setattr(bank.we, "READS", "f" * 64)
    assert read.binding() != before

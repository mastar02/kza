"""Archived WLA7 runners. Test the real VD54-E adapter using numeric fixtures."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest

from experiment import Invalid
from test_voice_design_adapter import _bank
import whisper_guard_audio as g
import whisper_guard_run as run


def _live(audio=g.TEMPORAL, helper=g.TIMED):
    return dict(git="a" * 40, dirty=False, runners={g.AUDIO: audio, g.SUPPORT: helper})


@pytest.mark.parametrize(
    "audio,helper",
    [
        (g.TEMPORAL, g.ORIGINAL),
        (g.TEMPORAL, g.WIRE),
        ("adbb5b3dbe64cabd59f0caaa5dd2d76d20f662395bbab0475519fe5765865f68", g.TIMED),
        ("2a047a28cacb65969962a9b9d55b6ee14931f1b80099d0771b6a69962acce39a", g.TIMED),
        ("736a3a79cdb7ca923762a0f94115891fca26fe360008f83e458ab220fbd6f5a8", g.TIMED),
        ("f" * 64, g.TIMED),
        (g.FROZEN, "a" * 64),
        ([], g.TIMED),
        (None, g.TIMED),
    ],
)
def test_unregistered_pairs_are_refused_before_reading_panels(audio, helper):
    source = _live(audio, helper)
    with pytest.raises(Invalid, match="^wla7a_runner$"):
        g._origin(source, g.PRODUCER)
    with (
        patch.object(g.ipa, "_source", side_effect=AssertionError),
        pytest.raises(Invalid, match="^wla7a_runner$"),
    ):
        g._ba1(None, source)


@pytest.mark.parametrize("missing", [g.AUDIO, g.SUPPORT])
def test_both_files_are_mandatory(missing):
    source = _live()
    del source["runners"][missing]
    with pytest.raises(Invalid, match="^wla7a_runner$"):
        g._origin(source, g.PRODUCER)


def test_the_recipe_is_local_to_the_replay_and_restored_after_failure():
    old = g.adapter._recipe
    f, r, bank, _ = g.initial_pair.PINS
    pins = dict(forward=f, reverse=r)
    expected = old(pins, bank)
    assert expected["source"][g.AUDIO] == g.TEMPORAL
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        pytest.raises(Invalid, match="^wla7a_vd_source$"),
        g._vd_source(_live()),
    ):
        assert pool.submit(g.adapter._recipe, pins, bank).result(timeout=5) == expected
        actual = g.adapter._recipe(pins, bank)
        assert actual["source"][g.AUDIO] == g.FROZEN
        actual["source"][g.AUDIO] = g.TEMPORAL
        assert actual == expected
        g.adapter._recipe(pins, "a" * 64)
    assert g.adapter._recipe is old


def test_mid_read_change_to_the_audio_runner_is_never_projected():
    old = g.adapter._recipe
    f, r, bank, _ = g.initial_pair.PINS
    pins = dict(forward=f, reverse=r)
    digest = g.exp.digest
    changed = False

    def drift(path):
        if changed and Path(path) == g.exp.ROOT / g.AUDIO:
            return g.FROZEN
        return digest(path)

    with (
        patch.object(g.exp, "digest", drift),
        pytest.raises(Invalid, match="^wla7a_vd_source$"),
        g._vd_source(_live()),
    ):
        g.adapter._recipe(pins, bank)
        changed = True
        g.adapter._recipe(pins, bank)
    assert g.adapter._recipe is old


def test_only_the_archived_nonexecuting_runner_can_differ(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    pins = _bank(root, varied=True)
    old = g.adapter._recipe

    def fixture(native, bank):
        value = old(native, bank)
        assert value["source"][g.AUDIO] == g.TEMPORAL
        value["source"][g.AUDIO] = g.FROZEN
        return value

    with patch.object(g.adapter, "_recipe", fixture):
        pin = g.adapter.prepare(root, *pins)
    monkeypatch.setattr(g.initial_pair, "PINS", (*pins, pin))
    with pytest.raises(Invalid, match="^vd54e_rebuild$"):
        g.adapter.load(root, *pins, pin)
    source = _live()
    initial = deepcopy(source)
    with g._vd_source(source):
        assert len(g.adapter.load(root, *pins, pin)) == 480
    assert initial == source and g.adapter._recipe is old

    def altered(native, bank):
        value = old(native, bank)
        value["source"]["tests-v2/voice_lab/VOICE_DESIGN_ADAPTER.md"] = "b" * 64
        return value

    with (
        patch.object(g.adapter, "_recipe", altered),
        pytest.raises(Invalid, match="^vd54e_rebuild$"),
        g._vd_source(source),
    ):
        g.adapter.load(root, *pins, pin)
    assert g.adapter._recipe is old
    with pytest.raises(Invalid, match="^vd54e_rebuild$"):
        g.adapter.load(root, *pins, pin)


def _recipe_audio():
    forward, reverse, bank, _ = g.initial_pair.PINS
    return g.adapter._recipe(dict(forward=forward, reverse=reverse), bank)["source"][
        g.AUDIO
    ]


def test_audio_load_only_projects_the_vd54_inventory(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    original = g.adapter._recipe
    visited = []

    def ba1(folder, source):
        assert folder == root and source == _live()
        assert g.adapter._recipe is original and _recipe_audio() == g.TEMPORAL
        visited.append("ba1")
        cases = dict.fromkeys(range(1204))
        return cases, None, dict(cases), None, None, None, None

    def inventory(folder, readers):
        assert folder == root and readers == g.VD_READERS
        assert _recipe_audio() == g.FROZEN
        visited.append("vd54")
        raise Invalid("fixture_stop")

    monkeypatch.setattr(g.exp, "source", _live)
    monkeypatch.setattr(g, "_plan", lambda *_: {})
    monkeypatch.setattr(g, "_ba1", ba1)
    monkeypatch.setattr(g, "_readers", lambda *_: None)
    monkeypatch.setattr(g.ft77.inputs, "load", inventory)
    with pytest.raises(Invalid, match="^fixture_stop$"):
        g.load(root, run.ALTERNATE)
    assert visited == ["ba1", "vd54"]
    assert g.adapter._recipe is original and _recipe_audio() == g.TEMPORAL


@pytest.mark.parametrize("fault", [None, "source", "inputs"])
def test_material_and_audio_replays_do_not_nest(monkeypatch, tmp_path, fault):
    original = g.adapter._recipe
    live = _live()
    visits = []

    def material(root):
        assert root == tmp_path and _recipe_audio() == g.FROZEN
        visits.append("material")
        if fault == "source":
            live["git"] = "b" * 40
        if fault == "inputs":
            raise Invalid("wla7_inputs")
        return ("cases",)

    def timings(root, pin):
        assert root == tmp_path and pin == run.ALTERNATE
        assert g.adapter._recipe is original and _recipe_audio() == g.TEMPORAL
        visits.append("timings")
        return "windows"

    def prepare(data, windows):
        assert data == ("cases",) and windows == "windows"
        assert g.adapter._recipe is original
        visits.append("prepare")
        return "groups", "bound"

    monkeypatch.setattr(run.exp, "source", lambda: deepcopy(live))
    monkeypatch.setattr(run.inputs, "load", material)
    monkeypatch.setattr(run.audio, "load", timings)
    monkeypatch.setattr(run.table, "prepare", prepare)
    if fault is None:
        assert run._load(tmp_path) == ("cases", "groups", "bound")
        assert visits == ["material", "timings", "prepare"]
    else:
        reason = "wla7_drift" if fault == "source" else "wla7_inputs"
        with pytest.raises(Invalid, match=f"^{reason}$"):
            run._load(tmp_path)
        assert visits == ["material"]
    assert g.adapter._recipe is original and _recipe_audio() == g.TEMPORAL

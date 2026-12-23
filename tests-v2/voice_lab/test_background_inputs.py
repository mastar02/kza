"""AC991. Invented native traces and in-memory signed PCM only."""

from copy import deepcopy
import json
import math
from types import SimpleNamespace

import pytest

import background_inputs as study
from experiment import Invalid
from hybrid_run import sha
import test_guard_takeover as gp
import test_ssl_guard as ks

OFF = gp.ID
CONTROL = "tune-0-017-0"
LAST = "guard-0-000-0"
GRID = {"tune": [OFF, CONTROL], "holdout": ["holdout-0-001-0"], "guard": [LAST]}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    cases, frames, waves, batches = {}, {}, {}, {}
    for split, keys in GRID.items():
        rows, pcm = {}, {}
        for k in keys:
            c = rows[k] = gp._case(k, control=k in (CONTROL, LAST), named=k != CONTROL)
            raw = waves[k] = bytes([len(cases), 0]) * c["samples"]
            c["sha256"] = sha(study.to_wave(raw))
            pcm[k] = sha(raw)
            cases[k] = c | study.fj._annotation(c)
        run = gp._version(rows, added=True)
        for k in keys:
            frames[k] = tuple(
                study.acoustic.Frame(0.5, a, b, 0.875)
                for a, b, _ in run["normal"][k]["trace"]
            )
        batches[split] = (rows, run, pcm)
    for arm in study.gp.ARMS:
        batches["tune"][1][arm][CONTROL]["clips"].clear()
    splits = list(study.gp.ORIGINAL)
    monkeypatch.setattr(
        study.sherpa_score, "_grid", lambda s: [(k, ()) for k in GRID[s]]
    )
    monkeypatch.setattr(study.live_cache, "BANKS", {k: len(v) for k, v in GRID.items()})
    monkeypatch.setattr(study.acoustic, "_FRAMES", len(frames) * gp.N)

    def snapshot(path):
        assert path == root
        return study.guard._Prepared(
            tuple((s, json.dumps(batches[s]).encode()) for s in splits)
        )

    def material(path, name, reverse):
        assert (path, name, reverse) == (root, "ba1", False)
        return cases, waves

    monkeypatch.setattr(study.guard, "prepare", snapshot)
    monkeypatch.setattr(study.acoustic, "load", lambda path: frames)
    monkeypatch.setattr(study.banks, "_waves", material)
    return SimpleNamespace(
        root=root,
        frames=frames,
        cases=cases,
        waves=waves,
        batches=batches,
        splits=splits,
    )


def test_full_grid_sizes_and_order():
    grid = {s: list(study.sherpa_score._grid(s)) for s in study.fj.SPLITS}
    assert list(grid) == ["tune", "holdout", "guard"]
    assert list(study.gp.ORIGINAL) == ["tune", "guard", "holdout"]
    assert {s: len(v) for s, v in grid.items()} == study.live_cache.BANKS
    assert len({k for group in grid.values() for k, _ in group}) == 1204
    assert study.acoustic._FRAMES == 156963


def test_join_keeps_every_wave_in_fj1_order_and_clocks_separate(lab):
    before = deepcopy(lab)
    bank = study.prepare(lab.root)
    assert lab == before
    assert (
        bank.cases == lab.cases
        and bank.frames == lab.frames
        and bank.waves == lab.waves
    )
    assert list(bank.events) == ["original", "normal", "strict", "cooldown"]
    for arm, events in bank.events.items():
        assert list(events) == list(lab.cases)
        assert events[CONTROL]["clips"] == []
        assert events[LAST] == lab.batches["guard"][1][arm][LAST]
        assert events[OFF]["trace"][0][2] == (4.5 if arm == "original" else 1.25)
    assert bank.cases[CONTROL]["cohort"] == "control"
    assert bank.cases[OFF]["goal"] == "f02"
    assert bank.events["strict"][OFF]["clips"][0]["kind"] == 5
    assert len(bank.binding()) == 64
    assert study.prepare(lab.root).binding() == bank.binding()


def test_real_ks826_seals_and_cache_clocks(tmp_path, monkeypatch):
    # Exercise the actual acquisition checks on both miniature cache generations.
    root, split, paths, _, _ = gp._inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(study.gp, "ORIGINAL", {split: study.gp.ORIGINAL[split]})
    monkeypatch.setattr(study.fj, "SPLITS", (split,))
    monkeypatch.setattr(study.sherpa_score, "_grid", lambda _: [(OFF, ())])
    monkeypatch.setattr(study.acoustic, "_FRAMES", gp.N)
    files = {
        (arm, side): (study.gp.sidecar(path) if side else path).read_bytes()
        for arm, path in paths.items()
        for side in (True, False)
    }
    ks._files(root, monkeypatch, {split: files})
    c = json.loads((root / split / "manifest.jsonl").read_bytes())
    raw = (root / split / (OFF + ".wav")).read_bytes()[44:]
    monkeypatch.setattr(
        study.banks,
        "_waves",
        lambda *_: ({OFF: c | study.fj._annotation(c)}, {OFF: raw}),
    )
    event = json.loads(files["normal", False])
    ticks = tuple(study.acoustic.Frame(0.5, a, b, 0.0) for a, b, _ in event["trace"])
    monkeypatch.setattr(study.acoustic, "load", lambda _: {OFF: ticks})
    bank = study.prepare(root)
    assert bank.events["normal"][OFF] == event
    assert bank.events["original"][OFF]["max_wake_ms"] == 4.5
    (root / "rc789gp1.done").write_bytes(b"changed")
    with pytest.raises(Invalid, match="^ks826_done$"):
        study.prepare(root)


def _rotate(mapping):
    key = next(iter(mapping))
    mapping[key] = mapping.pop(key)


@pytest.mark.parametrize("view", ["cases", "waves", "frames", "splits", "all", "total"])
def test_inventory_independent_of_consistent_reordering(lab, view):
    if view == "splits":
        lab.splits.reverse()
    elif view == "total":
        lab.frames[OFF] = lab.frames[OFF][:-1]
    elif view == "all":
        for mapping in (lab.cases, lab.frames, lab.waves):
            _rotate(mapping)
    else:
        _rotate(getattr(lab, view))
    with pytest.raises(Invalid, match="^ac991_inventory$"):
        study.prepare(lab.root)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("manifest", "ac991_split"),
        ("pcm_order", "ac991_split"),
        ("arms", "ac991_split"),
        ("case", "ac991_case"),
        ("annotation", "ac991_case"),
        ("events", "case_order"),
        ("missing_control", "case_order"),
        ("id", "ac991_event"),
        ("wave_pin", "bad_capture"),
        ("clips", "bad_clip"),
        ("nan", "bad_capture"),
        ("clock", "ac991_clock"),
        ("pcm", "ac991_pcm"),
        ("pcm_resigned", "ac991_pcm"),
        ("digest", "ac991_pcm"),
    ],
)
def test_crossed_views_fail_closed(lab, change, reason):
    rows, run, pcm = lab.batches["tune"]
    event = run["strict"][OFF]
    if change == "manifest":
        _rotate(rows)
    elif change == "pcm_order":
        _rotate(pcm)
    elif change == "arms":
        _rotate(run)
    elif change == "case":
        rows[OFF]["request"] = 1
    elif change == "annotation":
        lab.cases[OFF]["goal"] = "f04"
    elif change == "events":
        _rotate(run["cooldown"])
    elif change == "missing_control":
        del run["cooldown"][CONTROL]
    elif change == "id":
        run["normal"][CONTROL]["id"] = OFF
    elif change == "wave_pin":
        event["sha256"] = rows[CONTROL]["sha256"]
    elif change == "clips":
        event["clips"][0]["start"] = True
    elif change == "nan":
        event["trace"][0][0] = math.nan
    elif change == "clock":
        event["trace"][1][2] = 0.5
    elif change == "digest":
        pcm[CONTROL] = pcm[OFF]
    else:
        lab.waves[CONTROL] = b"xx" + lab.waves[CONTROL][2:]
        if change == "pcm_resigned":
            pcm[CONTROL] = sha(lab.waves[CONTROL])
    with pytest.raises(Invalid, match=f"^{reason}$"):
        study.prepare(lab.root)


@pytest.mark.parametrize("arm", list(study.gp.ARMS))
@pytest.mark.parametrize("column", [0, 1])
def test_one_interior_score_cannot_drift_even_inside_an_f32_bin(lab, arm, column):
    tick = lab.batches["guard"][1][arm][LAST]["trace"][1]
    tick[column] = math.nextafter(tick[column], 1)
    assert study.native_score(tick[column]) == 0.0
    with pytest.raises(Invalid, match="^ac991_scores$"):
        study.prepare(lab.root)


def test_reordered_frames_fail_even_on_a_control_without_publications(lab):
    lab.frames[CONTROL] = tuple(reversed(lab.frames[CONTROL]))
    with pytest.raises(Invalid, match="^ac991_scores$"):
        study.prepare(lab.root)


def test_equal_frame_total_cannot_hide_misaligned_wave_boundaries(lab):
    extra, *rest = lab.frames[CONTROL]
    lab.frames[OFF] += (extra,)
    lab.frames[CONTROL] = tuple(rest)
    with pytest.raises(Invalid, match="^ac991_frames$"):
        study.prepare(lab.root)


def test_signed_zero_in_bank_trace_is_part_of_acoustic_identity(lab):
    lab.batches["tune"][1]["original"][CONTROL]["trace"][0][1] = -0.0
    with pytest.raises(Invalid, match="^ac991_scores$"):
        study.prepare(lab.root)


@pytest.mark.parametrize("field", study.acoustic.Frame._fields)
@pytest.mark.parametrize("value", [False, math.nan, -0.01, 1.1, 0.1])
def test_all_native_channels_require_exact_probabilities(lab, field, value):
    f, *remaining = lab.frames[LAST]
    lab.frames[LAST] = (f._replace(**{field: value}), *remaining)
    with pytest.raises(Invalid, match="^ac991_frames$"):
        study.prepare(lab.root)


def test_binding_covers_each_view_order_sources_and_unpublished_observations(
    lab, monkeypatch
):
    bank = study.prepare(lab.root)
    expected = bank.binding()
    for view in (
        bank.cases,
        bank.waves,
        bank.frames,
        bank.events,
        *bank.events.values(),
    ):
        original = view.copy()
        _rotate(view)
        assert bank.binding() != expected
        view.clear()
        view.update(original)
        assert bank.binding() == expected
    for change in (
        lambda b: b.cases[OFF].update(goal="f04"),
        lambda b: b.waves.update({OFF: b"changed"}),
        lambda b: b.frames.update({OFF: tuple(reversed(b.frames[OFF]))}),
        lambda b: b.events["original"][OFF]["clips"][0].update(shadow_ms=5),
    ):
        other = deepcopy(bank)
        change(other)
        assert other.binding() != expected
    other = deepcopy(bank)
    other.events["cooldown"][CONTROL]["trace"][0][2] = 0.125
    assert other.binding() != expected
    other.events["cooldown"][CONTROL]["trace"][0][2] = math.nan
    with pytest.raises(Invalid, match="^ac991_binding$"):
        other.binding()
    monkeypatch.setattr(study.guard, "_DONE", "b" * 64)
    assert bank.binding() != expected

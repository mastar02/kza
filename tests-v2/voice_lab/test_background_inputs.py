"""AC991. Invented native traces and in-memory signed PCM only."""

from copy import deepcopy
import json
import math
from pathlib import Path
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
    # Real KS826 snapshots and cache clocks. The independent WAV/FT58
    # readers below only supply the inputs for the join.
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
    for arm, events in bank.events.items():
        clock = [t[2] for t in events[OFF]["trace"]]
        assert clock == [4.5 if arm == "original" else 1.25] + [1.25] * (gp.N - 1)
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


def test_binding_covers_each_view_order_and_unpublished_observations(lab):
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


@pytest.mark.parametrize("arm", ["strict", "cooldown"])
@pytest.mark.parametrize("normal,other", [(0.0, -0.0), (1.0, 1)])
def test_equal_numbers_are_not_interchangeable_clocks(lab, arm, normal, other):
    run = lab.batches["tune"][1]
    for name in ("normal", "strict", "cooldown"):
        run[name][CONTROL]["trace"][1][2] = normal
    # The historical clock can differ, and all maxima remain unchanged.
    study.prepare(lab.root)
    run[arm][CONTROL]["trace"][1][2] = other
    with pytest.raises(Invalid, match="^ac991_clock$"):
        study.prepare(lab.root)


@pytest.mark.parametrize("split,key", [("tune", CONTROL), ("guard", LAST)])
def test_resigned_duplicate_pcm_with_consistent_manifest_and_events(lab, split, key):
    rows, run, pcm = lab.batches[split]
    raw = lab.waves[key] = lab.waves[OFF]
    pcm[key] = sha(raw)
    pin = rows[key]["sha256"] = lab.cases[key]["sha256"] = sha(study.to_wave(raw))
    for events in run.values():
        events[key]["sha256"] = pin
    with pytest.raises(Invalid, match="^ac991_pcm$"):
        study.prepare(lab.root)


@pytest.mark.parametrize("change", ["extra", "missing", "duplicate", "repeated_id"])
def test_grid_and_both_registries_must_agree(lab, monkeypatch, change):
    if change == "extra":
        monkeypatch.setitem(study.gp.ORIGINAL, "extra", ("a" * 64, "b" * 64))
        lab.batches["extra"] = lab.batches["tune"]
        lab.splits.append("extra")
    elif change == "missing":
        monkeypatch.delitem(study.gp.ORIGINAL, "guard")
        lab.splits.remove("guard")
    elif change == "duplicate":
        monkeypatch.setattr(study.fj, "SPLITS", (*study.fj.SPLITS, "guard"))
    else:
        monkeypatch.setitem(GRID, "guard", [OFF])
    with pytest.raises(Invalid, match="^ac991_inventory$"):
        study.prepare(lab.root)


@pytest.mark.parametrize("root", [Path("relative"), "/synthetic"])
def test_root_contract(root):
    with pytest.raises(Invalid, match="^ac991_root$"):
        study.prepare(root)


@pytest.mark.parametrize(
    "value,reason", [("{}", "ac991_snapshot"), (b"{", "ac991_input")]
)
def test_bad_snapshot_envelope(lab, monkeypatch, value, reason):
    snapshot = study.guard.prepare(lab.root)
    changed = ((snapshot.splits[0][0], value), *snapshot.splits[1:])
    monkeypatch.setattr(
        study.guard, "prepare", lambda _: study.guard._Prepared(changed)
    )
    with pytest.raises(Invalid, match=f"^{reason}$"):
        study.prepare(lab.root)


@pytest.mark.parametrize("issue", ["events", "collision", "id", "split", "samples"])
def test_malformed_case_or_events(lab, issue):
    rows, streams, _ = lab.batches["tune"]
    if issue == "events":
        streams["strict"] = []
    elif issue == "collision":
        rows[OFF]["goal"] = "f02"
    elif issue == "id":
        rows[OFF]["id"] = "tune-1-001-0"
    elif issue == "split":
        rows[OFF]["split"] = "guard"
    else:
        value = float(rows[OFF]["samples"])
        rows[OFF]["samples"] = lab.cases[OFF]["samples"] = value
    reason = "ac991_events" if issue == "events" else "ac991_case"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        study.prepare(lab.root)


def test_wrong_pcm_size_even_with_consistent_hashes(lab):
    rows, run, pcm = lab.batches["tune"]
    raw = lab.waves[OFF] = lab.waves[OFF][:-2]
    pcm[OFF] = sha(raw)
    pin = rows[OFF]["sha256"] = lab.cases[OFF]["sha256"] = sha(study.to_wave(raw))
    for events in run.values():
        events[OFF]["sha256"] = pin
    with pytest.raises(Invalid, match="^ac991_pcm$"):
        study.prepare(lab.root)


@pytest.mark.parametrize("issue", ["list", "tuple"])
def test_raw_tuples_cannot_replace_the_typed_frame_ledger(lab, issue):
    ticks = lab.frames[OFF]
    lab.frames[OFF] = list(ticks) if issue == "list" else (tuple(ticks[0]), *ticks[1:])
    with pytest.raises(Invalid, match="^ac991_frames$"):
        study.prepare(lab.root)


@pytest.mark.parametrize(
    "module,name",
    [
        (study.journey, "MATRIX"),
        (study.fj, "BANKS"),
        (study.live, "NATIVE_SEAL"),
        (study.live_cache, "ASSETS"),
        (study.live, "PROOF"),
        (study.gp, "ORIGINAL"),
        (study.gp, "CACHES"),
        (study.guard, "_DONE"),
        (study.gp, "ARMS"),
    ],
)
def test_each_source_changes_binding(lab, monkeypatch, module, name):
    bank = study.prepare(lab.root)
    expected = bank.binding()
    value = getattr(module, name)
    if type(value) is dict:
        monkeypatch.setitem(value, next(iter(value)), "d" * 64)
    else:
        monkeypatch.setattr(module, name, "d" * 64)
    assert bank.binding() != expected


@pytest.mark.parametrize(
    "module,name,error",
    [
        (study.acoustic, "load", TypeError),
        (study.banks, "_waves", AttributeError),
        (study.sherpa_score, "_grid", KeyError),
    ],
)
def test_reader_programming_errors_are_not_bad_input(
    lab, monkeypatch, module, name, error
):
    def broken(*args):
        raise error

    monkeypatch.setattr(module, name, broken)
    with pytest.raises(error):
        study.prepare(lab.root)


def test_binding_preserves_snapshot_order_and_exposes_missing_source(lab, monkeypatch):
    bank = study.prepare(lab.root)
    expected = bank.binding()
    monkeypatch.setattr(study.gp, "ORIGINAL", dict(reversed(study.gp.ORIGINAL.items())))
    assert bank.binding() != expected
    monkeypatch.delattr(study.guard, "_DONE")
    with pytest.raises(AttributeError):
        bank.binding()


@pytest.mark.parametrize("arm", ["original", "normal"])
@pytest.mark.parametrize(
    "value,reason",
    [
        (False, "invalid_trace"),
        (math.inf, "invalid_trace"),
        pytest.param(10**400, "ac991_events", id="oversize"),
    ],
)
def test_native_clock_checked_even_on_the_reference_arm(lab, arm, value, reason):
    lab.batches["tune"][1][arm][OFF]["trace"][1][2] = value
    with pytest.raises(Invalid, match=f"^{reason}$"):
        study.prepare(lab.root)


def test_nonfinite_metadata_in_both_inputs_does_not_escape(lab):
    lab.cases[OFF]["length_scale"] = lab.batches["tune"][0][OFF]["length_scale"] = (
        math.nan
    )
    with pytest.raises(Invalid, match="^ac991_case$"):
        study.prepare(lab.root)


def test_malformed_events_rejected_before_accessing_their_fields(lab):
    event = lab.batches["tune"][1]["normal"][OFF]
    event["clips"] = [None]
    with pytest.raises(Invalid, match="^ac991_events$"):
        study.prepare(lab.root)
    event["clips"] = []
    del event["frames"]
    with pytest.raises(Invalid, match="^ac991_events$"):
        study.prepare(lab.root)

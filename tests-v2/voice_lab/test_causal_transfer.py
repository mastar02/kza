"""FT57-B. Only fabricated waves, frame peaks and FJ1 test annotations."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import causal_transfer as t
from experiment import Invalid
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from test_journey_crops import _file, _pcm, FRAMES

F = t.voice.FRAME
RUNS = {
    0: (38, {8, 9, 17, 18}),
    1: (40, {3, 4, 34, 35}),
    2: (81, set(range(81))),
}


def _scores(i):
    n, hits = RUNS.get(i, (1, set()))
    return [0.5 if j in hits else 0.125 for j in range(n)]


def _wave(i):
    # The integer staircase identifies each frame and wave without annotations.
    n, _ = RUNS.get(i, (1, set()))
    blocks = np.arange(i + 1, i + 1 + n, dtype="<f4")
    return np.repeat(blocks / np.float32(32768), F)


@pytest.fixture(scope="module")
def cases():
    rows = [r for split in t.fj.SPLITS for r in _manifest(split)]
    bank, _ = t.fj._matrix(rows)
    # Keep the full schedule. Most rows need just one frame in this double.
    for i, case in enumerate(bank.values()):
        case.update(samples=len(_scores(i)) * F, onset=1, end=2)
    return bank


@pytest.fixture
def lab(tmp_path, cases, monkeypatch):
    root = tmp_path.resolve()
    order = {k: i for i, k in enumerate(cases)}
    seen = []

    def tracks(path, case, scene):
        assert (path, scene) == (root, "solo")
        return {"escritorio": (_wave(order[case["id"]]), 0)}

    class Reader:
        def __init__(self, models):
            assert models == root / "assets" / "models"

        def peaks(self, wave):
            assert wave.dtype == np.dtype("<f4") and not wave.flags.writeable
            i = int(wave[0] * 32768) - 1
            seen.append(i)
            return tuple(_scores(i))

    monkeypatch.setattr(t.journey, "bank", lambda path: cases)
    monkeypatch.setattr(t.crops, "_tracks", tracks)
    monkeypatch.setattr(t.voice, "Reader", Reader)
    monkeypatch.setattr(t.exp, "source", lambda: {"git": "1" * 40})
    return root, seen


def test_forward_reverse_all_crops_and_pinned_reconstruction(lab, cases, capsys):
    root, seen = lab
    seal, actual, scores, pcm, columns = t.load(root, None)
    assert actual is cases and list(columns) == ["short", "pause"]
    schedule = list(range(1204))
    assert seen == schedule + schedule[::-1]
    assert scores == [_scores(i) for i in schedule]
    expected = {
        "short": [[(5, 12, True), (14, 21, True)], [(0, 7, True), (31, 40, False)]],
        "pause": [[(2, 23, True)], [(0, 9, True), (28, 40, False)]],
    }
    order = {}
    for i in schedule:
        for name, column in columns.items():
            assert len(column) == 1204
            parts = expected[name][i] if i < 2 else [(0, 80, False)] if i == 2 else []
            assert len(column[i]) == len(parts)
            for item, (lo, hi, closed) in zip(column[i], parts, strict=True):
                original = _wave(i)[lo * F : hi * F].tobytes()
                key = sha(original)
                assert item == dict(start=lo * F, end=hi * F, closed=closed, key=key)
                assert pcm[key].tobytes() == original and not pcm[key].flags.writeable
                order[key] = None
    assert list(pcm) == list(order) and len(pcm) == 8

    folder = root / "ft57-transfer"
    bodies = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert set(bodies) == {"scores.json", "columns.json", "counts.json", "index.json"}
    assert seal == sha(bodies["index.json"])
    index = json.loads(bodies["index.json"])
    assert index["synthetic_only"] and not index["production_authorized_by_report"]
    assert index["pcm_order"] == sha(encode(list(pcm)))
    assert index["matrix"] == t.journey.MATRIX
    assert index["ledger"] == sha(encode(list(cases.items())))
    assert index["source"]["git"] == "1" * 40
    assert index["source"]["vad"] == t.voice._worker()._MODEL_SHA
    assert index["source"]["files"]["causal_transfer"] == sha(
        Path(t.__file__).read_bytes()
    )
    assert index["files"] == {k: sha(bodies[k]) for k in t.BODIES}
    assert json.loads(bodies["scores.json"]) == {"scores": scores}
    assert json.loads(bodies["columns.json"]) == columns
    counts = json.loads(bodies["counts.json"])
    assert counts["short"]["all"] == dict(
        waves=1204, present=3, absent=1201, intervals=5, closed=3, uncertain=2
    )
    assert counts["pause"]["all"]["intervals"] == 4
    assert counts["short"]["by_split"]["guard"]["absent"] == 576
    assert {k: c["waves"] for k, c in counts["pause"]["by_cohort"].items()} == t.COHORTS
    first = next(iter(actual.values()))
    for raw in bodies.values():
        assert (
            first["id"].encode() not in raw and encode(first["text"]).strip() not in raw
        )

    with patch.object(t.voice, "Reader", side_effect=AssertionError):
        pin, restored, replay, other, restored_columns = t.load(root, seal)
        assert pin == seal and list(restored) == list(actual)
        assert (
            replay == scores
            and restored_columns == columns
            and list(other) == list(pcm)
        )
        assert t.main([str(root), "--verify", seal]) == 0
        assert capsys.readouterr().out == seal + "\n"
        with pytest.raises(Invalid, match="exists"):
            t.load(root, None)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == bodies


def test_actual_fj1_solo_snapshot_and_tampering(tmp_path):
    root = tmp_path.resolve()
    (root / "tune").mkdir()
    row = _file(root)
    wave = t._wave(root, row)
    assert wave.tobytes() == _pcm(FRAMES)
    with pytest.raises(Invalid):
        t._wave(root, dict(row, samples=row["samples"] - F))
    for wrong in ({"living": (wave, 0)}, {"escritorio": (wave, F)}):
        with patch.object(t.crops, "_tracks", return_value=wrong):
            with pytest.raises(Invalid, match="ft57b_(room|track)"):
                t._wave(root, row)
    path = root / row["split"] / (row["id"] + ".wav")
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(Invalid):
        t._wave(root, row)


def test_drift_and_mutations_cannot_replace_forward_or_create_receipt(lab, cases):
    root, _ = lab
    few = dict(list(cases.items())[:2])
    reverse = _scores(1)
    reverse[0] = 0.25  # Same intervals, different underlying CPU result.
    with patch.object(t.voice, "Reader") as reader:
        reader.return_value.peaks.side_effect = [_scores(0), _scores(1), reverse]
        with pytest.raises(Invalid, match="nondeterministic"):
            t._views(root, few, None)

        def mutate(wave):
            wave.flags.writeable = True
            wave[0] = 0.0
            return _scores(0)

        reader.return_value.peaks.side_effect = mutate
        with pytest.raises(Invalid, match="mutation"):
            t.load(root, None)
    with patch.object(
        t.journey, "bank", side_effect=[cases, dict(reversed(cases.items()))]
    ):
        with pytest.raises(Invalid, match="drift"):
            t.load(root, None)
    with patch.object(t, "_source", side_effect=[{"git": "1"}, {"git": "2"}]):
        with pytest.raises(Invalid, match="drift"):
            t.load(root, None)
    assert not (root / t.FOLDER).exists()


@pytest.mark.parametrize(
    "value", [True, 1, -0.1, 1.01, float("nan"), float("inf"), 0.5 - 1e-12]
)
def test_reject_non_worker_values_before_reopening_any_wave(value):
    with patch.object(t.crops, "_tracks", side_effect=AssertionError):
        with pytest.raises(Invalid, match="scores"):
            t._views(
                Path("/unused"),
                {0: {"samples": F}, 1: {"samples": F}},
                [[0.0], [value]],
            )


def test_reject_incomplete_population_or_columns(cases):
    key, second = list(cases)[:2]
    for field in ("id", "cohort", "sha256"):
        corruption = cases[second][field] if field != "cohort" else "control"
        bad = {**cases, key: {**cases[key], field: corruption}}
        with pytest.raises(Invalid, match="population"):
            t._ledger(bad)
    with pytest.raises(Invalid, match="population"):
        t._ledger({key: cases[key]})
    for column in ([], [None], [[0.0]], [tuple(_scores(0))]):
        with pytest.raises(Invalid):
            t._views(Path("/unused"), {key: cases[key]}, column)


def test_verify_checks_all_bodies_before_use_and_recomputes_them(lab, cases, capsys):
    root, _ = lab
    seal = t.load(root, None)[0]
    folder = root / t.FOLDER
    with patch.object(t, "_views", side_effect=AssertionError):
        for wrong in ("", seal.upper(), "0" * 64, 42):
            with pytest.raises(Invalid):
                t.load(root, wrong)
        for name in (t.INDEX, *t.BODIES):
            p = folder / name
            original = p.read_bytes()
            p.write_bytes(original + b" ")
            with pytest.raises(Invalid):
                t.load(root, seal)
            p.write_bytes(original)
        linked = folder / "scores.json"
        sibling = root / "alias"
        sibling.hardlink_to(linked)
        with pytest.raises(Invalid):
            t.load(root, seal)
        sibling.unlink()
        with patch.object(
            t.journey, "bank", return_value=dict(reversed(cases.items()))
        ):
            with pytest.raises(Invalid, match="identity"):
                t.load(root, seal)
        with patch.object(t, "_source", return_value={}):
            with pytest.raises(Invalid, match="identity"):
                t.load(root, seal)
        extra = folder / "extra"
        extra.write_bytes(b"unexpected")
        assert t.main([str(root), "--verify", seal]) == 2
        assert capsys.readouterr().err == '{"error":"ft57b_invalid"}\n'
        extra.unlink()

    index = folder / t.INDEX
    scores = folder / "scores.json"
    original = scores.read_bytes()
    signed = json.loads(index.read_bytes())
    # Null must never switch verification into fresh acquisition.
    with patch.object(t.voice, "Reader", side_effect=AssertionError):
        for bogus in (
            b'{"scores":[],"scores":[]}\n',
            encode({"scores": None}),
            encode({"scores": []}),
        ):
            scores.write_bytes(bogus)
            signed["files"][scores.name] = sha(bogus)
            index.write_bytes(encode(signed))
            with pytest.raises(Invalid):
                t.load(root, sha(index.read_bytes()))
    scores.write_bytes(original)
    signed["files"][scores.name] = sha(original)
    index.write_bytes(encode(signed))
    assert sha(index.read_bytes()) == seal

    columns = folder / "columns.json"
    body = json.loads(columns.read_bytes())
    body["short"][1].pop()  # Even an uncertain later clip must be accounted for.
    columns.write_bytes(encode(body))
    forged = json.loads(index.read_bytes())
    forged["files"][columns.name] = sha(columns.read_bytes())
    index.write_bytes(encode(forged))
    with pytest.raises(Invalid):
        t.load(root, sha(index.read_bytes()))

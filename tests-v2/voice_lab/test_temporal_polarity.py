"""VP3. Generated tones, low-dimensional centroids and VP1-S test doubles only."""

from copy import deepcopy
import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

import temporal_polarity as lab
from experiment import Invalid
from temporal_polarity import dtw, fit
from test_polarity_probe import training
from test_polarity_score import sealed as sealed


def tone(reverse=False):
    notes = np.array([260, 550, 340, 950])
    if reverse:
        notes = notes[::-1]
    signal = (
        np.sin(np.arange(1600) * notes[:, None] * np.pi / 8000).astype("<f4").ravel()
    )
    return lab.inputs.enc.signal_digest(signal), signal


def scalar(x, y):
    """Deliberately slow reference independent of the two-row recurrence."""
    d = np.full((41, 41), np.inf)
    d[0, 0] = 0
    for i, j in product(range(40), repeat=2):
        if abs(i - j) <= 7:
            cost = np.mean((x[i] - y[j]) ** 2) * (2 - (i + j) / 78)
            d[i + 1, j + 1] = cost + min(
                d[i, j], d[i, j + 1] + 0.05, d[i + 1, j] + 0.05
            )
    return round(d[-1, -1] / 40, 8)


def test_pcm_identity_silence_and_tone_order():
    pin, pcm = tone()
    original = pcm.copy()
    x = dtw.transform(pcm, pin)
    np.testing.assert_array_equal(pcm, original)
    opposite, y = tone(True)
    z = dtw.transform(y, opposite)
    silence = np.zeros(1600, dtype="<f4")
    zero = dtw.transform(silence, lab.inputs.enc.signal_digest(silence))
    assert zero.shape == (40, 32) and not zero.any()
    result = dtw.Prototypes(np.array([x, z, zero])).distances(x)
    assert result[0] == 0 and result[1] > 0 and result[2] > 0
    assert result.tolist() == [scalar(x, c) for c in (x, z, zero)]
    with pytest.raises(Invalid, match="vp3_signal"):
        dtw.transform(pcm, opposite)
    pcm[0] = np.nan
    with pytest.raises(Invalid):
        dtw.transform(pcm, pin)


def test_weighted_clock_preserves_every_frame_and_dct_is_orthonormal():
    signals = np.arange(33, dtype=float).reshape(-1, 3)
    weights = np.linspace(0.05, 1.0, len(signals))
    pooled = dtw._pool(signals, weights)
    np.testing.assert_allclose(
        pooled.mean(0), np.average(signals, weights=weights, axis=0)
    )
    np.testing.assert_allclose(dtw.DCT.T @ dtw.DCT, np.eye(16), atol=1e-14)
    np.testing.assert_allclose(dtw.MEL.sum(0), np.ones(32))


def test_band_and_endpoints_are_not_a_subsequence_search():
    x = np.zeros((40, 32))
    x[7:14] = 1
    y = np.roll(x, 12, axis=0)
    z = x.copy()
    z[-1] = 1
    distances = dtw.Prototypes(np.array([y, z])).distances(x)
    assert all(distances > 0)
    assert distances.tolist() == [scalar(x, c) for c in (y, z)]


def test_ninth_neighbour_not_all_prototypes_and_abstention():
    labels = np.repeat(fit.LABELS, 12)
    d = np.arange(36, dtype=float)[None, :]
    before = fit.descriptors(d, labels)
    np.testing.assert_array_equal(before, fit.descriptors(d[:, ::-1], labels[::-1]))
    d[0, 9] = 120
    np.testing.assert_array_equal(before, fit.descriptors(d, labels))
    d[0, 8] += 1
    assert not np.array_equal(before, fit.descriptors(d, labels))
    with pytest.raises(Invalid, match="few_prototypes"):
        fit.descriptors(d[:, 4:], labels[4:])
    assert fit.decisions(
        np.array([[0.90, 0.05, 0.05], [0.1, 0.899, 0.001], [0.1, 0.19, 0.71]])
    ) == dict(n=3, emitted=1, reject_winner=1, low_confidence=1)


def test_nested_fit_never_reads_excluded_voice_or_same_voice_destination():
    grid = list(product(fit.LABELS, range(3), range(3), range(4)))
    labels = np.array([r[0] for r in grid])
    voices = np.array([r[1] for r in grid])
    destinations = np.array([r[2] for r in grid])
    groups = dict(voice=voices, destination=destinations)
    active = np.flatnonzero(voices != 1)
    distances = 0.1 + (labels[:, None] != labels)
    # Poison every outer holdout cell and all references that must be
    # absent from both inner splits. Any leakage breaks calibration.
    distances[voices == 1] = np.nan
    distances[:, voices == 1] = np.nan
    distances[(voices[:, None] == voices) & (destinations[:, None] == destinations)] = (
        np.nan
    )
    model = fit.calibrate(distances, labels, active, groups)
    scored = model.predict(0.1 + (np.array(fit.LABELS)[:, None] != labels[active]))
    assert np.all(np.diag(scored) >= 0.90)
    np.testing.assert_allclose(scored.sum(1), 1.0)
    assert model.evidence()["out_of_fold"] == 2 * len(active)


def test_six_folds_and_fixed_design():
    meta = training()
    labels = np.array([m[0] for m in meta])
    distances = (labels[:, None] != labels).astype(float)
    _, info = fit.train(distances, meta)
    assert info["final"]["train"] == 2160 and info["final"]["out_of_fold"] == 4320
    assert len(info["folds"]) == 6
    for fold in info["folds"].values():
        assert fold["train"] == 1440 and fold["decisions"]["n"] == 720
        assert sum(fold["matrix"][k][k] for k in fit.LABELS) == 720
    distances[2, 3] += 1
    with pytest.raises(Invalid, match="training_matrix"):
        fit.train(distances, meta)


def test_order_and_duplicates_across_observations():
    a, b = tone(), tone(True)
    refs = {"test": ([dict(pcm_f32le_sha256=b[0], samples=len(b[1]))] * 2, None)}
    assert len(lab._bound_observations([a, b, b], 1, refs)) == 1
    with pytest.raises(Invalid):
        lab._bound_observations([b, b, b], 1, refs)
    with pytest.raises(Invalid):
        lab._bound_observations([a, b, a], 1, refs)
    with pytest.raises(Invalid):
        lab._bound_observations([a, b, (b[0], a[1])], 1, refs)


@pytest.fixture
def simulation(request, tmp_path, monkeypatch):
    predictions, refs = request.getfixturevalue("sealed")
    root = tmp_path.resolve()
    training_dir = root / "rc34vp1-training"
    training_dir.mkdir()
    out = root / "vp3-synthetic"
    args = SimpleNamespace(
        root=root, training=training_dir, output=out, command="run", pin=None
    )
    hashes = [a["pcm_f32le_sha256"] for rows, _ in refs.values() for a in rows]
    items = [(str(i), None) for i in range(2160)] + [
        (h, SimpleNamespace(size=12800, pin=h)) for h in hashes
    ]
    info = dict(
        source=dict(git="c" * 40),
        training_run=lab.BANK,
        training_sha256="a" * 64,
        inventory_sha256="b" * 64,
        reference_pins=lab.inputs.inv.PINS,
        packages={},
        cpu="stub",
        python="stub",
    )

    def inventory(where, folder, pin, progress):
        assert where == root and folder == training_dir and pin == lab.BANK
        return items, training(), refs, info

    monkeypatch.setattr(lab.inputs, "inventory", inventory)
    monkeypatch.setattr(lab.inputs.enc, "signal_digest", lambda value: value.pin)

    def order(items, labels, obs, refs, tag, progress):
        assert len(items) == 3137 and len(obs) == 905
        elapsed = {k: 1 for k in lab.STAGES}
        timing = dict(
            **elapsed,
            queries_ns=[10] * 905,
            peak_rss_mib=30.0,
            wall_ns=9100,
            cpu_ns=9000,
        )
        return (
            predictions,
            dict(predictions_sha256=lab.fingerprint(predictions)),
            lab.fingerprint(tag),
            timing,
        )

    monkeypatch.setattr(lab, "one_order", order)
    return args


def test_recompute_977_and_reject_altered_timings_or_results(simulation):
    args = simulation
    pin = lab.run(args, {})
    document = lab._read(args.output, pin)
    assert document["report"]["unique_pcm"] == 905
    assert document["report"]["threshold"] == 0.90
    assert document["report"]["off_first_gains"] == dict(tune=1, holdout=1)
    assert document["actions_measured"] is False
    assert not document["production_authorized_by_report"]
    with pytest.raises(Invalid, match="existing"):
        lab.run(args, {})
    args.command, args.pin = "verify", pin
    assert lab.run(args, {}) == pin
    for field in ("report", "costs"):
        data = deepcopy(document)
        if field == "report":
            data["report"]["off_first_gains"]["tune"] = 100
        else:
            data["costs"]["reverse"]["queries_ns"][5] = True
        path = args.output / "run.json"
        path.write_bytes(json.dumps(data).encode())
        args.pin = lab.exp.digest(path)
        with pytest.raises(Invalid):
            lab.run(args, {})


def test_changed_reverse_predictions_prevent_publish(simulation, monkeypatch):
    compute = lab.one_order

    def drift(*args):
        p, e, o, t = compute(*args)
        if args[-2] == "reverse":
            e["fault"] = True
        return p, e, o, t

    monkeypatch.setattr(lab, "one_order", drift)
    with pytest.raises(Invalid, match="vp3_order_drift"):
        lab.run(simulation, {})
    assert not simulation.output.exists()


def test_source_drift_prevents_publication(simulation, monkeypatch):
    previous = lab.inputs.inventory
    calls = iter(["1" * 40, "2" * 40])

    def inventory(*args):
        items, labels, refs, info = previous(*args)
        return items, labels, refs, dict(info, source=dict(git=next(calls)))

    monkeypatch.setattr(lab.inputs, "inventory", inventory)
    with pytest.raises(Invalid, match="vp3_drift"):
        lab.run(simulation, {})
    assert not simulation.output.exists()


def test_reverse_execution_restores_physical_distances(monkeypatch):
    a, b = tone(), tone(True)
    zero = np.zeros(1600, dtype="<f4")
    c = (lab.inputs.enc.signal_digest(zero), zero)
    train = [a, b, c]
    queries = []
    for level in (0.1, 0.2):
        x = a[1] * level
        queries.append((lab.inputs.enc.signal_digest(x), x))
    anchors = [
        dict(id="test", clip=i, pcm_f32le_sha256=p) for i, (p, _) in enumerate(queries)
    ]

    def train_model(distances, metadata):
        assert np.array_equal(distances, distances.T)

        def predict(d):
            p = np.exp(-d)
            return p / p.sum()

        return SimpleNamespace(predict=predict), dict(train=fit.digest(distances))

    monkeypatch.setattr(lab.fit, "train", train_model)
    args = (train + queries, fit.LABELS, queries, {"trial": (anchors, None)})
    forward, info, first, _ = lab.one_order(*args, "forward", {})
    reverse, again, second, _ = lab.one_order(*args, "reverse", {})
    assert forward == reverse and info == again and first != second
    assert first == lab.fingerprint([p for p, _ in train + queries])
    assert second == lab.fingerprint([p for p, _ in train[::-1] + queries[::-1]])

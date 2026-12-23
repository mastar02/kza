"""KS819. Synthetic design, independent primal oracle and split checks."""

from dataclasses import FrozenInstanceError, replace
import json

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import ssl_probe as ridge


@pytest.mark.parametrize("n", [7, 20])
def test_dual_matches_weighted_primal_without_intercept(n):
    rng = np.random.default_rng(819)
    x = rng.standard_normal((n, 6, 2), dtype=np.float32)
    x[-1] = x[0]  # singular unregularized Gram, with opposing labels
    y = np.ones(n)
    y[[0, 2, 3]] = -1
    raw = x.tobytes()
    params = ridge._solve(x, y)
    assert params == ridge._solve(x, y) and x.tobytes() == raw

    rows = x.reshape(n, 12).astype(np.float64)
    mu = rows.mean(axis=0)
    a = rows - mu
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    w = np.diag(np.where(y < 0, 2.0, 1.0))
    beta = np.linalg.solve(a.T @ w @ a + 0.25 * np.eye(12), a.T @ w @ y)
    actual_mean, coef = np.frombuffer(params, "<f8").reshape(2, 12)
    np.testing.assert_array_equal(actual_mean, mu)
    np.testing.assert_allclose(coef, beta, atol=1e-12, rtol=1e-12)

    out = rng.standard_normal((5, 6, 2), dtype=np.float32)
    delta = out.reshape(5, 12) - mu
    expected = (delta @ beta) / np.linalg.norm(delta, axis=1)
    np.testing.assert_allclose(
        ridge._scores(params, out), expected, atol=1e-12, rtol=1e-12
    )


@pytest.mark.parametrize("width", [768, 1024])
def test_exact_row_scores_for_both_widths_and_immutable_weights(width):
    rng = np.random.default_rng(119)
    x = rng.standard_normal((5, 6, width), dtype=np.float32)
    params = ridge._solve(x, np.array([-1.0, 1.0, 1.0, -1.0, 1.0]))
    probe = ridge._Probe(params, 0.5, 0.1)
    before = probe.digest()
    batch = ridge._scores(params, x)
    for vector, expected in zip(x, batch, strict=True):
        s = probe.score(vector)
        assert type(s) is float and s == expected
    copy = x[0].copy()
    x.fill(0)
    assert probe.score(copy) == batch[0] and probe.digest() == before
    with pytest.raises(FrozenInstanceError):
        probe.cut = 0
    with pytest.raises(ValueError):
        np.frombuffer(probe._params, "<f8").flags.writeable = True
    assert replace(probe, loose=0.0).digest() != before
    assert replace(probe, cut=0.6).digest() != before

    for bad in (
        None,
        copy[0],
        copy[:5],
        copy[:, :-1],
        copy.astype(float),
        np.full_like(copy, np.nan),
        np.full_like(copy, np.inf),
    ):
        with pytest.raises(Invalid, match="^ks819_vectors$"):
            probe.score(bad)


def test_zero_norm_never_becomes_a_score():
    y = np.array([-1.0, 1.0, 1.0])
    x = np.array([[0], [1], [2]], dtype=np.float32)
    with pytest.raises(Invalid, match="^ks819_norm$"):
        ridge._solve(x, y)
    params = ridge._solve(x[::2], y[::2])
    with pytest.raises(Invalid, match="^ks819_norm$"):
        ridge._scores(params, x[1:2])


@pytest.mark.parametrize("error", [False, True])
def test_failed_or_nonfinite_solve_does_not_yield_a_probe(monkeypatch, error):
    def broken(gram, y):
        if error:
            raise np.linalg.LinAlgError("canary")
        return np.full_like(y, np.inf)

    monkeypatch.setattr(np.linalg, "solve", broken)
    with pytest.raises(Invalid, match="^ks819_solve$"):
        ridge._solve(np.eye(2, dtype=np.float32), np.array([-1.0, 1.0]))


def test_control_order_statistic_counts_ties_and_missing_predictions():
    controls = np.arange(2916) < 972
    scores = np.where(controls, -2.0, 100.0)
    assert ridge._cuts(scores, controls) == (0.0, 0.0)
    scores[:9] = 0.5
    assert ridge._cuts(scores, controls) == (0.5, 0.0)
    scores[9:13] = 0.25
    cut, loose = ridge._cuts(scores, controls)
    assert (cut, loose) == (0.5, 0.25)
    assert sum(scores[controls] > cut) == 0
    assert sum(scores[controls] > loose) == 9
    with pytest.raises(Invalid, match="^ks819_coverage$"):
        ridge._cuts(scores, ~controls)
    scores[-1] = np.nan
    with pytest.raises(Invalid, match="^ks819_coverage$"):
        ridge._cuts(scores, controls)


@pytest.fixture(scope="module")
def training():
    return [
        (e, b"unused", [])
        for e in ridge.reference._catalog()
        if e.line.group not in (0, 7, 14, 21, 28, 35)
    ]


def test_only_complete_strata_of_authenticated_training_rows(training):
    e = training[0][0]
    for bad, code in (
        (training[:-1], "population"),
        (training + training[:1], "population"),
        ([training[1], *training[1:]], "strata"),
        ([(e, b""), *training[1:]], "row"),
    ):
        with pytest.raises(Invalid, match=f"^ks819_{code}$"):
            ridge.fit(bad, None)
    for entry, code in (
        (replace(e, voice=True), "row"),
        (replace(e, line=replace(e.line, group=float(e.line.group))), "row"),
        (replace(e, profile="other"), "strata"),
        (replace(e, line=replace(e.line, group=7)), "strata"),
        (replace(e, line=replace(e.line, role="other")), "strata"),
    ):
        with pytest.raises(Invalid, match=f"^ks819_{code}$"):
            ridge.fit([(entry, b"", []), *training[1:]], None)


@pytest.mark.parametrize("fault", ["omitted", "duplicate", "voice", "family"])
def test_each_split_is_checked_before_solving(training, monkeypatch, fault):
    original = ridge.reference._folds

    def tamper(voice, family, rows):
        splits = list(original(voice, family, rows))
        train, test = splits[-1]
        if fault == "omitted":
            return splits[:-1]
        if fault == "duplicate":
            test[-1] = test[0]
        else:
            same_v = voice == voice[test[0]]
            same_f = family == family[test[0]]
            shared = same_v & ~same_f if fault == "voice" else same_f & ~same_v
            train[-1] = rows[shared][0]
        return splits

    monkeypatch.setattr(ridge.reference, "_folds", tamper)
    reason = "folds" if fault == "omitted" else "split"
    with pytest.raises(Invalid, match=f"^ks819_{reason}$"):
        ridge.fit(training, None)


def test_fit_rejects_wrong_count_width_layout_and_nonfinite(training):
    shape = (2916, 6, 768)
    for bad in (
        None,
        np.broadcast_to(np.float32(1.0), (2915, 6, 768)),
        np.broadcast_to(np.float32(1.0), (2916, 768, 6)),
        np.broadcast_to(np.float32(1.0), (2916, 6, 2)),
        np.broadcast_to(1.0, shape),
        np.broadcast_to(np.float32(np.nan), shape),
        np.broadcast_to(np.float32(np.inf), shape),
    ):
        with pytest.raises(Invalid, match="^ks819_vectors$"):
            ridge.fit(training, bad)


def test_nine_folds_labels_seals_and_final_refit(training, monkeypatch):
    # Preserve the real dimensions without solving a large system on the Mac.
    # The synthetic coordinate identifies rows entering the test double.
    cells = [(e.voice, e.line.group, e.profile, e.line.role) for e, _, _ in training]
    voices, groups, _, roles = zip(*cells, strict=True)
    families = [i for i in range(60) if i not in (0, 7, 14, 21, 28, 35)]
    f = np.array([families.index(g) % 3 for g in groups])
    v = np.array(voices)
    negative = np.isin(roles, ("bare", "quote", "rival"))
    labels = np.where(negative, -1.0, 1.0)
    raw = np.zeros((2916, 6, 1), np.float32)
    raw[:, 0, 0] = np.arange(1, 2917)
    raw[:, 1, 0] = 1
    x = np.broadcast_to(raw, (2916, 6, 768))
    calls = []

    def model(k):
        params = np.zeros((2, 6, 768), dtype="<f8")
        params[1, 0, 0] = k
        return params.tobytes()

    def solve(rows, y):
        observed = rows[:, 0, 0].astype(int) - 1
        np.testing.assert_array_equal(y, labels[observed])
        calls.append(observed)
        return model(len(calls))

    monkeypatch.setattr(ridge, "_solve", solve)
    probe, report = ridge.fit(training, x)
    assert len(calls) == 10 and len(report["folds"]) == 9
    assert (report["n"], report["positives"], report["controls"]) == (2916, 1944, 972)
    assert report["width"] == 768
    np.testing.assert_array_equal(calls[-1], np.arange(2916))
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    scaled = raw[:, 0, 0].astype(np.float64)
    scaled /= np.sqrt(768 * (scaled**2 + 1))
    scores = np.full(2916, np.nan)
    records = []
    for i, fold in enumerate(report["folds"]):
        a, b = divmod(i, 3)
        train = np.flatnonzero((v != a) & (f != b))
        test = np.flatnonzero((v == a) & (f == b))
        np.testing.assert_array_equal(calls[i], train)
        assert np.isnan(scores[test]).all()
        scores[test] = (i + 1) * scaled[test]
        record = dict(
            voice=a,
            family=b,
            train=1296,
            test=324,
            indices_sha256=sha(encode([train.tolist(), test.tolist()])),
        )
        records.append(record)
        assert fold == dict(**record, model_sha256=sha(model(i + 1)))
    assert np.isfinite(scores).all()
    assert report["partitions_sha256"] == sha(encode([cells, records]))
    assert report["oof_sha256"] == sha(scores.astype("<f8").tobytes())
    assert report["model_sha256"] == probe.digest()
    assert probe.score(x[3]) == scaled[3] * 10
    assert probe.cut == report["cut"] == max(scores[negative])
    assert probe.loose == report["loose"] == sorted(scores[negative])[-10]
    for role in set(roles):
        values = scores[np.asarray(roles) == role]
        assert report["by_role"][role] == dict(
            n=324,
            strict=int((values > probe.cut).sum()),
            loose=int((values > probe.loose).sum()),
        )

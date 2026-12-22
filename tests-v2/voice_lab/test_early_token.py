"""WK276-D tests with invented PCM and sentinel rows. No fitted artifacts."""

from pathlib import Path

import numpy as np
import pytest

import early_token as et
from experiment import Invalid
from hybrid_run import encode, sha

FRAME = 1280
STEP = 320


def _pulse(start=0, seed=11, blocks=16):
    q = np.zeros(blocks * FRAME, dtype="<i2")
    q[start * STEP :] = np.random.default_rng(seed).integers(
        -4000, 4001, len(q) - start * STEP
    )
    return np.frombuffer((q.astype("<f4") / 32768).tobytes(), "<f4")


def _constant(cut):
    weights = np.zeros(289)
    weights[-1] = 4
    return et.Model(weights, cut)


@pytest.mark.parametrize("start", [0, 1, 2, 3, 4, 31, 259])
def test_prefix_exact_every_closure_and_inert_after_first(start):
    pcm = _pulse(start, blocks=20 + start // 4)
    saved = pcm.tobytes()
    model = et.Model(np.random.default_rng(13).normal(size=289), 0.0)
    scores, hit = model.scan(pcm)
    tick = (start + 35) // 4
    assert scores.dtype == np.float64 and scores.shape == (len(pcm) // FRAME,)
    assert np.isfinite(scores).all() and hit == (tick if scores[tick - 1] > 0 else None)
    assert np.flatnonzero(scores != -1).tolist() == [tick - 1]
    for n in range(1, len(scores) + 1):
        prefix, first = model.scan(pcm[: n * FRAME])
        assert prefix.tobytes() == scores[:n].tobytes()
        assert first == (hit if n >= tick else None)
    # Even within the closing block, the unused steps are outside the feature.
    changed = pcm.copy()
    changed[(start + 32) * STEP :] = 0
    assert model.scores(changed).tobytes() == scores.tobytes()
    assert pcm.tobytes() == saved and not pcm.flags.writeable


def test_gate_across_blocks_short_windows_and_tie():
    pcm = np.zeros((40, STEP), dtype="<f4")
    pcm[0] = 99 / 32768
    pcm[1:] = -98 / 32768
    model = _constant(0.0)
    assert model.first(pcm.ravel()) is None
    pcm[3:5] = -99 / 32768
    assert model.first(pcm[:32].ravel()) is None
    assert model.first(pcm[:36].ravel()) == 9
    assert _constant(1.0).scan(pcm.ravel())[0][8] == 0.0
    assert _constant(1.0).first(pcm.ravel()) is None
    assert _constant(np.nextafter(1.0, 0.0).item()).first(pcm.ravel()) == 9
    np.testing.assert_array_equal(model.scores(np.zeros(150 * FRAME, "<f4")), -1.0)


def test_no_retry_after_a_rejected_attack_and_a_pause():
    first, second = _pulse(seed=2), _pulse(seed=5)
    a, b = (et._observe(pcm)[2] for pcm in (first, second))
    model = et.Model(b - a, 0.0)
    assert model.scores(first)[7] < 0 < model.scores(second)[7]
    compound = np.concatenate((first, np.zeros_like(first), second))
    scores, hit = model.scan(compound)
    assert hit is None and np.flatnonzero(scores != -1).tolist() == [7]


@pytest.mark.parametrize(
    "pcm",
    [
        None,
        [],
        np.ones(FRAME),
        np.zeros(0, "<f4"),
        np.zeros(FRAME - 1, "<f4"),
        np.zeros((2, FRAME), "<f4"),
        np.zeros(FRAME * 2, "<f4")[::2],
        *(np.full(FRAME, value, "<f4") for value in (np.inf, np.nan, -1.1, 1, 0.11)),
    ],
)
def test_invalid_input(pcm):
    with pytest.raises(Invalid, match="^mel_(pcm|not_pcm16)$"):
        _constant(0.0).scan(pcm)


def test_projection_changes_temporal_shape_not_stationary_colour():
    bands = np.random.default_rng(17).integers(0, 100, (32, 24))
    descriptor = et._descriptor(bands)
    np.testing.assert_allclose(
        et._descriptor(5 * bands + np.arange(24)), descriptor, atol=1e-14
    )
    assert descriptor[-1] == 0.25
    for j, length in enumerate((16, 24, 32)):
        block = descriptor[j * 96 : (j + 1) * 96].reshape(8, 12)
        ref = np.array(
            [
                [bands[a:b, 2 * f : 2 * f + 2].mean() for f in range(12)]
                for a, b in zip(
                    range(0, length, length // 8),
                    range(length // 8, length + 1, length // 8),
                    strict=True,
                )
            ]
        )
        ref -= ref.mean(axis=0)
        np.testing.assert_allclose(block, ref / np.linalg.norm(ref) / np.sqrt(3))
    constant = et._descriptor(np.ones((32, 24)))
    np.testing.assert_array_equal(constant[:-1], 0)


def test_anchors_only_gate_positive_gradient_and_not_inference():
    # The first audible step is at 1280. Exactly three quarters of a 5120
    # sample token are present. Move its far edge left by one sample.
    raw = (_pulse(4) * 32768).astype("<i2").tobytes()
    rows = [
        (None, raw, [(1, 0, 5120)]),
        (None, raw, [(1, 0, 5119)]),
        (None, raw, [(2, 0, 5119)]),
        (None, raw[: 2 * FRAME], [(3, 0, 100)]),
    ]
    x, observed, support = et._design(rows, np.array([0, 0, 1, 3]))
    np.testing.assert_array_equal(x[0], x[1])
    np.testing.assert_array_equal(x[0], x[2])
    assert observed.tolist() == [True, True, True, False]
    assert support.tolist() == [True, False, True, False]
    assert et._covered(0, (1, 6400, 11520))
    assert not et._covered(0, (1, 6400, 11521))


def test_estimator_closed_form_easy_case_and_no_missing_class():
    x = np.zeros((4, 289))
    x[:, 0] = [1, -1, -1, -1]
    weights = et._solve(x, np.arange(4))
    assert weights[0] == pytest.approx(1 / 1.001, abs=1e-12)
    np.testing.assert_array_equal(weights[1:], 0)
    with pytest.raises(Invalid, match="^wk276_support$"):
        et._solve(x[:3], np.arange(3))
    x = np.random.default_rng(17).normal(size=(4, 289)) / 25
    idx = [0, 1, 2, 3, 1, 1]
    np.testing.assert_allclose(
        et._solve(x[idx], np.array(idx)), et._solve(x, np.arange(4)), atol=1e-12
    )


def test_recipe_digest_freeze_and_input_binding():
    assert et._PLAN == sha(Path(et.__file__).with_name("EARLY_TOKEN.md").read_bytes())
    p = np.arange(289, dtype=float)
    model = et.Model(p, 0.0)
    digest = model.fingerprint()
    assert et.Model(p, 1.0).fingerprint() != digest
    p[0] += 1
    assert model.fingerprint() == digest and et.Model(p, 0.0).fingerprint() != digest
    with pytest.raises(ValueError):
        model._params.flags.writeable = True
    for bad in (np.ones(288), np.ones(289, "<f4"), np.full(289, np.nan)):
        with pytest.raises(Invalid, match="^wk276_model$"):
            et.Model(bad, 0.0)
    for bad in (True, -1.0, np.nan, np.inf):
        with pytest.raises(Invalid, match="^wk276_model$"):
            et.Model(p, bad)
    with pytest.raises(Invalid, match="^wk262_inventory$"):
        et.fit((), [])


def _training():
    # Invented frequency sweeps on three groups, all voices and both profiles.
    rows = []
    for i, e in enumerate(et.wk262._catalog()):
        if e.line.group not in (1, 2, 3):
            continue
        tokens = et.wk262.dec.labels(e)
        parts = [(tokens[0], 3840, 8960)] + [
            (token, 8960 + 640 * j, 9600 + 640 * j)
            for j, token in enumerate(tokens[1:])
        ]
        raw = np.random.default_rng(i).integers(-30, 31, 15359, dtype="<i2")
        pitches = [300, 1700, 500, 2400] if tokens[0] == 1 else [2400, 500, 1700, 300]
        hz = np.repeat(np.array(pitches) + 5 * e.voice, 1280)
        raw[3840:8960] += np.rint(
            2000 * np.sin(2 * np.pi * np.cumsum(hz) / 16000)
        ).astype("<i2")
        rows.append((e, raw.tobytes(), parts))
    return rows


def test_small_real_numerical_fit_including_final_padding():
    training = _training()
    model, report = et._calibrate(training)
    repeat, again = et._calibrate(training)
    assert (
        encode(report) == encode(again) and model.fingerprint() == repeat.fingerprint()
    )
    assert report["support"] == dict(
        used=162, no_window=0, initial_under_three_quarters=0
    )
    assert report["calibration"]["requests"] == dict(n=36, crossings=36)
    assert report["calibration"]["controls"] == dict(n=54, crossings=0)
    assert len(report["oof"]["folds"]) == 9
    for e, raw, parts in training:
        pcm = np.frombuffer(raw + b"\0\0", "<i2").astype("<f4") / 32768
        assert model.first(pcm) == (11 if parts[0][0] == 1 else None)
        assert (parts[0][0] != 1) == (e.line.role in ("bare", "quote", "rival"))


def test_full_inventory_and_all_nested_exclusions_with_blind_outlier(monkeypatch):
    # Use ten-byte sentinels to exercise the real ordering and duplicate checks.
    monkeypatch.setattr(et.wk262, "MARGIN", 0)
    monkeypatch.setattr(et.wk262, "LOW", 1)
    catalog = et.wk262._catalog()
    bank = tuple((e, (i + 1).to_bytes(10, "little")) for i, e in enumerate(catalog))
    spans = [
        [[t, j, j + 1] for j, t in enumerate(et.wk262.dec.labels(e))] for e in catalog
    ]
    hold = (0, 7, 14, 21, 28, 35)
    assert et.HOLD == hold
    groups = sorted(set(range(60)) - set(hold))
    expected = [e for e in catalog if e.line.group in groups]
    voice = np.array([e.voice for e in expected])
    family = np.array([groups.index(e.line.group) % 3 for e in expected])
    fits = []

    def design(rows, classes):
        assert [e for e, _, _ in rows] == expected
        assert np.bincount(classes).tolist() == [1944, 324, 324, 324]
        x = np.zeros((2916, 289))
        x[:, 0] = np.arange(len(rows))
        x[:, 1] = np.where(classes == 0, 10.0, 0.25)
        # One held voice x family contains all 36 high-scoring rivals.
        x[(voice == 2) & (family == 2) & (classes == 1), 1] = 3
        observed = np.ones(len(rows), dtype=bool)
        return x, observed, observed.copy()

    def solve(x, classes):
        fits.append(x[:, 0].astype(np.intp))
        weights = np.zeros(289)
        weights[1] = 1
        return weights

    monkeypatch.setattr(et, "_design", design)
    monkeypatch.setattr(et, "_solve", solve)
    model, report = et.fit(bank, spans)
    assert len(fits) == 9 + 36 + 1 and len(fits[-1]) == 2916
    for i in range(9):
        v, f = divmod(i, 3)
        outer = (voice != v) & (family != f)
        np.testing.assert_array_equal(fits[i], np.flatnonzero(outer))
        assert len(fits[i]) == 1296
        inner = fits[9 + 4 * i : 13 + 4 * i]
        assert all(len(rows) == 324 for rows in inner)
        assert sorted(np.concatenate(inner)) == np.flatnonzero(outer).tolist()
        for rows in inner:
            assert len(set(voice[rows])) == len(set(family[rows])) == 1
    assert report["model"] == dict(sha256=model.fingerprint(), parameter_bytes=2320)
    assert report["train"] == 2916 and report["held"] == 324
    assert report["protocol_sha256"] == et._PLAN
    assert (
        report["synthetic_only"] and report["production_authorized_by_report"] is False
    )
    assert report["independent_validation"] is False
    assert report["calibration"]["cut"] == model.cut == 3
    assert report["calibration"]["controls"] == dict(n=972, crossings=0)
    oof = report["oof"]
    assert [f["cut"] for f in oof["folds"]] == [
        3,
        3,
        0.25,
        3,
        3,
        0.25,
        0.25,
        0.25,
        0.25,
    ]
    assert oof["nested"]["controls"] == dict(n=972, crossings=36)
    assert oof["nested"]["requests"] == dict(n=648, crossings=648)
    assert [r["n"] for r in oof["upper_controls"]] == [36, 36, 972]
    assert oof["upper_controls"][0]["by_role"] == dict(rival=36, bare=0, quote=0)
    assert [c["controls"]["crossings"] for c in oof["curve"]] == [972, 0]
    with pytest.raises(Invalid, match="^wk262_order$"):
        et.fit((bank[1], bank[0], *bank[2:]), spans)
    with pytest.raises(Invalid, match="^wk262_duplicate$"):
        et.fit((bank[0], (catalog[1], bank[0][1]), *bank[2:]), spans)
    with pytest.raises(Invalid, match="^wk262_alignment$"):
        et.fit(bank, [None, *spans[1:]])


def test_missing_shots_and_misaligned_names_remain_in_denominators():
    rows = _training()
    absent = missed = False
    for i, (e, raw, parts) in enumerate(rows):
        if not absent and e.line.role == "bare":
            rows[i] = (e, bytes(len(raw)), parts)
            absent = True
        if not missed and e.line.role == "off":
            rows[i] = (e, raw, [(1, 0, 3840), *parts[1:]])
            missed = True
    _, report = et._calibrate(rows)
    assert report["support"] == dict(
        used=160, no_window=1, initial_under_three_quarters=1
    )
    for counts in (report["calibration"], report["oof"]["nested"]):
        assert counts["controls"]["n"] == 54
        assert counts["initial"]["n"] == 108
        assert counts["by_role"]["off"]["n"] == counts["by_role"]["bare"]["n"] == 18


def test_energetic_pair_can_straddle_blocks_and_consumes_no_later_blocks():
    def stream():
        yield np.repeat(np.array([0, 0, 0, 99], dtype=np.float32) / 32768, STEP)
        yield np.repeat(np.array([99, 0, 0, 0], dtype=np.float32) / 32768, STEP)
        pytest.fail("read past first energetic pair")

    assert et._attack(stream()) == 3


def test_fixed_role_masses_and_binary_agreement_between_batch_and_scan():
    # Orthogonal features reduce each fitted coefficient to an independent
    # scalar recurrence. Check the 128th iterate, not its asymptotic optimum.
    x = np.zeros((4, 289))
    x[:, :4] = np.eye(4)
    weights = et._solve(x, np.arange(4))

    def scalar(mass):
        old = value = 0.0
        for k in range(1, 129):
            extrapolated = value + (value - old) * (k - 1) / (k + 2)
            derivative = 0.001 * extrapolated - mass * max(0.0, 1 - extrapolated)
            old, value = value, extrapolated - derivative / 1.0635
        return value

    np.testing.assert_allclose(
        weights[:4],
        [scalar(0.5), -scalar(0.25), -scalar(0.125), -scalar(0.125)],
        rtol=0,
        atol=1e-13,
    )
    weights = np.random.default_rng(276).normal(size=289)
    signals = [_pulse(seed=i) for i in range(14)]
    matrix = np.stack([et._observe(p)[2] for p in signals])
    model = et.Model(weights, 0.0)
    expected = np.array([model.scores(p)[7] for p in signals])
    assert et._predict(matrix, weights).tobytes() == expected.tobytes()


@pytest.mark.parametrize("best", [-1.2, -1.0])
def test_ranking_uses_only_observed_windows_even_below_sentinel(monkeypatch, best):
    training = _training()

    def design(rows, classes):
        # Each voice x family retains one of each negative. The second
        # profile abstains, so fewer than 50 negative scores actually exist.
        present = np.array([e.profile == "near" for e, _, _ in rows]) | (classes == 0)
        x = np.zeros((len(rows), 289))
        x[:, 0] = np.array([0.25, best, -1.6, -2.0])[classes]
        return x, present, present.copy()

    def solve(x, classes):
        assert set(classes) == {0, 1, 2, 3}
        return np.eye(1, 289)[0]

    monkeypatch.setattr(et, "_design", design)
    monkeypatch.setattr(et, "_solve", solve)
    model, report = et._calibrate(training)
    oof = report["oof"]
    top = oof["upper_controls"]
    assert [v["margin"] for v in top] == [best, -1.6, -2.0]
    assert [v["n"] for v in top] == [9, 18, 27]
    assert [v["rank"] for v in top] == [1, 10, 50]
    assert top[0]["by_role"] == dict(rival=9, bare=0, quote=0)
    assert oof["controls_observed"] == oof["controls_no_window"] == 27
    assert model.cut == report["calibration"]["cut"] == 0.0
    assert all(f["cut"] == 0.0 for f in oof["folds"])
    for panel in [*oof["curve"], oof["nested"], report["calibration"]]:
        assert panel["controls"] == dict(n=54, crossings=0)
        assert panel["initial"] == dict(n=108, crossings=108)
        assert panel["requests"] == dict(n=36, crossings=36)


@pytest.mark.parametrize(
    "module,field,bad",
    [
        (et.mel, "FRAME", 640),
        (et.mel, "BANDS", 12),
        (et.wk262, "_NEGATIVE", ("quote", "bare", "rival")),
        (et.wk262, "_ROLES", (*et.wk262._ROLES[:-1], "unknown")),
    ],
)
def test_dependency_drift_precedes_inventory(monkeypatch, module, field, bad):
    monkeypatch.setattr(module, field, bad)
    with pytest.raises(Invalid, match="^wk276_dependencies$"):
        et.fit((), [])


@pytest.mark.parametrize("replacement", ["unknown", "rival", "off"])
def test_literal_roles_and_per_role_population_at_fit_boundary(
    monkeypatch, replacement
):
    from dataclasses import replace

    rows = [(e, None, None) for e in et.wk262._catalog() if e.line.group not in et.HOLD]
    i = next(i for i, (e, _, _) in enumerate(rows) if e.line.role == "on")
    e = rows[i][0]
    rows[i] = (replace(e, line=replace(e.line, role=replacement)), None, None)
    monkeypatch.setattr(et.wk262, "_checked", lambda *_: rows)
    monkeypatch.setattr(
        et, "_calibrate", lambda *_: pytest.fail("trained with invalid roles")
    )
    with pytest.raises(Invalid, match="^wk276_roles$"):
        et.fit((), [])


def test_zero_observed_controls_has_no_margin_to_rank():
    assert (
        et._ranking(
            np.full(3, -1.0), np.array(["rival", "bare", "quote"]), np.zeros(3, bool)
        )
        == []
    )

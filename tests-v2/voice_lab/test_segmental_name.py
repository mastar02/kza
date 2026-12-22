"""WK262-S synthetic controls. No recordings, fitted artifacts or evaluation inputs."""

from collections import Counter
from functools import cache
import json
from pathlib import Path

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha
import segmental_name as s


def _pcm(n, seed):
    raw = np.random.default_rng(seed).integers(-32768, 32768, n * 1280, dtype="<i2")
    x = raw.astype(np.float32) / np.float32(32768)
    x.flags.writeable = False
    return x


@pytest.mark.parametrize("n", [1, 2, 9, 17, 65, 130])
def test_every_prefix_including_half_is_byte_exact(n):
    x = _pcm(n, n)
    model = s.Model(np.random.default_rng(15).normal(size=(10, 49)), 0.0)
    all_scores, first = model.scan(x)
    assert all_scores.dtype == np.float64 and all_scores.shape == (n,)
    assert np.isfinite(all_scores).all() and not x.flags.writeable
    for k in range(1, n + 1):
        scores, hit = model.scan(x[: 1280 * k])
        assert scores.tobytes() == all_scores[:k].tobytes()
        assert hit == (first if first and first <= k else None)
    if n > 1:
        k = n // 2
        other = x.copy()
        other[k * 1280 :] = 0
        other.flags.writeable = False
        assert model.scores(other)[:k].tobytes() == all_scores[:k].tobytes()


def _constant_attack():
    params = np.zeros((10, 49))
    params[2:6, -1] = 1.0
    return s.Model(params, 4.0)


def test_strict_tie_first_only_and_silence_even_after_a_crossing():
    model = _constant_attack()
    x = _pcm(4, 3)
    assert model.first(x[:1280]) is None
    assert model.first(x) == 2
    np.testing.assert_array_equal(model.scores(x), [0, 4, 8, 12])
    silence = np.zeros_like(x)
    assert model.first(silence) is None
    np.testing.assert_array_equal(model.scores(silence), [-1] * 4)
    np.testing.assert_array_equal(model.scores(np.r_[x, silence])[-4:], [-1] * 4)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        np.zeros(1280),
        np.zeros(1280, bool),
        np.array([], np.float32),
        np.zeros(1279, np.float32),
        np.zeros((1, 1280), np.float32),
        np.zeros(2560, np.float32)[::2],
        *(np.full(1280, v, np.float32) for v in (np.inf, np.nan, 1, -1.5, 0.1)),
    ],
)
def test_invalid_pcm(bad):
    with pytest.raises(Invalid, match="mel_pcm|mel_not_pcm16"):
        _constant_attack().scan(bad)


def test_probe_against_explicit_duration_enumeration():
    z = np.random.default_rng(41).integers(-8, 8, (59, 10)).astype(float)
    z[:, 0] = 0

    @cache
    def path(end, start, stages):
        if not stages:
            return 0.0
        return max(
            (
                path(end - n, start, stages - 1)
                + z[end - n : end, start + stages - 1].sum()
                for n in range(1, min(12, end) + 1)
            ),
            default=-np.inf,
        )

    expected = []
    for end in range(1, len(z) + 1):
        opponent = max(
            max(0, path(i, 6, 4)) + z[i:end, 1].sum() for i in range(end + 1)
        )
        expected.append(path(end, 2, 4) - opponent)
    np.testing.assert_array_equal(s._margins(z), expected)
    path.cache_clear()


def test_competitor_retains_rival_and_intervening_speech():
    z = np.zeros((8, 10))
    z[:4, 6:] = 2
    z[4:, 2:6] = 3
    assert s._margins(z)[-1] == 4
    z[4:, 1] = 1
    assert s._margins(z)[-1] == 0
    z[:, 6:] = 0
    z[:, 1] = 2
    assert s._margins(z)[-1] == -4
    np.testing.assert_array_equal(s._path(np.ones((50, 4)))[47:], [47, 48, 48, 48])


def test_quartiles_are_half_open_and_cited_name_is_never_initial():
    assert s._targets([(1, 160, 1440)], 5).tolist() == [2, 3, 4, 5, 0]
    assert s._targets([(2, 161, 1441)], 5).tolist() == [0, 6, 7, 8, 9]
    assert s._targets([(3, 0, 640), (1, 960, 2240)], 7).tolist() == [
        1,
        1,
        0,
        1,
        1,
        1,
        1,
    ]
    assert s._targets([(4, 0, 1280)], 4).tolist() == [1] * 4


def test_fixed_design_and_frozen_calibration():
    assert s._PLAN == sha(Path(s.__file__).with_name("SEGMENTAL_NAME.md").read_bytes())
    x = np.arange(20 * 48, dtype=float).reshape(20, 48) / 1000
    y = np.arange(len(x)) % 10
    stats = s._moments(x[:10], y[:10]) + s._moments(x[10:], y[10:])
    p = s._estimate(stats)
    mu = (x[:10] + x[10:]) / 2
    var = ((x - mu[y]) ** 2).mean(axis=0)
    np.testing.assert_allclose(p[:, :-1], mu / var)
    np.testing.assert_allclose(p[:, -1], -0.5 * ((mu**2) / var).sum(axis=1))
    model = s.Model(p, 0.0)
    digest = model.fingerprint()
    assert s.Model(p.copy(), 0.0).fingerprint() == digest
    assert s.Model(p, 0.1).fingerprint() != digest
    p[1, 1] += 1
    assert s.Model(p, 0.0).fingerprint() != digest == model.fingerprint()
    with pytest.raises(ValueError):
        model._params.flags.writeable = True
    with pytest.raises(Invalid, match="wk262_support"):
        s._estimate(s._moments(x[:9], y[:9]))
    for cut in (-1.0, np.inf, np.nan, True):
        with pytest.raises(Invalid, match="wk262_model"):
            s.Model(p, cut)


@pytest.fixture(scope="module")
def catalog():
    return s._catalog()


def test_entire_catalog_and_all_nested_folds_exclude_both_axes(catalog):
    assert len(catalog) == len({e.key for e in catalog}) == 3240
    assert list(catalog[:2160]) == sorted(catalog[:2160], key=lambda e: e.key)
    assert [
        (e.voice, e.line.group, e.line.role, e.profile) for e in catalog[2160:]
    ] == [
        (v, g, r, p)
        for v in range(3)
        for g in range(60)
        for r in ("payment", "retract_on", "retract_off")
        for p in ("near", "far")
    ]
    hold = {0, 7, 14, 21, 28, 35}
    for reserved, counts in [
        (False, (1944, 324, 324, 144, 180)),
        (True, (216, 36, 36, 36, 0)),
    ]:
        found = Counter(
            s.dec.labels(e)[0] for e in catalog if (e.line.group in hold) == reserved
        )
        assert tuple(found[i] for i in range(1, 6)) == counts
    groups = sorted(set(range(60)) - hold)
    train = [e for e in catalog if e.line.group not in hold]
    voices = np.array([e.voice for e in train])
    families = np.array([groups.index(e.line.group) % 3 for e in train])

    def check(rows, outer):
        covered = []
        for fit, test in s._folds(voices, families, rows):
            assert len(fit) == (1296 if outer else 324)
            assert len(test) == 324 and set(fit) <= set(rows)
            assert set(voices[fit]).isdisjoint(voices[test])
            assert set(families[fit]).isdisjoint(families[test])
            covered.extend(test)
            if outer:
                check(fit, False)
        assert sorted(covered) == sorted(rows)

    check(np.arange(2916), True)


class _Groups(tuple):
    pass


class _Group(int):
    pass


MISTYPED_HOLDS = (
    (False, 7, 14, 21, 28, 35),
    (0.0, 7, 14, 21, 28, 35),
    (0, 7, 14, 21, 28, _Group(35)),
    _Groups((0, 7, 14, 21, 28, 35)),
)


@pytest.mark.parametrize("bad", MISTYPED_HOLDS)
def test_held_groups_require_exact_types(monkeypatch, bad):
    assert bad == s.HOLD
    monkeypatch.setattr(s, "HOLD", bad)
    with pytest.raises(Invalid, match="^wk262_hold$"):
        s._checked((), [])


def test_authenticated_shape_and_held_rows_are_checked_before_fitting(
    catalog, monkeypatch
):
    # Tiny integer sentinels let the full inventory exercise row binding without audio.
    monkeypatch.setattr(s, "MARGIN", 0)
    monkeypatch.setattr(s, "LOW", 1)
    bank = tuple((e, (i + 1).to_bytes(10, "little")) for i, e in enumerate(catalog))
    spans = [[[t, j, j + 1] for j, t in enumerate(s.dec.labels(e))] for e in catalog]
    selected = s._checked(bank, spans)
    with monkeypatch.context() as temp:
        temp.setattr(s, "HOLD", (1, 7, 14, 21, 28, 35))
        temp.setattr(s, "_GROUPS", tuple(g for g in range(60) if g not in s.HOLD))
        with pytest.raises(Invalid, match="wk262_hold"):
            s.fit(bank, spans)
    with monkeypatch.context() as temp:
        temp.setattr(s, "_GROUPS", s._GROUPS[1:] + (0,))
        with pytest.raises(Invalid, match="wk262_hold"):
            s.fit(bank, spans)
    assert len(selected) == 2916 and all(
        e.line.group not in s.HOLD for e, _, _ in selected
    )
    i = next(i for i, e in enumerate(catalog) if e.line.group in s.HOLD)

    def changed(row):
        return (*bank[:i], row, *bank[i + 1 :])

    assert selected == s._checked(changed((catalog[i], b"1234567890")), spans)
    with pytest.raises(Invalid, match="wk262_inventory"):
        s.fit(bank[:-1], spans[:-1])
    with pytest.raises(Invalid, match="wk262_order"):
        s.fit((bank[1], bank[0], *bank[2:]), spans)
    with pytest.raises(Invalid, match="wk262_pcm"):
        s.fit(changed((catalog[i], b"id!")), spans)
    with pytest.raises(Invalid, match="wk262_duplicate"):
        s.fit((bank[0], (bank[1][0], bank[0][1] + bytes(2550)), *bank[2:]), spans)
    with pytest.raises(Invalid, match="wk262_alignment"):
        s.fit(bank, [*spans[:i], None, *spans[i + 1 :]])
    spans[i][0][1] = False
    with pytest.raises(Invalid, match="wn3a_span"):
        s.fit(bank, spans)


def test_small_real_estimator_repeatable_and_calibrated_only_on_negatives(catalog):
    # Three groups span all three family bins, all voices and both profiles.
    rows = []
    for i, e in enumerate(catalog):
        if e.line.group not in (1, 2, 3):
            continue
        raw = _pcm(11, i).astype(float)
        pcm = (raw[:-1] * 32768).astype("<i2").tobytes()
        parts = [
            (t, 3840 + j * 1280, 3840 + (j + 1) * 1280)
            for j, t in enumerate(s.dec.labels(e))
        ]
        rows.append((e, pcm, parts))
    model, report = s._calibrate(rows)
    repeat, again = s._calibrate(rows)
    assert len(rows) == 162 and model.fingerprint() == repeat.fingerprint()
    assert json.dumps(report, allow_nan=False) == json.dumps(again, allow_nan=False)
    assert report["calibration"]["controls"] == dict(n=54, crossings=0)
    assert model.cut == report["calibration"]["cut"] >= 0
    assert len(report["oof"]["folds"]) == 9
    assert all(f["train"] == 72 and f["test"] == 18 for f in report["oof"]["folds"])
    curve = report["oof"]["curve"]
    assert [v["cut"] for v in curve] == [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]
    for point in [*curve, report["oof"]["nested"]]:
        assert point["initial"]["n"] == 108 and point["requests"]["n"] == 36
        assert point["controls"]["n"] == 54
        assert len(point["by_role"]) == 9 and all(
            c["n"] == 18 for c in point["by_role"].values()
        )
    for kind in ("initial", "controls", "requests"):
        hits = [v[kind]["crossings"] for v in curve]
        assert hits == sorted(hits, reverse=True)
    x = _pcm(13, 5)
    assert model.scores(x)[:6].tobytes() == repeat.scores(x[: 1280 * 6]).tobytes()


def test_public_fit_excludes_reserve_and_nested_cut_uses_only_training_controls(
    monkeypatch, catalog
):
    # Short synthetic markers replace WN3 waveforms. The feature/decision
    # doubles make the single worst negative and any leaked reserve observable.
    monkeypatch.setattr(s, "LOW", 1)
    monkeypatch.setattr(s, "MARGIN", 0)
    bank, spans = [], []
    for i, e in enumerate(catalog):
        tokens = s.dec.labels(e)
        parts = [[tokens[0], 0, 1280]]
        parts.extend(
            [t, 1280 + 320 * j, 1600 + 320 * j] for j, t in enumerate(tokens[1:])
        )
        spans.append(parts)
        marker = 17 if tokens[0] == 1 else 2
        if e.voice == 0 and e.line.group == 1 and e.line.role == "rival":
            marker = 8
        if e.line.group in s.HOLD:
            marker = 500
        bank.append((e, np.array([marker, i], "<i2").tobytes() + bytes(2 * 2560 - 4)))

    seen = []

    def extract(pcm):
        marker = int(pcm[0] * 32768)
        assert marker != 500
        seen.append(int(pcm[1] * 32768))
        return np.full((8, 24), marker, dtype=np.float32), np.ones(8, bool)

    monkeypatch.setattr(s, "_extract", extract)
    monkeypatch.setattr(
        s, "_raw", lambda p, x, live: np.array([0, x[0, 0]], dtype=float)
    )
    model, report = s.fit(tuple(bank), spans)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert (
        report["synthetic_only"] and report["production_authorized_by_report"] is False
    )
    assert report["model"]["sha256"] == model.fingerprint()
    assert (
        len(seen) == len(set(seen)) == report["train"] == 2916 and report["held"] == 324
    )
    assert model.cut == 8.0
    assert report["calibration"]["controls"] == dict(n=972, crossings=0)
    assert report["oof"]["nested"]["initial"] == dict(n=1944, crossings=1944)
    assert report["oof"]["nested"]["controls"] == dict(n=972, crossings=2)
    # The largest rival peak is absent from every fold excluding its voice OR family.
    assert [f["cut"] for f in report["oof"]["folds"]] == [2, 2, 2, 2, 8, 8, 2, 8, 8]

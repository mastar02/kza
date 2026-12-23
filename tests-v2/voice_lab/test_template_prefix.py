"""DT751. Forecasts depend only on complete earlier acoustic frames."""

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha
import template_prefix as dt


def _gallery(n=80):
    return dt.Gallery(np.zeros((n, 24, 24)), np.arange(n) < n * 2 // 5)


def _raw(n):
    return (
        np.random.default_rng(45).integers(-500, 500, 1280 * n, dtype="<i2").tobytes()
    )


def test_protocol_and_bank_are_fixed():
    from pathlib import Path

    assert (
        sha(Path(dt.__file__).with_name("TEMPLATE_PREFIX.md").read_bytes()) == dt.PLAN
    )
    assert (dt.front.FRAME, dt.mel.BANDS, dt.mel.FRAME) == (1280, 24, 1280)
    assert dt.front.CROSS == np.float32(0.35)
    assert (len(dt._FAMILIES), set(dt._FAMILIES.values())) == (54, {0, 1, 2})
    assert set(dt.reference.HOLD).isdisjoint(dt._FAMILIES)
    x = np.zeros((180, 24, 24))
    y = np.arange(180) < 72
    gallery = dt.Gallery(x, y)
    before = gallery.digest()
    x[:] = 1
    y[:] = False
    assert before == gallery.digest()
    for a in (gallery.templates, gallery.positive):
        with pytest.raises(ValueError):
            a.flags.writeable = True
    with pytest.raises(Invalid):
        dt.Gallery(x, y)


@pytest.mark.parametrize(
    "raw", [None, b"", bytes(1280), bytes(2561), bytearray(2560), bytes(2560 * 1025)]
)
def test_pcm_validation_before_vad(raw):
    with pytest.raises(Invalid, match="dt751_signal"):
        _gallery().score(raw, None)


@pytest.mark.parametrize("f", [None, 0, 1, 2, 3, 5, 20, 25])
def test_every_closed_prefix_matches(f, monkeypatch):
    n = 26
    x = np.random.default_rng(99).normal(size=(80, 24, 24))
    x /= np.linalg.norm(x, axis=2, keepdims=True)
    model = dt.Gallery(x, np.arange(80) < 32)
    raw = _raw(n)

    def first(_vad, samples):
        return f if f is not None and len(samples) > f * 1280 else None

    monkeypatch.setattr(dt.front, "_first", first)
    start, full = model.score(raw, None)
    assert start == f and full.shape == (n,)
    if f is not None:
        assert np.all(full[:f] == -1) and np.all(full[f + 13 :] == -1)
        if f < 20:
            assert np.any(full > -1)
    else:
        assert np.all(full == -1)
    for end in range(1, n + 1):
        pos, part = model.score(raw[: end * 2560], None)
        assert pos == (None if f is None or end <= f else f)
        assert part.tobytes() == full[:end].tobytes()


def test_start_and_end_clocks_and_silent_tail(monkeypatch):
    model = _gallery()
    spans = []

    def costs(templates, steps, low, high):
        spans.append((len(steps), low, high))
        x = np.ones((80, len(steps)))
        x[0] = 0.2
        return x

    monkeypatch.setattr(dt.align, "costs", costs)
    monkeypatch.setattr(dt.front, "_first", lambda *_: 6)
    _, curve = model.score(_raw(18) + bytes(2560 * 4), None)
    assert spans == [(64, 0, 20)]
    assert curve.tolist() == [-1.0] * 6 + [0.3] * 12 + [-1.0] * 4
    assert dt.crossing(curve, 0.3) is None
    assert dt.crossing(curve, 0.29) == 7


def test_competitor_and_ceiling_are_per_end():
    q = np.array(
        [
            [0.9, 0.25, 0.8, 0.3, 0.7, 0.1, 0.9, 0.1],
            [0.1, 0.2, 0.6, 0.4, 0.1, 0.6, 0.2, 0.4],
            [0.1, 0.4, 0.2, 0.3, 0.8, 0.45, 0.2, 0.8],
        ]
    )
    valid = np.array([True] * 7 + [False])
    y = np.array([True, True, False])
    np.testing.assert_allclose(dt._margins(q, y, valid), [0.2, 0.4])
    q[:, :4] = np.inf
    assert dt._margins(q, y, valid)[0] == -1
    q[-1, 2] = 0
    with pytest.raises(Invalid, match="dt751_costs"):
        dt._margins(q, y, valid)


@pytest.mark.parametrize("cut", [-1.0, 0, True, 0.6, np.inf, np.nan])
def test_bad_cut(cut):
    with pytest.raises(Invalid, match="dt751_crossing"):
        dt.crossing(np.zeros(2), cut)


def test_tenth_largest_is_a_strict_threshold_with_abstentions_and_ties():
    roles = np.repeat(dt.reference._ROLES, 324)
    x = np.full(len(roles), 0.49)
    controls = np.isin(roles, dt._CONTROL)
    x[controls] = -1
    assert dt._calibrate(x, roles) == 0.0
    x[np.flatnonzero(controls)[:12]] = [0.4] * 8 + [0.31] * 3 + [0.1]
    assert dt._calibrate(x, roles) == 0.31
    assert (x[controls] > 0.31).sum() == 8
    x[0] = np.nan
    with pytest.raises(Invalid, match="dt751_calibration"):
        dt._calibrate(x, roles)


@pytest.fixture
def calibration(monkeypatch):
    # Fix the gallery, leaving all calibration signals to fit and Gallery.score.
    examples = [e for e in dt.reference._catalog() if e.line.group in dt._FAMILIES]
    training = [(e, i.to_bytes(4, "little"), []) for i, e in enumerate(examples)]
    cells = {}
    for i, e in enumerate(examples):
        if e.line.role in dt._POSITIVE + dt._CONTROL:
            key = (e.voice, e.profile, dt._FAMILIES[e.line.group], e.line.role)
            cells.setdefault(key, []).append(i)
    indices = tuple(sorted(i for ids in cells.values() for i in ids[:2]))
    samples = np.zeros((180, 24, 24))
    samples[:, 0, 0] = np.asarray(indices) / 4096
    monkeypatch.setattr(dt.bank, "select", lambda _: (indices, samples))
    return examples, training, indices


class _Bytes(bytes):
    pass


@pytest.mark.parametrize(
    "role,raw",
    [
        *((role, b"\x01\x02\x03") for role in dt.reference._ROLES),
        ("payment", b""),
        ("negative", bytearray(2)),
        ("retract_on", memoryview(b"\x00\x00")),
        ("retract_off", None),
        ("retract_off", _Bytes(2)),
        pytest.param(
            "retract_off", bytes(2560 * dt.front.MAX_FRAMES + 2), id="oversize"
        ),
    ],
)
def test_reject_unselected_pcm_before_any_vad(calibration, monkeypatch, role, raw):
    examples, training, indices = calibration
    i = max(i for i, e in enumerate(examples) if e.line.role == role)
    assert i not in indices
    training[i] = (examples[i], raw, [])
    calls = 0

    def first(_vad, _pcm):
        nonlocal calls
        calls += 1
        return None

    monkeypatch.setattr(dt.front, "_first", first)
    with pytest.raises(Invalid, match="^dt751_signal$"):
        dt.fit(training, None)
    assert calls == 0


def test_selected_pcm_is_checked_before_template_extraction(calibration, monkeypatch):
    examples, training, indices = calibration
    i = indices[-1]
    training[i] = (examples[i], bytes(2560 * dt.front.MAX_FRAMES + 2), [])

    def unexpected(_):
        pytest.fail("oversize PCM reached template extraction")

    monkeypatch.setattr(dt.bank, "select", unexpected)
    with pytest.raises(Invalid, match="^dt751_signal$"):
        dt.fit(training, None)


def test_only_complete_samples_padded_to_the_next_frame(calibration, monkeypatch):
    examples, training, _ = calibration
    lengths = (2, 2558, 2560, 2562, 2560 * dt.front.MAX_FRAMES)
    for i, length in enumerate(lengths):
        training[i] = (examples[i], b"\xff\xff" * (length // 2), [])
    seen = []

    def first(_vad, samples):
        if samples[0] == -1:
            n = int(np.count_nonzero(samples))
            assert np.all(samples[:n] == -1) and not samples[n:].any()
            assert len(samples) == n + (-n % 1280)
            seen.append(2 * n)
        return None

    monkeypatch.setattr(dt.front, "_first", first)
    dt.fit(training, None)
    assert sorted(seen) == list(lengths)


def test_folds_exclude_both_axes_and_vad_abstentions_stay_in_denominator(
    calibration, monkeypatch
):
    examples, training, indices = calibration
    by_digest = {}
    touched = set()

    def check(self, raw, vad):
        i = int.from_bytes(raw[:4], "little")
        assert i not in touched and len(raw) == 2560
        touched.add(i)
        e = examples[i]
        ids = tuple(int(x * 4096) for x in self.templates[:, 0, 0])
        if ids not in by_digest:
            by_digest[ids] = (
                {examples[j].voice for j in ids},
                {dt._FAMILIES[examples[j].line.group] for j in ids},
            )
        voices, families = by_digest[ids]
        assert (
            len(ids) == 80
            and e.voice not in voices
            and dt._FAMILIES[e.line.group] not in families
        )
        return None, np.array([-1.0])

    monkeypatch.setattr(dt.Gallery, "score", check)
    gallery, cut, r = dt.fit(training, None)
    assert len(touched) == 2916 and len(by_digest) == 9 and cut == 0.0
    assert gallery.positive.sum() == 72
    assert all(v == dict(n=324, no_vad=324, proposed=0) for v in r["by_role"].values())
    with pytest.raises(Invalid, match="dt751_selection"):
        dt._partition(training, indices[:-1] + indices[-2:-1])

"""DT753. Artificial PCM and analytic template choices, no model or audio files."""

from collections import Counter, defaultdict
from dataclasses import replace
from struct import pack

import numpy as np
import pytest

from experiment import Invalid
import mel_causal as mel
import segmental_name as name
import template_bank as bank


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalize_independent_steps_and_floor(dtype):
    x = np.full((3, 24), 2.0, dtype=dtype)
    x[1, :2] = 5, -1
    x[2] = 0
    x[2, :2] = 1e-8, -1e-8
    x.flags.writeable = False
    y = bank.normalize(x)
    assert y.shape == x.shape and y.dtype == np.float64
    np.testing.assert_array_equal(y[0], 0)
    np.testing.assert_allclose(y[1, :2], np.array([1, -1]) / np.sqrt(2))
    np.testing.assert_array_equal(y[2, :2], x[2, :2].astype(np.float64) / 1e-6)
    np.testing.assert_array_equal(y[:, 2:], 0)
    np.testing.assert_array_equal(
        y, np.vstack([bank.normalize(row[None]) for row in x])
    )


def test_large_finite_values_do_not_overflow_or_silently_become_zero():
    x = np.zeros((1, 24))
    x[0, :2] = np.finfo(float).max, -np.finfo(float).max
    np.testing.assert_allclose(bank.normalize(x)[0, :2], np.array([1, -1]) / np.sqrt(2))


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [0] * 24,
        np.zeros((2, 24), bool),
        np.zeros((2, 24), np.float16),
        np.zeros((0, 24)),
        np.zeros(24),
        np.zeros((2, 25)),
        np.zeros((2, 24, 1)),
        *(np.full((2, 24), v) for v in (-np.inf, np.inf, np.nan)),
    ],
)
def test_invalid_mel(bad):
    with pytest.raises(Invalid, match="^dt753_bands$"):
        bank.normalize(bad)
    with pytest.raises(Invalid, match="^dt753_bands$"):
        bank.prototype(bad, 0, 320, 640)


def test_interpolate_first_then_normalize_with_half_open_centers():
    bands = (
        np.eye(8, 24, dtype=np.float32)
        * (2.0 ** np.arange(8, dtype=np.float32))[:, None]
    )
    bands.flags.writeable = False
    # Include 480, 800, 1120 but neither 160 nor 1440.
    actual = bank.prototype(bands, 480, 1440, 8 * 320)
    expected = np.stack(
        [np.interp(np.linspace(0, 2, 24), [0, 1, 2], band) for band in bands[1:4].T],
        axis=1,
    )
    expected -= expected.mean(axis=1, keepdims=True)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert actual.shape == (24, 24) and actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, atol=1e-15)
    np.testing.assert_array_equal(actual[[0, -1]], bank.normalize(bands[[1, 3]]))


def test_last_incomplete_step_has_center_in_span_but_is_never_interpolated():
    bands = np.eye(4, 24)
    expected = np.repeat(bank.normalize(bands[1:2]), 24, axis=0)
    np.testing.assert_array_equal(bank.prototype(bands, 161, 959, 959), expected)
    with pytest.raises(Invalid, match="^dt753_empty$"):
        bank.prototype(bands, 800, 959, 959)
    np.testing.assert_array_equal(
        bank.prototype(bands, 800, 959, 960)[0], bank.normalize(bands)[2]
    )


@pytest.mark.parametrize(
    "span",
    [
        (0, 160, 640),
        (161, 480, 640),
        (0, 319, 319),
        (False, 320, 640),
        (0, 320.0, 640),
        (0, 320, np.int64(640)),
        (-1, 320, 640),
        (0, 0, 640),
        (480, 320, 640),
        (160, 641, 640),
        (0, 320, 960),
    ],
)
def test_invalid_span_or_no_steps(span):
    with pytest.raises(Invalid, match="^dt753_(span|empty)$"):
        bank.prototype(np.ones((2, 24)), *span)


@pytest.fixture(scope="module")
def training():
    # Small synthetic stand-ins in the original catalog order. Each starts
    # with an index and both S16 boundaries and ends in a partial block.
    rows = []
    for e in name._catalog():
        if e.line.group in {0, 7, 14, 21, 28, 35}:
            continue
        raw = pack("<hhh", len(rows) + 1, -32768, 32767) + bytes(2 * 1596) + b"\x01\x00"
        parts = [
            [t, 160 + 320 * i, 480 + 320 * i] for i, t in enumerate(name.dec.labels(e))
        ]
        rows.append((e, raw, parts))
    assert len(rows) == 2916
    return rows


def test_real_mel_starts_at_zero_and_uses_first_token_of_quote(training):
    row = next(r for r in training if r[0].line.role == "quote")
    pcm = np.frombuffer(row[1], "<i2").astype(np.float32) / 32768
    bands = mel.features(np.pad(pcm, (0, 960))).reshape(8, 24)
    expected = np.repeat(bank.normalize(bands[:1]), 24, axis=0)
    np.testing.assert_array_equal(bank._extract(row), expected)


def test_select_per_cell_distance_and_stable_index(training, monkeypatch):
    cells = defaultdict(list)
    for i, (e, _, _) in enumerate(training):
        if e.line.role in ("on", "off", "rival", "bare", "quote"):
            family = name._GROUPS.index(e.line.group) % 3
            cells[e.voice, family, e.profile, e.line.role].append(i)
    assert len(cells) == 90 and {len(ids) for ids in cells.values()} == {18}
    expected, traces = [], {}
    for k, ids in enumerate(cells.values()):
        a, b = np.roll(np.eye(2, 24, dtype=np.float32), k, axis=1)
        if k % 2:
            # Eight of each extreme. The two intermediate paths are closest.
            paths = [a, b] * 8 + [a + b, a + b]
            expected.extend(ids[-2:])
        else:
            # Six loud outliers, twelve equal directions after normalization.
            paths = [b * 1024, a, a * 2] * 6
            expected.extend(ids[1:3])
        traces.update(zip(ids, paths, strict=True))

    seen = set()

    def features(pcm):
        assert pcm.dtype == np.float32 and pcm.shape == (2560,)
        i = int(pcm[0] * 32768) - 1
        assert i not in seen and i in traces
        seen.add(i)
        assert pcm[1] == -1 and pcm[2] == 32767 / 32768 and pcm[1599] == 1 / 32768
        assert not pcm[1600:].any()
        points = np.eye(8, 24, dtype=np.float32)
        points[0] = traces[i]
        return points.reshape(2, 96)

    monkeypatch.setattr(mel, "features", features)
    indices, templates = bank.select(training)
    assert indices == tuple(sorted(expected)) and all(type(i) is int for i in indices)
    assert seen == traces.keys()
    assert templates.dtype == np.float64 and templates.shape == (180, 24, 24)
    selected = np.stack([traces[i] for i in indices])
    np.testing.assert_array_equal(
        templates, np.repeat(bank.normalize(selected)[:, None], 24, axis=1)
    )
    roles = Counter(training[i][0].line.role for i in indices)
    assert roles == dict.fromkeys(("on", "off", "rival", "bare", "quote"), 36)


def test_bad_population_fails_before_extraction(training, monkeypatch):
    def unexpected(_):
        pytest.fail("must check the inventory first")

    monkeypatch.setattr(mel, "features", unexpected)
    for bad in (training[:-1], tuple(training), training + training[:1]):
        with pytest.raises(Invalid, match="^dt753_population$"):
            bank.select(bad)
    e, raw, parts = training[0]
    held = replace(e, line=replace(e.line, group=7))
    for bad in (
        [*training[:-1], training[-2]],
        [*training[:-2], training[-1], training[-2]],
        [(held, raw, parts), *training[1:]],
        [(replace(e, voice=False), raw, parts), *training[1:]],
    ):
        with pytest.raises(Invalid, match="^dt753_order$"):
            bank.select(bad)


def test_first_alignment_is_mandatory_even_if_interior_has_steps(training):
    e, raw, parts = next(row for row in training if row[0].line.role == "quote")
    first = parts[0][0]
    for pcm, spans, reason in (
        (raw[:-1], parts, "dt753_row"),
        (raw, [], "dt753_row"),
        (raw, parts[1:], "wn3a_span"),
        (raw, [[first, True, 480], *parts[1:]], "wn3a_span"),
        (raw, [[first, 161, 480], *parts[1:]], "dt753_empty"),
    ):
        with pytest.raises(Invalid, match=f"^{reason}$"):
            bank._extract((e, pcm, spans))

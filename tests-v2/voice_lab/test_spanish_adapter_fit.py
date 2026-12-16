"""Synthetic unit tests for SC2. No model, clips, transcript store or GPU."""

import os
import numpy as np
import pytest
from experiment import Invalid
import spanish_adapter_fit as fit


def vocabulary(*extra):
    values = ["<unk>", *extra]
    return tuple(values + [f"x-{i}" for i in range(fit.sc.SIZE - len(values))])


def step(n=6):
    return fit.Step(
        np.ones((n, fit.HIDDEN), np.float32),
        np.full((n, fit.CLASSES), -np.log(fit.CLASSES), np.float32),
    )


def test_shortest_encoding_then_lexical_token_id_keeps_accents_and_words():
    vocab = vocabulary(
        "▁n", "▁ne", "e", "ex", "x", "a", "▁a", "pa", "g", "á", "▁no", "▁la", "▁luz"
    )
    assert fit.targets(["Nexa, ¡apagá la luz!", "NO"], vocab) == (
        (1, 4, 6, 7, 8, 9, 10, 12, 13),
        (11,),
    )
    assert fit.targets(["¿apaga?"], vocab) == ((7, 8, 9, 6),)
    assert tuple(fit._ctc_path((1, 1, 2, 2, 2))) == (1, 1024, 1, 2, 1024, 2, 1024, 2)
    assert fit.targets(["aaa."], vocab) == ((7, 6, 6),)


@pytest.mark.parametrize(
    "text", ["", "42", "x\n", "  ", "¿?", "nëxa", "uno", "Nexa\x00", False, None]
)
def test_labels_cannot_be_ignored_or_substituted(text):
    with pytest.raises(Invalid, match="sc2_"):
        fit.targets([text], vocabulary("▁a", "▁nexa"))


def test_token_protocol():
    with pytest.raises(Invalid, match="sc2_tokens"):
        fit.targets(["a"], vocabulary("▁a", "▁a"))
    with pytest.raises(Invalid, match="sc2_tokens"):
        fit.targets(["a"], ("a",))


def test_scale_has_no_dependency_on_neighboring_frames_or_batch():
    x = np.array([[3, 4], [0, 0], [-3, 4], [1.0e-7, 0]], dtype=np.float32)
    scaled = fit.scale(x)
    assert scaled.dtype == np.float32
    assert np.array_equal(scaled, np.stack([fit.scale(row[None])[0] for row in x]))
    np.testing.assert_allclose(scaled[[0, 2]], x[[0, 2]] / np.sqrt(12.5))
    np.testing.assert_allclose(scaled[[1, 3]], [[0, 0], [0.01, 0]], rtol=1.0e-6)


@pytest.mark.parametrize(
    "case", ["empty", "oversized", "stereo", "int", "inf", "nan", "range", "trailing"]
)
def test_invalid_pcm_fails_before_the_network(case):
    x = np.zeros(1280, np.float32)
    fit._usable(x)
    if case in ("empty", "oversized", "stereo", "int", "trailing"):
        x = dict(
            empty=x[:0],
            oversized=np.tile(x, 257),
            stereo=x[:, None],
            int=x.astype(np.int16),
            trailing=x[:-1],
        )[case]
    else:
        x[0] = {"inf": np.inf, "nan": np.nan, "range": -1.01}[case]
    with pytest.raises(Invalid, match="sc2_pcm"):
        fit._usable(x)


def test_checked_tensors_require_exact_shapes_and_normalization():
    s = step()
    s.checked(6)
    assert np.array_equal(fit._checked(s.hidden[None], 6, 512), s.hidden)
    for x in (s.hidden, s.hidden[None].astype(float), s.hidden[None, :4]):
        with pytest.raises(Invalid, match="sc2_tensor"):
            fit._checked(x, 6, 512)
    s.original[:] = 0
    with pytest.raises(Invalid, match="sc2_probabilities"):
        s.checked(6)
    s.original[2, 0] = np.nan
    with pytest.raises(Invalid, match="sc2_shape"):
        s.checked(6)


def test_ctc_target_length_includes_blanks_between_identical_tokens(monkeypatch):
    monkeypatch.setattr(fit, "TRAIN", 3)
    s = [step(3)] * 3
    y = [(1, 1)] * 3
    n = (True, False, False)
    fit._validate_fit(s, y, n)
    for seq in ((), (0,), (False,), (1024,), (1, 1, 1), (2, 2, 3)):
        with pytest.raises(Invalid, match="sc2_target"):
            fit._validate_fit(s, [seq, *y[1:]], n)
    for neg in ((1, False, False), (), (False,) * 3):
        with pytest.raises(Invalid, match="sc2_population"):
            fit._validate_fit(s, y, neg)


@pytest.mark.skipif(
    os.environ.get("KZA_SC2_FIT") != "1", reason="requires the frozen SC2 CPU runtime"
)
def test_residual_is_deterministic_and_starts_at_the_unmodified_greedy_path(
    monkeypatch,
):
    torch = fit.runtime()
    monkeypatch.setattr(fit, "TRAIN", 24)
    data = [step(8) for _ in range(24)]
    labels = [(1, 2, 1) if i % 3 else (3, 4) for i in range(24)]
    negative = [i % 3 == 0 for i in range(24)]
    seed = np.random.default_rng(3021)
    for s in data:
        s.hidden[:] = seed.normal(size=s.hidden.shape)
    base = [x.original.copy() for x in data]
    a, first = fit.fit(torch, data, labels, negative)
    b, second = fit.fit(torch, data, labels, negative)
    assert a[0].shape == (512, 1025)
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    assert first == second and len(set(first["order_sha256"])) == 4
    assert first["loss"][0] > first["loss"][-1]
    assert first["parameters"] == 513 * 1025
    assert all(np.array_equal(x.original, y) for x, y in zip(data, base, strict=True))
    before, after = fit.predict(
        torch,
        data[0],
        tuple(torch.zeros_like(v) for v in a),
        vocabulary("▁nexa", "▁ahora"),
    )
    assert before == after

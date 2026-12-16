"""Tiny deterministic path sums independent of the production recurrence."""

from collections import defaultdict
from importlib import import_module
from itertools import groupby, product
from types import SimpleNamespace

import pytest

import initial_ctc
from experiment import Invalid

np = pytest.importorskip("numpy")
paths = import_module("rival_ctc_paths")


def test_all_paths_including_accent_repeats_boundaries_and_unknowns():
    symbols = [paths.VOCAB[k] for k in ("<pad>", "a", "á", "b", "|", "<unk>")]
    probs = np.random.default_rng(82).random((6, len(symbols)))
    probs /= probs.sum(axis=1, keepdims=True)
    expected = defaultdict(float)
    for path in product(range(len(symbols)), repeat=len(probs)):
        letters = [paths.TOKENS[symbols[k]] for k, _ in groupby(path) if k]
        raw = "".join(letters).replace("á", "a").replace("|", " ")
        if "<unk>" not in raw:
            expected[" ".join(raw.split())] += np.prod(
                probs[np.arange(len(path)), path]
            )
    logp = np.full((len(probs), paths.WIDTH), -np.inf)
    logp[:, symbols] = np.log(probs)
    actual = paths.log_masses(logp, [*expected, "aaaaaaaa", "b b b b"])
    for text, p in expected.items():
        assert np.exp(actual[text]) == pytest.approx(p, abs=1e-14)
    assert actual["aaaaaaaa"] == actual["b b b b"] == -np.inf
    assert sum(np.exp(list(actual.values()))) < 1


def test_very_small_results_stay_in_log_space():
    z = np.zeros((64, paths.WIDTH), dtype=np.float32)
    z[:, paths.VOCAB["b"]] = 1000
    logp, _ = paths.observe(z)
    val = paths.log_masses(logp, ["a"])["a"]
    assert np.isfinite(val) and val < -60000


def test_frozen_prefix_and_raw_logits_match_original_engine():
    pcm = np.arange(-4000, 4000, dtype="<i2")
    z = (
        np.random.default_rng(12)
        .normal(size=(1, initial_ctc.steps(len(pcm)), 41))
        .astype(np.float32)
    )
    for i, c in enumerate("néksa|apaga"):
        z[0, i, paths.VOCAB[c]] += 15
    calls = []

    def run(names, data):
        assert names == ["logits"]
        calls.append(data["input_values"])
        return (z,)

    engine = initial_ctc.Engine.__new__(initial_ctc.Engine)
    engine.np = np
    engine.width = paths.WIDTH
    engine.prefix = initial_ctc.Prefix("char", paths.VOCAB)
    engine.session = SimpleNamespace(run=run)
    historical, greedy = engine(pcm.tobytes())
    logits = paths.infer(engine, pcm.astype(np.float32) / 32768.0)
    logp, observed = paths.observe(logits)
    assert np.array_equal(calls[0], calls[1])
    assert observed["greedy_name"] == greedy
    assert observed["posterior"] == pytest.approx(historical, abs=1e-12)
    assert np.allclose(np.exp(logp).sum(axis=1), 1)
    z[0, 0, 0] = np.nan
    with pytest.raises(Invalid, match="invalid_logits"):
        paths.infer(engine, pcm.astype(np.float32) / 32768.0)


@pytest.mark.parametrize("values", [["a", "a"], ["a|a"], [" a"], ["a  a"], ["<s>"]])
def test_invalid_or_duplicate_strings(values):
    with pytest.raises(Invalid):
        paths.log_masses(np.ones((2, 41)), values)

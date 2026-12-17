"""VX52 protocol invariants without the model or torch."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import voxtral_realtime as vx
from experiment import Invalid

TORCH = SimpleNamespace(equal=np.array_equal, isfinite=np.isfinite, long=np.int64)
START = [1] + [32] * 38


@pytest.mark.parametrize("frames", [1, 25, 250])
def test_prefix_and_feature_clock(frames):
    assert vx.PREFIX == START
    steps = vx._steps(1280 * frames)
    assert steps == frames + 49
    full = [32] * (frames + 10)
    assert vx._valid(full, steps)
    assert vx._valid(full[:-1] + [2], steps)
    assert not vx._valid(full[:-1], steps)
    assert not vx._valid(full + [2], steps)


@pytest.mark.parametrize("size", [False, 1280.0, 0, -1280, 1279, 1281, 251 * 1280])
def test_integral_frames(size):
    with pytest.raises(Invalid, match="vx_interval"):
        vx._steps(size)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        (2,),
        [2, 2],
        [2, 1001, 2],
        [32] * 10,
        [True, 2],
        [32.0, 2],
        [10009, 2.0],
        *[[n, 2] for n in (-1, 0, 1, 11, 31, 34, 999, 131072)],
    ],
)
def test_reserved_ids_early_stops_and_truncation(bad):
    with pytest.raises(Invalid, match="vx_ids"):
        vx.decode(None, bad, 1280)


def _processor(text):
    p = Mock()
    p.batch_decode.return_value = [text]
    p.tokenizer.decode.return_value = text
    return p


@pytest.mark.parametrize(
    "ids,text,kept",
    [
        ([2], "", []),
        ([32] * 11, "", []),
        ([32, 33, 1000, 1000, 32, 131071, 2], " ¡sí, sí!", [1000, 1000, 131071]),
        ([33, 1234] + [32] * 9, " hola", [1234]),
    ],
)
def test_decode_exact_text_with_or_without_eos(ids, text, kept):
    p = _processor(text)
    assert vx.decode(p, ids, 1280) == text
    p.batch_decode.assert_called_once_with([ids], skip_special_tokens=True)
    p.tokenizer.decode.assert_called_once_with(kept, skip_special_tokens=True)


@pytest.mark.parametrize("text", [None, "\0", "\ufffd", "\ud800", "á" * 2049])
def test_invalid_text_even_when_decoders_agree(text):
    with pytest.raises(Invalid, match="vx_text"):
        vx.decode(_processor(text), [1903, 2], 1280)


def test_two_decoders_must_agree_exactly():
    p = _processor(" Sí")
    p.batch_decode.return_value = ["Sí"]
    with pytest.raises(Invalid, match="vx_text"):
        vx.decode(p, [1903, 2], 1280)


def _batch():
    return dict(
        input_ids=np.array([START], dtype=np.int64),
        attention_mask=np.ones((1, 39), dtype=np.int64),
        num_delay_tokens=np.array(6),
        input_features=np.zeros((1, 128, 8 * 50), np.float32),
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(input_ids=np.array([START], np.float32)),
        dict(input_ids=np.array([[1] + [32] * 37 + [33]])),
        dict(attention_mask=np.ones((1, 38))),
        dict(attention_mask=np.zeros((1, 39))),
        dict(num_delay_tokens=np.array([6])),
        dict(num_delay_tokens=np.array(5)),
        dict(input_features=np.zeros((1, 128, 399))),
        dict(input_features=np.zeros((1, 80, 400))),
        dict(input_features=np.full((1, 128, 400), np.nan)),
        dict(extra=1),
    ],
)
def test_geometry_and_features_are_bound(change):
    data = _batch()
    vx._features(TORCH, data, 50)
    with pytest.raises(Invalid, match="vx_features"):
        vx._features(TORCH, data | change, 50)


class _Scores(np.ndarray):
    def argmax(self, dim):
        return np.asarray(self).argmax(axis=dim)


def _trace():
    tokens = [32, 1005, 2]
    scores = np.zeros((3, 1, 131072), np.float32).view(_Scores)
    for i, n in enumerate(tokens):
        scores[i, 0, n] = 1
    return SimpleNamespace(
        sequences=np.array([[*START, *tokens]]), logits=tuple(scores)
    )


@pytest.mark.parametrize(
    "change",
    ["prefix", "both", "count", "mask", "argmax", "finite", "vocab", "type", "limit"],
)
def test_generation_binds_prefix_and_greedy_choices(change):
    r = _trace()
    p = np.array([START])
    assert vx.generated(TORCH, r, p, 50) == [32, 1005, 2]
    if change in ("both", "prefix"):
        r.sequences[0, 30] += 1
        if change == "both":
            p[0, 30] += 1
    elif change == "count":
        r.logits = r.logits[:-1]
    elif change == "mask":
        r.logits = list(r.logits)
    elif change == "argmax":
        r.logits[1][0, 2] = 2
    elif change == "finite":
        r.logits[1][0, 7] = -np.inf
    elif change == "vocab":
        r.logits = tuple(s[:, :-1] for s in r.logits)
    elif change == "type":
        r.sequences = r.sequences.astype(np.float32)
    with pytest.raises(Invalid):
        vx.generated(TORCH, r, p, 41 if change == "limit" else 50)


@pytest.mark.parametrize(
    "signal",
    [
        None,
        np.zeros((1, 1280), np.float32),
        np.zeros(1280, np.float64),
        *[np.full(1280, v, np.float32) for v in (1.1, -1.1, np.nan, np.inf)],
    ],
)
def test_reject_bad_signal_before_processing(signal):
    with pytest.raises(Invalid, match="vx_signal"):
        vx.Reader.__new__(vx.Reader)(signal)

"""GB52. Check the autoregressive token path with symbolic NumPy scores."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import granite_seq as seq
from experiment import Invalid

# Independent contract values keep the edge cases fixed if the reader drifts.
EOS = 100257
WIDTH = 100353


def _processor(text):
    tokenizer = Mock(spec=["batch_decode", "decode"])
    tokenizer.batch_decode.return_value = [text]
    tokenizer.decode.return_value = text
    return SimpleNamespace(tokenizer=tokenizer)


@pytest.mark.parametrize(
    "samples,ids,text",
    [
        (1280, [EOS], ""),
        (320000, [0, 0, 100255, EOS], "  ¡Sí, sí!  "),
        (1280, [7] * 95 + [EOS], "ñ" * 2048),
    ],
    ids=["eos-only", "repeated-zero", "max-length"],
)
def test_decode_keeps_repeated_symbols_and_exact_text(samples, ids, text):
    proc = _processor(text)
    original = ids.copy()
    assert seq.decode(proc, ids, samples) == text
    assert ids == original
    proc.tokenizer.batch_decode.assert_called_once_with(
        [original], skip_special_tokens=True
    )
    proc.tokenizer.decode.assert_called_once_with(
        original[:-1], skip_special_tokens=False
    )


@pytest.mark.parametrize(
    "samples", [-1280, 0, 1279, 1281, 320001, 321280, True, 1280.0, np.int64(1280)]
)
def test_decode_requires_integer_complete_frames_in_range(samples):
    with pytest.raises(Invalid):
        seq.decode(_processor("X"), [1, EOS], samples)


@pytest.mark.parametrize(
    "ids",
    [
        (1, EOS),
        [],
        [1] * 96 + [EOS],
        [1],
        [EOS, 1, EOS],
        [1, EOS, EOS],
        [100256, EOS],
        [100352, EOS],
        [-1, EOS],
        [True, EOS],
        [False, EOS],
        [1.0, EOS],
        [1, float(EOS)],
        [np.int64(1), EOS],
        ["1", EOS],
    ],
)
def test_decode_requires_exactly_one_terminal_eos_and_only_integer_text_ids(ids):
    with pytest.raises(Invalid):
        seq.decode(_processor("X"), ids, 1280)


@pytest.mark.parametrize(
    "text",
    [None, b"X", "A\0B", "A\ufffdB", "\ud800", "ñ" * 2048 + "a", "x" * 4097],
    ids=[
        "missing",
        "bytes",
        "nul",
        "replacement",
        "surrogate",
        "over-utf8",
        "over-ascii",
    ],
)
def test_decoder_agreement_cannot_legitimize_invalid_output(text):
    with pytest.raises(Invalid):
        seq.decode(_processor(text), [1, EOS], 1280)


@pytest.mark.parametrize("batch", [[], ["X", "X"], [" X "], ["x"]])
def test_decode_rejects_nonidentical_batch_views(batch):
    proc = _processor("X")
    proc.tokenizer.batch_decode.return_value = batch
    with pytest.raises(Invalid):
        seq.decode(proc, [1, EOS], 1280)


class Scores(np.ndarray):
    def argmax(self, dim):
        return np.asarray(self).argmax(axis=dim)


TORCH = SimpleNamespace(equal=np.array_equal, isfinite=np.isfinite)


def _step(winner):
    values = np.full((1, WIDTH), -3, dtype=np.float32).view(Scores)
    values[0, winner] = -1
    return values


def _generation(output=(7, 9, EOS), start=(100351, 2, 5)):
    prefix = np.array([start], dtype=np.int64)
    sequence = np.array([[*start, *output]], dtype=np.int64)
    # Share scores on repeated symbols in the long boundary fixtures.
    by_id = {i: _step(i) for i in set(output)}
    result = SimpleNamespace(sequences=sequence, logits=tuple(by_id[i] for i in output))
    return result, prefix


@pytest.mark.parametrize(
    "start,output",
    [
        ((7,), [7]),
        ((100351, 5, 8), [0, 0, 100352]),
        ((100351, 100352), [7] * 95 + [EOS]),
    ],
)
def test_generation_strips_only_the_exact_prefix_and_leaves_eos_policy_to_decode(
    start, output
):
    result, prefix = _generation(output, start)
    actual = seq.generated(TORCH, result, prefix)
    assert type(actual) is list and all(type(i) is int for i in actual)
    assert actual == output
    assert prefix.tolist() == [list(start)]
    assert result.sequences.tolist() == [[*start, *output]]


@pytest.mark.parametrize("count", [0, 97])
def test_both_step_and_sequence_counts_must_be_bounded(count):
    result, prefix = _generation([7] * count)
    with pytest.raises(Invalid):
        seq.generated(TORCH, result, prefix)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_one_changed_prefix_symbol_invalidates_an_otherwise_exact_path(index):
    result, prefix = _generation()
    result.sequences[0, index] += 1
    with pytest.raises(Invalid):
        seq.generated(TORCH, result, prefix)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_each_step_must_match_the_selected_id(index):
    result, prefix = _generation()
    result.logits[index][0, 42] = 0
    with pytest.raises(Invalid):
        seq.generated(TORCH, result, prefix)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_every_logit_must_be_finite(value):
    result, prefix = _generation()
    result.logits[1][0, WIDTH - 1] = value
    with pytest.raises(Invalid):
        seq.generated(TORCH, result, prefix)


@pytest.mark.parametrize(
    "change",
    [
        "empty_prefix",
        "flat_prefix",
        "batch_prefix",
        "flat_sequence",
        "batch_sequence",
        "short",
        "extra",
        "list",
    ],
)
def test_generation_binds_one_nonempty_prefix_and_a_tuple_per_new_step(change):
    result, prefix = _generation()
    if change == "empty_prefix":
        result, prefix = _generation(start=())
    elif change == "flat_prefix":
        prefix = prefix[0]
    elif change == "batch_prefix":
        prefix = np.repeat(prefix, 2, axis=0)
    elif change == "flat_sequence":
        result.sequences = result.sequences[0]
    elif change == "batch_sequence":
        result.sequences = np.repeat(result.sequences, 2, axis=0)
    elif change == "short":
        result.logits = result.logits[:-1]
    elif change == "extra":
        result.logits += (_step(0),)
    else:
        result.logits = list(result.logits)
    with pytest.raises(Invalid):
        seq.generated(TORCH, result, prefix)


@pytest.mark.parametrize(
    "shape", [(WIDTH,), (2, WIDTH), (1, 1, WIDTH), (1, WIDTH - 1), (1, WIDTH + 1)]
)
def test_middle_step_must_have_one_row_and_the_whole_output_vocabulary(shape):
    result, prefix = _generation()
    wrong = np.full(shape, -3, dtype=np.float32).view(Scores)
    wrong[..., 9] = -1
    result.logits = (result.logits[0], wrong, result.logits[2])
    with pytest.raises(Invalid):
        seq.generated(TORCH, result, prefix)

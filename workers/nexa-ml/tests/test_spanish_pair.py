"""RT55: a pair belongs to exactly one private clip and one cancellation scope."""

from types import SimpleNamespace

import numpy as np
import pytest

from nexa_ml._spanish_marks import Marks
from nexa_ml.review_spanish import MAX_SAMPLES, MIN_SAMPLES, Pair, SpanishReader

EMPTY = Marks(0, 0, 0, 0)
COMMAND = Marks(2, 0, 1, 2)


def signal(n=MIN_SAMPLES):
    return (np.arange(n) % 7).astype("f") / 32768


def reader(fn):
    r = SpanishReader("")
    r._net = SimpleNamespace(decode=fn)
    return r


@pytest.mark.parametrize("n", [MIN_SAMPLES, MAX_SAMPLES - 1, MAX_SAMPLES])
def test_atomic_same_capture_immediate_projection_and_erase(n):
    x = signal(n)
    witness = []

    def call(value, lead, stop):
        assert not value.flags.writeable and not np.shares_memory(x, value)
        np.testing.assert_array_equal(value, signal(n))
        witness.append((value, lead))
        x[:] = 0
        return "Nexa, no apagues la luz" if lead == 0 else "Nexa, apagá la luz."

    pair = reader(call).compare(x, stop=lambda: False)
    assert pair == Pair(n, Marks(2, 1, 1, 0), COMMAND) and pair.valid()
    assert not hasattr(pair, "__dict__") and "Nexa" not in repr(pair)
    assert witness[0][0] is witness[1][0] and not witness[0][0].any()
    assert [lead for _, lead in witness] == [0, 2560]


@pytest.mark.parametrize("second", ["<unk>", "Ｎｅｘａ\n", None, "c" * 2049])
def test_abstain_if_second_surface_invalid(second, capsys, caplog):
    r = reader(lambda x, lead, stop: second if lead else "Nexa, apagá la luz")
    assert r.compare(signal(), stop=lambda: False) is None
    assert not caplog.records and capsys.readouterr() == ("", "")


def test_explicit_empty_is_distinct_from_unavailable():
    pair = reader(lambda *args: "").compare(signal(), stop=lambda: False)
    assert pair == Pair(MIN_SAMPLES, EMPTY, EMPTY) and pair.valid()
    assert SpanishReader("").compare(signal(), stop=lambda: False) is None


@pytest.mark.parametrize("edge", [-32768, -1, 0, 32766])
def test_one_lsb_variation_cannot_get_a_padding_onset(edge):
    x = np.full(7891, edge, "f") / 32768
    x[-1] += 1 / 32768
    assert reader(lambda *args: pytest.fail()).compare(x, stop=lambda: False) is None


@pytest.mark.parametrize(
    "bad",
    [
        None,
        (2, 0, 1, 2),
        Marks(3, 0, 0, 0),
        Marks(1, 5, 1, 0),
        Marks(0, 0, 3, 0),
        Marks(1, 0, -1, 0),
        Marks(2, 0, 4, 1),
        Marks(2, 0, 1, 5),
        Marks(1, 0, 1, 1),
        Marks(2, 3, 1, 1),
        Marks(2, 0, 0, 1),
        Marks(2, False, 1, 1),
        Marks(2, 0, 1.0, 0),
        Marks(np.int64(1), 0, 0, 0),
    ],
)
def test_closed_codes_both_arms(bad):
    assert not Pair(MIN_SAMPLES, bad, COMMAND).valid()
    assert not Pair(MIN_SAMPLES, COMMAND, bad).valid()


@pytest.mark.parametrize("bad", [MIN_SAMPLES - 1, MAX_SAMPLES + 1, 5120.0, True, 112000, None])
def test_closed_count(bad):
    assert not Pair(bad, COMMAND, EMPTY).valid()

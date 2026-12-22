"""Causal and population guards for the pure WK265 observer."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import segmental_evidence as e


def pcm(n=5):
    return np.frombuffer(bytes(n * e.FRAME * 4), dtype=np.float32)


class Probe:
    def scan(self, signal):
        assert not signal.flags.writeable
        n = len(signal) // e.FRAME
        return np.arange(n, dtype=np.float64) - 1, 3 if n >= 3 else None


def test_earliest_and_cost(monkeypatch):
    monkeypatch.setitem(e.SIZES, "hf2", 2)
    reader = e.Observer(Probe())
    assert reader(pcm()) == 3
    assert reader(pcm(1)) is None
    sha, cost = reader.finish("hf2")
    assert len(sha) == 64
    assert cost["wave"]["max_ns"] >= cost["wave"]["warm_ns"]["95"] > 0
    assert cost["first_block"]["first_ns"] > 0
    assert e._clock([10**7, *range(1, 21)])["warm_ns"] == {"50": 10, "95": 19, "99": 20}
    with pytest.raises(Invalid, match="wk265_count"):
        reader.finish("reserve")


@pytest.mark.parametrize("reserve", [0, 1, None, np.bool_(True), "reserve"])
def test_observer_requires_boolean_at_construction(reserve):
    with pytest.raises(Invalid, match="^wk265_cohort$"):
        e.Observer(Probe(), reserve=reserve)


@pytest.mark.parametrize("reserve", [True, False])
def test_finish_binds_reserve_even_when_bank_sizes_match(monkeypatch, reserve):
    for name in ("hf2", "reserve"):
        monkeypatch.setitem(e.SIZES, name, 2)
    reader = e.Observer(Probe(), reserve=reserve)
    for frames in (1, 5):
        value = pcm(frames)
        reader(value, unpadded=2 * len(value) if reserve else None)
    with pytest.raises(Invalid, match="^wk265_count$"):
        reader.finish("hf2" if reserve else "reserve")
    digest, _ = reader.finish("reserve" if reserve else "hf2")
    assert len(digest) == 64


@pytest.mark.parametrize("mark", [None, True, 1, 2, 4, np.int64(3)])
def test_rejects_a_later_or_typed_as_boolean_first(mark):
    with pytest.raises(Invalid, match="wk265_first"):
        e._checked((np.array([-1.0, 0.0, 0.1, 0.2]), mark), 4)


@pytest.mark.parametrize(
    "scores",
    [
        np.ones(4, dtype=np.float32),
        np.ones((4, 1)),
        np.ones(3),
        np.array([0.0, 1.0, np.nan, 0.0]),
        np.array([0.0, 1.0, np.inf, 0.0]),
    ],
)
def test_all_margins_bound_even_after_first(scores):
    with pytest.raises(Invalid, match="wk265_scores"):
        e._checked((scores, 1), 4)


@pytest.mark.parametrize("length", [1, 2])
def test_margins_are_causal_even_when_decisions_match(length):
    class Leak(Probe):
        def scan(self, signal):
            scores, hit = super().scan(signal)
            if len(scores) == length:
                scores[0] = np.nextafter(scores[0], 0)
            return scores, hit

    with pytest.raises(Invalid, match="wk265_noncausal"):
        e.Observer(Leak())(pcm())


@pytest.mark.parametrize("value", [np.inf, np.nan, 1.0, -1.5, 0.1])
def test_data_must_be_finite_exact_s16(value):
    a = pcm().copy()
    a[0] = value
    a.flags.writeable = False
    with pytest.raises(Invalid):
        e.Observer(Probe())(a)


@pytest.mark.parametrize(
    "make",
    [
        lambda x: x.copy(),
        lambda x: x[:-1],
        lambda x: x[:0],
        lambda x: x.reshape(5, -1),
        lambda x: x[::-1],
        lambda x: x.astype(np.float64),
    ],
)
def test_bad_pcm_rejected_before_measuring(make):
    obs = e.Observer(Probe())
    with pytest.raises(Invalid, match="wk265_input"):
        obs(make(pcm()))
    assert not obs.inventory


def test_padding_cannot_mask_duplicates_or_signal():
    x = pcm(2).copy()
    x[1] = -1.0
    x.flags.writeable = False
    y = np.frombuffer(x[::-1].tobytes(), dtype=np.float32)
    with pytest.raises(Invalid, match="wk265_cohort"):
        e.Observer(Probe())(x, unpadded=4 * e.FRAME)
    obs = e.Observer(Probe(), reserve=True)
    with pytest.raises(Invalid, match="wk265_cohort"):
        obs(x)
    assert obs(x, unpadded=2 * e.FRAME + 2) is None
    assert obs.inventory == [
        e._marks((x[: e.FRAME + 1] * 32768).astype("<i2").tobytes())
    ]
    for n in (0, 1, 2 * e.FRAME, 4 * e.FRAME + 1, 4 * e.FRAME - 1):
        with pytest.raises(Invalid):
            obs(x, unpadded=n)
    with pytest.raises(Invalid, match="wk265_padding"):
        # The reversed nonzero sample is penultimate. Dropping the
        # final zero is allowed, dropping those last two samples is not.
        obs(y, unpadded=4 * e.FRAME - 4)
    assert obs(y, unpadded=4 * e.FRAME - 2) is None


@pytest.mark.parametrize("peak", [32, -32, -32768])
def test_leak_by_shifted_prefix_only(peak):
    x = np.zeros(e.PREFIX, dtype="<i2")
    x[0] = peak
    raw = x.tobytes()
    a, b = e._marks(raw), e._marks(bytes(42) + raw + b"00")
    assert a[0] != b[0] and a[1] == b[1] and a[1] is not None
    assert e._marks(raw[:-2])[1] is None
    inv = {
        k: [(f"{k}-{i}", None) for i in range(n)]
        for k, n in dict(train=2916, **e.SIZES).items()
    }
    assert not e.overlap(inv)["veto"]
    inv["reserve"][0], inv["train"][0] = b, a
    out = e.overlap(inv)
    assert out["veto"] and out["exact"]["train/reserve"] == dict(pcm=0, prefix=1)
    inv["ba1"][0] = a
    assert e.overlap(inv)["exact"]["train/ba1"] == dict(pcm=1, prefix=1)
    del inv["wn4"][-1]
    with pytest.raises(Invalid, match="wk265_population"):
        e.overlap(inv)


def corpus():
    bank = []
    spans = []
    for group in range(60):
        for role in e.ROLES:
            for voice in range(3):
                for profile in range(2):
                    key = SimpleNamespace(
                        line=SimpleNamespace(group=group, role=role),
                        voice=voice,
                        profile=profile,
                    )
                    bank.append((key, bytes(2 * e.FRAME - 2)))
                    spans.append([[2 if role in e.NEGATIVE else 1, 1, 400]])
    return bank, spans


def test_partition_and_reserve_exact_inventory():
    bank, spans = corpus()
    train, held = e.partition(bank, spans)
    assert (len(train), len(held)) == (2916, 324)
    assert {x[0][0] for x in held} == set(e.HOLD)
    obs = e.Observer(Probe(), reserve=True)
    spans[0][0][0] = -1
    assert held[0][2][0] == 2
    f = e.reserve(held, obs, False)
    assert f["cases"] == 324 and f["blockers"] == ["missed_on", "missed_off"]
    assert obs.inventory == [e._marks(bank[0][1])] * 324
    assert e.reserve(held, e.Observer(Probe(), reserve=True), True) == f
    assert e.reserve(held, lambda *_a, **_kw: 1, False)["blockers"] == ["control"]
    bad = deepcopy(held)
    bad[-1] = (*bad[-1][:2], (True, 1, 400))
    with pytest.raises(Invalid, match="wk265_span"):
        e.reserve(bad, e.Observer(Probe(), reserve=True), False)
    bank[-1] = bank[0]
    with pytest.raises(Invalid, match="wk265_cell"):
        e.partition(bank, spans)


@pytest.mark.parametrize(
    "pos,result",
    [
        (None, "miss"),
        (1, "before_onset"),
        (2, "inside_token"),
        (3, "timely"),
        (13, "timely"),
        (14, "late"),
    ],
)
def test_symbol_boundary_is_not_an_oracle_for_the_detector(pos, result):
    assert e._stage(pos, 1280, 3840) == result


def test_repeated_pcm_requires_identical_margins_even_without_a_new_hit():
    class Offset(Probe):
        delta = 0.0

        def scan(self, signal):
            scores, first = super().scan(signal)
            scores[0] -= self.delta
            return scores, first

    p = Offset()
    o = e.Observer(p)
    assert o(pcm()) == 3
    p.delta = 0.01
    with pytest.raises(Invalid, match="wk265_duplicate_scores"):
        o(pcm())

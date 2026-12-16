"""Synthetic, model-free evidence for the prespecified HF1 rules."""

import copy
import json
from fractions import Fraction
from importlib import import_module
from itertools import product

import pytest

from experiment import Invalid

np = pytest.importorskip("numpy")
hf = import_module("hybrid_wake")


def vector(*entries, n=30):
    a = np.zeros(n, dtype=np.float32)
    for end, value in entries:
        a[end - 1] = value
    return a


def at(p, q):
    return hf.scan(vector((12, p)), vector((12, q)))["first"]


def test_gate_is_the_exact_float32_reference_and_ties_count_once():
    gate = np.float32(0.9)
    below = np.nextafter(gate, np.float32(0))
    assert hf.GATE == float(gate) and hf.GATE < 0.9
    assert at(below, below) == dict.fromkeys(hf.ARMS)
    assert at(gate, gate) == dict.fromkeys(hf.ARMS, 12)
    assert at(1.0, 1.0) == dict.fromkeys(hf.ARMS, 12)
    assert list(at(gate, 0.0).values()) == [12, None, 12, 12, None]
    assert list(at(0.0, gate).values()) == [None, 12, 12, None, None]
    assert list(at(0.0, 1.0).values()) == [None, 12, 12, None, None]


@pytest.mark.parametrize("high", [0.9, 0.95, 0.975, 0.99, 1.0])
def test_nearest_float32_values_on_each_side_of_odds_boundary(high):
    # Independent rational comparison. The cap matters most on saturated heads.
    p = min(Fraction(float(np.float32(high))), Fraction(99, 100))
    edge = 19 * (1 - p) / (p + 19 * (1 - p))
    q = np.float32(float(edge))
    for other in [np.nextafter(q, np.float32(0)), q, np.nextafter(q, np.float32(1))]:
        expected = 12 if Fraction(float(other)) > edge else None
        assert at(other, high)["supplement"] == expected
        assert at(other, high)["symmetric"] == expected
        assert at(high, other)["symmetric"] == expected
        assert at(high, other)["supplement"] == 12


def test_a_saturated_high_cannot_turn_tiny_support_into_a_trigger():
    assert at(1, np.finfo(np.float32).tiny)["symmetric"] is None
    assert at(0.16, 1)["supplement"] is None
    assert at(0.162, 1)["supplement"] == 12
    assert at(0.95, 0.5)["symmetric"] is None
    assert at(0.95, 0.51)["symmetric"] == 12


@pytest.mark.parametrize("lag", range(8))
def test_the_six_frame_maximum_has_no_off_by_one_or_future(lag):
    support = vector((12, 0.8))
    high = vector((12 + lag, 0.9))
    expected = 12 + lag if lag < 6 else None
    assert hf.scan(support, high)["first"]["supplement"] == expected
    assert hf.scan(high, support)["first"]["symmetric"] == expected
    # Once the old high is gone, a late weak peer must not revive it.
    if lag:
        assert (
            hf.scan(high * np.float32(0.8), vector((12, 1)))["first"]["supplement"]
            is None
        )


def test_later_high_gets_its_own_time_and_cannot_backdate_the_first():
    p12, lm1 = vector((17, 0.92)), vector((12, 0.91))
    first = hf.scan(p12, lm1)["first"]
    assert first == {
        "p12": 17,
        "lm1": 12,
        "union": 12,
        "supplement": 17,
        "symmetric": 17,
    }
    separated = hf.scan(vector((18, 0.92)), lm1)
    assert separated["first"]["symmetric"] is None


def test_two_pulse_grid_against_independent_rational_oracle():
    values = (0, 0.001, 0.16, 0.162, 0.5, 0.7, 0.9, 0.95, 1)
    gate = float(np.float32(0.9))

    def confirmed(high, peer):
        p = min(Fraction(float(high)), Fraction(99, 100))
        q = Fraction(float(max(peer)))
        return high >= gate and p * q > 19 * (1 - p) * (1 - q)

    # Keep the last six values in queues, independent of the scan's indexing.
    for lag, p0, p1, q0, q1 in product(
        [1, 5, 6], values[::2], values, values[::2], values
    ):
        a = vector((12, p0), (12 + lag, p1), n=20)
        b = vector((12, q0), (12 + lag, q1), n=20)
        pa, pb, expected = [], [], [None] * 5
        for t, (x, y) in enumerate(zip(a.tolist(), b.tolist(), strict=True), 1):
            pa, pb = (pa + [x])[-6:], (pb + [y])[-6:]
            supplement = x >= gate or confirmed(y, pa)
            symmetric = confirmed(x, pb) or confirmed(y, pa)
            flags = (x >= gate, y >= gate, max(x, y) >= gate, supplement, symmetric)
            for i, hit in enumerate(flags):
                if hit and expected[i] is None:
                    expected[i] = t
        assert list(hf.scan(a, b)["first"].values()) == expected


def test_every_prefix_matches_the_final_causal_scan_and_never_mutates_scores():
    rng = np.random.default_rng(20261216)
    choices = np.array([0, 0.01, 0.2, 0.5, 0.8, 0.9, 1], dtype=np.float32)
    for _ in range(20):
        x = rng.choice(choices, (2, 45))
        x[:, :11] = 0
        original = x.copy()
        x.flags.writeable = False
        full = hf.scan(*x)
        assert full["frames"] == 45
        for i in range(12, 46):
            truncated = hf.scan(*x[:, :i])
            assert truncated == {
                "frames": i,
                "first": {
                    a: end if end is not None and end <= i else None
                    for a, end in full["first"].items()
                },
            }
        assert np.array_equal(x, original)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        vector().tolist(),
        vector().astype(np.float64),
        vector().astype(np.int16),
        vector()[:, None],
        np.ma.array(vector()),
        vector(n=0),
        vector(n=11),
        vector(n=29),
        vector((11, 0.00001)),
        vector((1, 1)),
        *[vector((30, value)) for value in (np.nan, np.inf, -np.inf, 1.01, -0.001)],
    ],
)
def test_reject_incompatible_or_invalid_vectors_even_after_a_good_peak(bad):
    good = vector((12, 1.0))
    with pytest.raises(Invalid, match="hf1_vectors"):
        hf.scan(good, bad)
    with pytest.raises(Invalid, match="hf1_vectors"):
        hf.scan(bad, good)


def add(data, key, a=(), b=(), *, named=True, request=True, onset=16 * 1280):
    cases, rows = data
    cases[key] = dict(
        id=key,
        split="tune",
        named=named,
        request=request,
        onset=onset,
        samples=30 * 1280,
    )
    rows[key] = hf.scan(vector(*a), vector(*b))


def positive_grid():
    data = {}, {}
    for i in range(98):
        add(data, f"a{i}", [(19, 0.93)], [(18, 0.8)])
    add(data, "new", [(18, 0.8)], [(19, 0.93)])
    for i in range(3):
        add(data, f"miss{i}")
    add(data, "quiet", named=False, request=False)
    add(data, "named", [(19, 0.8)], [(18, 0.4), (20, 0.93)], request=False)
    return data


def test_tune_pairing_distinguishes_named_nonorders_and_prevents_authority():
    data = positive_grid()
    original = copy.deepcopy(data)
    result = hf.summarize(*data)
    assert data == original and result == json.loads(
        json.dumps(result, allow_nan=False)
    )
    assert result["synthetic_only"] and not result["production_authorized_by_report"]
    assert not result["opens_reserve"]
    assert result["unblocked_candidates"] == ["supplement", "symmetric"]
    for arm in hf.CANDIDATES:
        report = result["reports"][arm]
        assert report["requests"]["reference"]["hits"] == 98
        assert report["requests"]["candidate"]["hits"] == 99
        assert report["gained_timely"] == ["new"]
        assert report["timely_requests"]["lost"] == []
        assert report["unnamed"]["gained"] == []
        assert report["named_nonorders"]["gained"] == ["named"]
        assert report["paired_timely_delta_ms"]["n"] == 98


def test_no_gain_or_unconfirmed_input_blocks_despite_preserved_reference():
    cases, rows = positive_grid()
    rows["new"] = hf.scan(vector(), vector((23, 1)))
    result = hf.summarize(cases, rows)
    assert result["reports"]["union"]["gained_timely"] == ["new"]
    assert not result["unblocked_candidates"]
    assert result["blockers"]["supplement"] == ["no_timely_gain"]


def test_equal_totals_cannot_compensate_for_a_lost_request_or_new_control():
    data = positive_grid()
    # A confirmed gain is cancelled numerically by losing a P12-only request.
    add(data, "a1", [(21, 0.95)])
    add(data, "quiet", [(24, 0.99)], named=False, request=False)
    add(data, "new_control", [(17, 0.75)], [(19, 1.0)], named=False, request=False)
    result = hf.summarize(*data)
    report = result["reports"]["symmetric"]
    assert (
        report["requests"]["reference"]["hits"]
        == report["requests"]["candidate"]["hits"]
    )
    assert report["requests"]["lost"] == ["a1"]
    assert report["unnamed"]["gained"] == ["new_control"]
    assert report["unnamed"]["lost"] == ["quiet"]
    assert set(result["blockers"]["symmetric"]) == {
        "request_lost",
        "timely_request_lost",
        "new_unnamed",
    }
    assert "new_unnamed" in result["blockers"]["supplement"]
    assert not result["unblocked_candidates"]


def test_exact_onset_is_premature_and_a_second_high_cannot_rescue_it():
    data = positive_grid()
    add(data, "a0", [(16, 0.8), (19, 0.99)], [(16, 0.9), (19, 0.95)])
    add(data, "new", [(16, 0.8)], [(16, 0.99)])
    add(data, "named", [(15, 0.8)], [(16, 1)], request=False)
    result = hf.summarize(*data)
    report = result["reports"]["supplement"]
    assert report["premature"]["gained"] == ["a0", "named", "new"]
    assert report["timing"]["candidate"]["premature"] == 2
    assert report["premature_by_group"]["named_nonorders"]["gained"] == ["named"]
    assert report["requests"]["gained"] == ["new"] and not report["gained_timely"]
    assert report["timely_requests"]["lost"] == ["a0"]
    assert set(result["blockers"]["supplement"]) == {
        "premature_crossings",
        "timely_floor",
        "timely_request_lost",
        "new_premature",
        "no_timely_gain",
    }
    add(data, "new", [(16, 0.8)], [(16, 0.99)], onset=16 * 1280 - 1)
    assert hf.summarize(*data)["reports"]["supplement"]["gained_timely"] == ["new"]


def test_removing_an_early_crossing_is_not_a_previously_missing_request():
    data = positive_grid()
    add(data, "new", [(12, 0.9), (20, 0.91)], [(20, 0.9)])
    result = hf.summarize(*data)
    report = result["reports"]["symmetric"]
    assert report["premature"]["lost"] == ["new"]
    assert report["timely_requests"]["gained"] == ["new"]
    assert not report["gained_timely"] and result["blockers"]["symmetric"] == [
        "no_timely_gain"
    ]


@pytest.mark.parametrize(
    "field,bad",
    [
        ("named", 1),
        ("named", False),
        ("request", None),
        ("onset", True),
        ("onset", -1),
        ("onset", 30 * 1280),
        ("samples", 30 * 1280 + 1),
        ("id", "alien"),
        ("split", "guard"),
        ("schema", "private"),
    ],
)
def test_refuse_unpaired_labels(field, bad):
    cases, rows = positive_grid()
    cases["a0"][field] = bad
    with pytest.raises(Invalid):
        hf.summarize(cases, rows)


@pytest.mark.parametrize(
    "change",
    [
        {"p12": True},
        {"lm1": 11},
        {"symmetric": 31},
        {"extra": None},
        {"union": None},
        {"supplement": 18},
        {"symmetric": 17},
        {"lm1": 20, "symmetric": None},
    ],
)
def test_refuse_impossible_or_corrupted_receipts(change):
    cases, rows = positive_grid()
    rows["a0"]["first"].update(change)
    with pytest.raises(Invalid):
        hf.summarize(cases, rows)


def test_no_truncation_reordering_or_silent_drops():
    cases, rows = positive_grid()
    for bad in [{}, dict(reversed(rows.items())), dict(list(rows.items())[1:])]:
        with pytest.raises(Invalid):
            hf.summarize(cases, bad)
    rows["a0"]["frames"] -= 1
    with pytest.raises(Invalid):
        hf.summarize(cases, rows)

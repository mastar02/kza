"""WK249-H. Synthetic SC2 crossings and HF2 paired counts only."""

from itertools import cycle, product

import pytest
from experiment import Invalid
from hybrid_run import encode
import temporal_transfer as transfer
from test_temporal_transfer import _groups, _hf2
from test_temporal_transfer_check import _replace


@pytest.mark.parametrize("gain,other", [(4, 5), (5, 4)])
def test_isolated_hf2_gain_change_cannot_move_the_five_request_boundary(gain, other):
    groups = _groups(gain=gain)
    verdict = transfer._verdict(groups)["union"]
    assert verdict == ({"hf2": ["fewer_than_five_new"]} if gain == 4 else {})
    full = groups["hf2"]["summary"]["full"]
    pair = full["paired"]["union"]["timely_requests"]
    assert pair == dict(both=100, gained=gain, lost=0, neither=92 - gain)
    full["arms"]["union"]["timely_requests"] = 100 + other
    with pytest.raises(Invalid, match="^wk233_hf_pair$"):
        transfer._verdict(groups)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("arms.union.timely_requests", 105.0, "counts"),
        ("arms.p12.timely_requests", 101, "hf_pair"),
        ("arms.adapt.timely_requests", 193, "hf_size"),
        ("arms.intersection.control_exposures", 1, "hf_pair"),
        ("arms.union.timely_off", 4, "hf_pair"),
        ("arms.union.request_timing.in_window", 104, "hf_times"),
        ("paired.union.timely_requests.gained", True, "counts"),
        ("paired.adapt.timely_requests.lost", 0, "hf_pair"),
        ("paired.union.timely_off.neither", -1, "counts"),
        ("paired.union.crossed.both", 99, "hf_pair"),
        ("paired.union.new_timely_off", 0, "hf_changes"),
        ("paired.union.late_to_timely", 1, "hf_changes"),
        ("paired.union.unsafe_advance", 1, "hf_advance"),
        ("paired.union.new_phonetic", 0, "hf_changes"),
        ("paired.union.new_mention", True, "counts"),
        ("paired.union.new_named_nonorder", 65, "hf_changes"),
        ("paired.union.control_exposures.gained", 0, "hf_pair"),
    ],
)
def test_full_wave_counts_must_be_consistent_before_applying_vetoes(
    field, value, reason
):
    groups = _groups(exposure=True)
    hf = groups["hf2"]
    full = hf["summary"]["full"]
    _replace(full, field, value)
    # Recomputing the old reason list cannot make an impossible count valid.
    hf["blockers"] = {
        a: transfer.sc2.adapt_score._blockers(p) for a, p in full["paired"].items()
    }
    with pytest.raises(Invalid, match=f"^wk233_{reason}$"):
        transfer._verdict(groups)


@pytest.mark.parametrize("transfer_to", ["mention", "named_nonorder"])
def test_an_equal_number_of_new_controls_cannot_be_moved_to_another_class(transfer_to):
    groups = _groups(exposure=True)
    item = groups["hf2"]["summary"]["full"]["paired"]["union"]
    assert item["new_phonetic"] == 1
    item["new_phonetic"] = 0
    item["new_" + transfer_to] = 1
    groups["hf2"]["blockers"]["union"] = ["new_" + transfer_to]
    with pytest.raises(Invalid, match="^wk233_sc_partition$"):
        transfer._verdict(groups)


def test_all_first_hit_combinations_keep_losses_distinct_from_net_gain():
    times = (None, 25, 33, 34, 43, 53, 54, 67)
    pairs = list(product(times, repeat=2))
    groups = _groups()
    # All 64 combinations per group, including replacement of a P12 hit
    # by a premature one, late-to-timely, the inclusive tail and an equal tie.
    rotations = {
        k: cycle(pairs) for k in ("request", *transfer.sc2.adapt_score.CONTROLS)
    }
    groups["hf2"] = _hf2(0, False, lambda _, c: next(rotations[c.group]))
    before = encode(groups)
    verdict = transfer._verdict(groups)
    row = groups["hf2"]["summary"]["full"]["paired"]["union"]
    assert row["timely_requests"]["gained"] and row["timely_requests"]["lost"]
    assert row["unsafe_advance"] and row["late_to_timely"]
    assert "timely_lost" in verdict["union"]["hf2"]
    assert encode(groups) == before


@pytest.mark.parametrize("split", ["tune", "guard", "holdout"])
@pytest.mark.parametrize("key", ["unnamed", "named_nonorders"])
def test_control_veto_is_based_on_an_actual_addition_in_that_group(split, key):
    groups = _groups(exposure=True)
    arm = groups[split]["groups"][key]["union"]
    arm["any_added"] = 1 - arm["any_added"]
    with pytest.raises(Invalid, match="^wk233_grid_delta$"):
        transfer._verdict(groups)


@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("requests.union.timely_gained", True, "counts"),
        ("off.union.timely_lost", 1, "grid_pair"),
        ("controls.union.any_added", 0, "grid_delta"),
        ("requests.adapted.premature_added", 1, "grid_delta"),
        ("requests.union.late_added", 1, "grid_delta"),
        ("unnamed.paired.adapted_only", 0, "grid_order"),
    ],
)
def test_ba1_pairs_have_bounded_integer_transitions(key, value, reason):
    groups = _groups(exposure=True)
    _replace(groups["holdout"]["groups"], key, value)
    with pytest.raises(Invalid, match=f"^wk233_{reason}$"):
        transfer._verdict(groups)


def test_a_consistent_false_profile_total_does_not_rewrite_the_whole_grid():
    groups = _groups()
    other = _groups(exposure=True)
    groups["guard"]["profiles"] = other["guard"]["profiles"]
    with pytest.raises(Invalid, match="^wk233_sc_partition$"):
        transfer._verdict(groups)

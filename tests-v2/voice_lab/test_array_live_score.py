"""Invented AR429 publication pairs. No PCM, model or historical receipts."""

from copy import deepcopy
from itertools import product
import json

import pytest

import array_live_score as score
from experiment import Invalid


def _grid(reserve=False):
    if reserve:
        sources = product(range(2), range(35), range(4))
        profiles = ("gain", "equal", "opposite", "echo", "skew")
    else:
        sources = product(range(3), range(58), range(1))
        profiles = ("clear", "gain", "impact", "tie")
    rows = []
    for _, phrase, _ in sources:
        for profile, rotation, _ in product(
            profiles, range(4 if reserve else 1), range(2)
        ):
            rows.append(
                dict(
                    index=len(rows),
                    request=phrase < (15 if reserve else 17),
                    profile=profile,
                    rotation=rotation,
                    before=[],
                    after=[],
                )
            )
    return rows


def _event(role, **changes):
    return (
        dict(
            role=role,
            start=1280,
            samples=17920,
            solo=False,
            ambiguous=True,
            clipped=False,
            recovered=False,
            full=True,
        )
        | changes
    )


def _set(rows, index, old, new):
    rows[index].update(before=old, after=new)


def _improve(rows, start):
    _set(rows, start, [_event(0)], [_event(0)])
    _set(rows, start + 1, [_event(1)], [_event(0)])


@pytest.fixture
def tune():
    rows = _grid()
    for start in (12, 20):
        _improve(rows, start)
    return rows


def _counts_only(mapping):
    assert type(mapping) is dict and mapping
    for value in mapping.values():
        if type(value) is dict:
            _counts_only(value)
        else:
            assert type(value) is int and value >= 0


def test_two_sustained_gains_and_separate_control_review(tune):
    # A control changes from one ambiguous non-source to another, in both orders.
    for i in (200, 201):
        _set(tune, i, [_event(1)], [_event(3)])
    frozen = deepcopy(tune)
    out = score.report(tune, reserve=False)
    assert tune == frozen and json.loads(json.dumps(out)) == out
    assert out["veto"] == []
    assert out["changed"] == [13, 21, 200, 201]
    assert out["controls_changed"] == [200, 201]
    assert out["reasons"]["role_changed"] == out["changed"]
    assert out["reasons"]["source_gained"] == [13, 21]
    assert out["reasons"]["order_reduced"] == [12, 20]
    _counts_only(out["groups"])
    _counts_only(out["profiles"])
    g = out["groups"]
    for name, n in (
        ("all", 1392),
        ("requests", 408),
        ("controls", 984),
        ("focus", 2),
        ("outside", 1390),
    ):
        panel = g[name]
        assert panel["positions"]["n"] == n
        assert panel["mixtures"]["n"] == n // 2
        assert panel["mixtures"]["rotation_compared"] == 0
        assert panel["mixtures"]["order_compared"] == n // 2
        a, b = panel["by_order"].values()
        assert a["n"] == b["n"] == n // 2
        for key, count in panel["positions"].items():
            assert count == a[key] + b[key]
    assert g["all"]["positions"]["after_unpublished"] == 1392 - 6
    assert g["requests"]["positions"]["source_gained"] == 2
    assert g["requests"]["mixtures"]["sustained_request_gain"] == 2
    assert g["controls"]["mixtures"]["changed"] == 1
    focus = g["focus"]
    assert focus["by_order"]["forward"]["source_gained"] == 0
    assert focus["by_order"]["reverse"]["source_gained"] == 1
    assert focus["mixtures"]["order_before"] == 1
    assert focus["mixtures"]["order_after"] == 0
    assert focus["mixtures"]["after_all_source"] == 1
    assert focus["mixtures"]["sustained_gain"] == 1
    assert out["profiles"]["impact"]["requests"]["positions"]["source_gained"] == 2
    assert out["profiles"]["clear"]["controls"]["positions"]["changed"] == 2


def test_previous_source_in_both_orders_and_control_gains_cannot_clear_veto():
    rows = _grid()
    for i in (12, 13):
        _set(rows, i, [_event(0)], [_event(0)])
    _improve(rows, 200)
    out = score.report(rows, reserve=False)
    assert out["veto"] == ["focus_not_improved", "outside_not_sustained"]
    assert out["groups"]["focus"]["mixtures"]["after_all_source"] == 1
    assert out["groups"]["focus"]["mixtures"]["sustained_gain"] == 0
    c = out["groups"]["controls"]["mixtures"]
    assert c["sustained_gain"] == 1 and not c["sustained_request_gain"]


def test_a_previous_delivery_disappears_even_if_another_is_added(tune):
    _set(tune, 12, [_event(1)], [])
    _set(tune, 14, [], [_event(0)])
    out = score.report(tune, reserve=False)
    p = out["groups"]["all"]["positions"]
    assert p["before_publications"] == p["after_publications"]
    assert p["added_count"] == p["lost_count"] == p["single_to_empty_role1"] == 1
    assert p["source_gained"] == 2
    assert out["reasons"]["publication_lost"] == [12]
    assert out["reasons"]["publication_added"] == [14]
    assert {"publication_lost", "publication_added", "focus_not_improved"} <= set(
        out["veto"]
    )


def test_new_publication_cannot_substitute_for_a_prior_singleton(tune):
    _set(tune, 12, [], [_event(0)])
    out = score.report(tune, reserve=False)
    p = out["groups"]["focus"]
    assert p["positions"]["source_gained"] == 1
    assert p["mixtures"]["after_all_source"] == 1
    assert p["mixtures"]["sustained_gain"] == 0
    assert out["veto"] == ["focus_not_improved", "publication_added"]


def test_source_lost_to_silence_is_distinct_from_switching_to_another_role(tune):
    for i in (0, 1):
        _set(tune, i, [_event(0)], [])
    out = score.report(tune, reserve=False)
    assert out["reasons"]["request_source_lost"] == [0, 1]
    p = out["groups"]["requests"]["positions"]
    assert p["source_lost"] == 0 and p["single_to_empty_role0"] == 2
    assert out["reasons"]["full_lost"] == [0, 1]
    assert out["veto"] == ["full_lost", "publication_lost", "request_source_lost"]


def test_unchanged_duplicate_is_still_multiple_but_not_a_new_publication(tune):
    for i in (0, 1):
        _set(tune, i, [_event(1), _event(2)], [_event(1), _event(2)])
    out = score.report(tune, reserve=False)
    assert out["changed"] == [13, 21]
    assert out["reasons"]["duplicate"] == [0, 1]
    assert out["veto"] == ["duplicate"]


def test_wider_full_span_and_role_gain_permitted_on_ambiguous_material(tune):
    for i in (20, 21):
        _set(tune, i, [_event(3, full=False)], [_event(0, start=0, samples=112000)])
    out = score.report(tune, reserve=False)
    assert out["veto"] == []
    p = out["groups"]["outside"]["positions"]
    assert p["full_gained"] == p["source_gained"] == 2
    assert p["before_published"] == p["after_published"] == 2


def test_gain_cannot_hide_loss_in_opposite_order(tune):
    _set(tune, 20, [_event(0)], [_event(1)])
    out = score.report(tune, reserve=False)
    p = out["groups"]["outside"]["positions"]
    assert p["before_single_source"] == p["after_single_source"] == 1
    assert p["source_gained"] == p["source_lost"] == 1
    assert out["reasons"]["request_source_lost"] == [20]
    assert out["veto"] == ["outside_not_sustained", "request_source_lost"]


@pytest.mark.parametrize(
    "old,new,reason",
    [
        (_event(1, ambiguous=False), _event(2, ambiguous=False), "clear_changed"),
        (
            _event(1, ambiguous=False),
            _event(1, ambiguous=False, solo=True),
            "clear_changed",
        ),
        (_event(1), _event(1, ambiguous=False), "ambiguity_removed"),
        (_event(1), _event(1, recovered=True), "recovered_added"),
        (_event(1), _event(1, clipped=True), "clipped_added"),
        (_event(1), _event(2, full=False), "full_lost"),
        (_event(1), _event(1, start=2560, samples=16640), "later_start"),
        (_event(1), _event(1, start=0, samples=18560), "earlier_end"),
    ],
)
def test_safety_or_either_edge_vetoes_even_on_a_control(tune, old, new, reason):
    for i in (200, 201):
        _set(tune, i, [old], [new])
    out = score.report(tune, reserve=False)
    assert out["controls_changed"] == [200, 201]
    assert out["reasons"][reason] == [200, 201]
    assert out["veto"] == [reason]


def test_added_duplicate_and_new_cut_in_unmatched_suffix(tune):
    for i in (0, 1):
        _set(tune, i, [_event(0)], [_event(0), _event(0, clipped=True)])
    out = score.report(tune, reserve=False)
    assert out["veto"] == ["clipped_added", "duplicate", "publication_added"]
    p = out["groups"]["requests"]["positions"]
    assert p["after_multiple"] == p["added_count"] == p["after_clipped"] == 2
    assert p["source_lost"] == 0


def test_order_identity_includes_flags_and_geometry_without_role_change(tune):
    # The control arm already disagrees on coverage. The new disagreement
    # in interval geometry still needs a veto.
    _set(tune, 0, [_event(1, full=False)], [_event(1, samples=18560)])
    _set(tune, 1, [_event(1)], [_event(1)])
    out = score.report(tune, reserve=False)
    m = out["profiles"]["clear"]["requests"]["mixtures"]
    assert m["order_before"] == m["order_after"] == 1
    assert m["order_increased"] == m["order_reduced"] == 1
    assert m["order_role_increased"] == 0
    assert out["reasons"]["full_gained"] == [0]
    assert out["reasons"]["samples_changed"] == out["reasons"]["end_changed"] == [0]
    assert out["veto"] == ["order_increased"]


@pytest.mark.parametrize(
    "fixed,old,new",
    [
        # Differences in both duration and end grow. The last sample may be
        # beyond 112000, the limit applies to the duration only.
        ((1280, 17920), (1280, 18560), (1280, 112000)),
        # Isolate growth in duration alone, then end alone.
        ((1280, 17920), (3840, 19200), (2560, 20480)),
        ((1280, 19840), (2560, 17920), (2560, 21760)),
    ],
)
def test_widening_existing_order_gaps_vetoes_once(tune, fixed, old, new):
    def event(span):
        return [_event(2, start=span[0], samples=span[1])]

    _set(tune, 0, event(fixed), event(fixed))
    _set(tune, 1, event(old), event(new))
    out = score.report(tune, reserve=False)
    assert out["veto"] == ["order_increased"]
    assert out["reasons"]["order_increased"] == [0]
    m = out["profiles"]["clear"]["requests"]["mixtures"]
    assert m["order_before"] == m["order_after"] == m["order_increased"] == 1


def test_start_gap_grows_while_end_gap_shrinks(tune):
    _set(tune, 0, [_event(1, start=2560)], [_event(1, start=2560, samples=19200)])
    _set(tune, 1, [_event(1, samples=21760)], [_event(1, start=0, samples=23040)])
    out = score.report(tune, reserve=False)
    assert out["veto"] == ["order_increased"]
    m = out["profiles"]["clear"]["requests"]["mixtures"]
    assert m["order_increased"] == m["order_reduced"] == 1


def test_publication_count_gap_grows_and_unmatched_full_suffix_is_lost(tune):
    # Old orders publish 3 vs 2, new orders publish 3 vs 1.
    a = [_event(1), _event(2), _event(3)]
    _set(tune, 0, a, a)
    _set(tune, 1, a[:2], a[:1])
    _set(tune, 2, [_event(2, full=False)], [])
    out = score.report(tune, reserve=False)
    assert out["reasons"]["order_increased"] == [0]
    assert out["reasons"]["full_lost"] == [1]
    assert out["reasons"]["publication_lost"] == [1, 2]


def test_missing_publication_does_not_resolve_a_role_gap():
    rows = _grid()
    _set(rows, 0, [_event(1)], [])
    _set(rows, 1, [_event(2)], [_event(2)])
    _set(rows, 2, [], [_event(2)])
    _set(rows, 3, [], [_event(2, full=False)])
    result = score.report(rows, reserve=False)
    assert result["reasons"].get("order_role_reduced", []) == []
    panel = result["profiles"]["clear"]["requests"]["mixtures"]
    assert panel["order_reduced"] == panel["order_role_reduced"] == 0
    assert panel["order_disappeared"] == 1
    assert result["reasons"]["full_gained"] == [2]


def test_removing_only_the_longer_suffix_does_not_resolve_count_gap():
    rows = _grid()
    _set(rows, 0, [_event(1)], [])
    result = score.report(rows, reserve=False)
    panel = result["profiles"]["clear"]["requests"]["mixtures"]
    assert panel["order_after"] == 0 and panel["order_reduced"] == 0
    assert panel["order_disappeared"] == 1


@pytest.mark.parametrize("axis", ["order", "rotation"])
@pytest.mark.parametrize("shrink", ["first", "both"])
def test_a_lost_leading_event_cannot_make_a_displaced_role_look_stable(axis, shrink):
    rows = _grid(True)
    second = 1 if axis == "order" else 2
    _set(rows, 0, [_event(1), _event(2)], [_event(2)])
    _set(
        rows,
        second,
        [_event(2), _event(2)],
        [_event(2)] * (2 if shrink == "first" else 1),
    )
    panel = score._variation([rows[0], rows[second]], axis)
    assert panel[axis + "_role_before"]
    assert not panel[axis + "_role_after"]
    assert not panel[axis + "_role_reduced"]
    assert not panel[axis + "_reduced"]
    assert panel[axis + "_disappeared"]


def test_filling_a_missing_delivery_can_resolve_a_count_gap(tune):
    _set(tune, 0, [], [_event(1)])
    _set(tune, 1, [_event(1)], [_event(1)])
    panel = score._variation(tune[:2], "order")
    assert panel["order_before"] and not panel["order_after"]
    assert panel["order_reduced"] and not panel["order_disappeared"]


def test_role_substitution_and_inversion_do_not_magnify_order_gaps(tune):
    # Controls isolate categorical variation from the request source veto.
    for i, (old, new) in enumerate(
        ((1, 1), (2, 3), (1, 0), (0, 1), (1, 2), (1, 2)), 200
    ):
        _set(tune, i, [_event(old)], [_event(new)])
    # Opposite signed duration difference, same absolute magnitude.
    _set(tune, 206, [_event(1)], [_event(1, samples=19200)])
    _set(tune, 207, [_event(1, samples=18560)], [_event(1, samples=18560)])
    out = score.report(tune, reserve=False)
    assert not out["veto"]
    assert out["reasons"]["order_role_pair_changed"] == [200, 202]
    m = out["groups"]["controls"]["mixtures"]
    assert (
        m["order_role_before"]
        == m["order_role_after"]
        == m["order_role_pair_changed"]
        == 2
    )
    assert m["order_increased"] == m["order_reduced"] == 0


def test_rotation_pair_changes_stay_separate_from_order_veto():
    rows = _grid(True)
    # Several discordant rotation pairs in each order. All keep matching
    # their opposite arrival order within each individual rotation.
    for i in range(2400, 2408):
        if i < 2404:
            _set(rows, i, [_event(1)], [_event(1)])
        else:
            _set(rows, i, [_event(2, samples=18560)], [_event(3, samples=19200)])
    out = score.report(rows, reserve=True)
    assert out["veto"] == ["outside_not_sustained"]
    assert out["reasons"]["rotation_role_pair_changed"] == [2400]
    m = out["groups"]["controls"]["mixtures"]
    assert m["rotation_increased"] == m["rotation_role_pair_changed"] == 1
    assert m["rotation_role_increased"] == m["order_role_pair_changed"] == 0


def test_reserve_counts_once_per_mixture_across_both_axes():
    rows = _grid(True)
    for i, r in enumerate((1, 0, 1, 0, 2, 0, 2, 0)):
        _set(rows, i, [_event(r)], [_event(0)])
    # Rotation alone changes an unrelated control. Orders always match.
    for i in range(2400, 2408):
        _set(rows, i, [_event(2)], [_event(1 if i < 2404 else 2)])
    out = score.report(rows, reserve=True)
    assert not out["veto"]
    g = out["groups"]
    assert g.keys() == {"all", "requests", "controls"}
    assert out["profiles"].keys() == {"gain", "equal", "opposite", "echo", "skew"}
    assert out["changed"] == [0, 2, 4, 6, 2400, 2401, 2402, 2403]
    assert out["reasons"]["rotation_increased"] == [2400]
    assert out["reasons"]["rotation_reduced"] == out["reasons"]["order_reduced"] == [0]
    assert g["requests"]["positions"]["n"] == 4800
    assert g["controls"]["positions"]["n"] == 6400
    m = g["all"]["mixtures"]
    assert m["n"] == m["order_compared"] == m["rotation_compared"] == 1400
    assert m["changed"] == 2 and m["sustained_request_gain"] == 1
    assert m["order_before"] == m["rotation_before"] == m["rotation_after"] == 1
    assert m["order_after"] == 0
    assert g["controls"]["mixtures"]["rotation_role_increased"] == 1


def test_reserve_one_rotation_cannot_substitute_for_all_or_hide_new_order_dependence():
    rows = _grid(True)
    _improve(rows, 8)
    # Same number of discordant pairs, across different rotations.
    _set(rows, 10, [_event(2)], [_event(0)])
    _set(rows, 11, [_event(2)], [_event(2)])
    out = score.report(rows, reserve=True)
    m = out["groups"]["requests"]["mixtures"]
    assert m["order_role_increased"] == m["order_role_reduced"] == 1
    assert m["source_gained"] == 1 and m["sustained_gain"] == 0
    assert out["veto"] == ["order_increased", "outside_not_sustained"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("index", False),
        ("index", 1),
        ("rotation", False),
        ("rotation", 1),
        ("request", 1),
        ("request", False),
        ("profile", "impact"),
        ("extra", 0),
    ],
)
def test_calendar_fields_are_exact(tune, key, value):
    tune[0][key] = value
    with pytest.raises(Invalid, match="^ar429_calendar$"):
        score.report(tune, reserve=False)


def test_size_order_and_last_reserve_rotation(tune):
    for rows, reserve in (
        (tuple(tune), False),
        (tune[:-1], False),
        (tune, 0),
        (tune, True),
    ):
        with pytest.raises(Invalid, match="^ar429_size$"):
            score.report(rows, reserve=reserve)
    tune[0], tune[1] = tune[1], tune[0]
    with pytest.raises(Invalid, match="^ar429_calendar$"):
        score.report(tune, reserve=False)
    rows = _grid(True)
    rows[-1]["rotation"] = 2
    with pytest.raises(Invalid, match="^ar429_calendar$"):
        score.report(rows, reserve=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("role", True),
        ("role", 4),
        ("role", -1),
        ("samples", True),
        ("samples", 0),
        ("samples", 112640),
        ("samples", 641),
        ("start", False),
        ("start", 640),
        ("start", -1280),
        ("full", 0),
        ("clipped", 1),
        ("ambiguous", None),
        ("recovered", 0),
        ("solo", True),
        ("extra", 1),
    ],
)
def test_malformed_publication_even_at_last_position(tune, field, value):
    tune[-1]["after"] = [_event(0), _event(0)]
    tune[-1]["after"][-1][field] = value
    with pytest.raises(Invalid, match="^ar429_event$"):
        score.report(tune, reserve=False)


def test_empty_list_differs_from_absent_or_malformed_events(tune):
    tune[0]["before"] = None
    with pytest.raises(Invalid, match="^ar429_events$"):
        score.report(tune, reserve=False)
    tune[0]["before"] = [_event(0, solo=True, recovered=True, ambiguous=False)]
    with pytest.raises(Invalid, match="^ar429_event$"):
        score.report(tune, reserve=False)
    tune[0]["before"] = [_event(0)]
    del tune[0]["before"][0]["full"]
    with pytest.raises(Invalid, match="^ar429_event$"):
        score.report(tune, reserve=False)

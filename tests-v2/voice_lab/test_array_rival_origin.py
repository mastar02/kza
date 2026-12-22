"""AR378. A room objection may only withdraw confidence."""

from copy import deepcopy

import pytest

import array_rival_origin as d
from experiment import Invalid
from hybrid_run import encode
from test_array_house import _grid


def flags(**kw):
    return dict(dict.fromkeys(d.FLAGS, False), **kw)


def mark():
    return flags(eligible=True, one=True, two=True)


def _rows(slots, i):
    masks = [dict(flags(), origin="unpublished") for _ in slots]
    masks[i] = dict(mark(), origin="clear_other")
    return masks


def test_no_labels_readings_or_role_target_enter_the_classifier():
    slot = _grid()[1][8]
    fields = d.minimal(slot)
    assert fields.keys() == {"detected", "events"}
    assert fields["events"][0].keys() == {
        "start",
        "samples",
        "winner",
        "solo",
        "ambiguous",
        "clipped",
        "recovered",
    }
    fields["events"][0].clear()
    fields["detected"].clear()
    assert slot["events"][0] and slot["detected"]


def test_new_votes_exclude_future_crossing_without_rewriting_history():
    old = dict(eligible=True, relative=False, joint=False)
    d._validate(mark(), old)
    d._validate(flags(), None)
    d._validate(flags(eligible=True, short=True), old)


@pytest.mark.parametrize(
    "key,bad",
    [
        ("short", True),
        ("eligible", 1),
        ("relative", True),
        ("joint", True),
        ("one", False),
        ("two", 0),
        ("extra", False),
    ],
)
def test_unreconciled_or_inconsistent_objections_fail(key, bad):
    row = mark()
    row[key] = bad
    with pytest.raises(Invalid, match="ar378_flags"):
        d._validate(row, dict(eligible=True, relative=False, joint=False))


@pytest.mark.parametrize("i", [0, 2, 40, 73])
def test_no_intervention_for_missing_multiple_or_protected_publications(i):
    slots = _grid()[1]
    if i == 40:
        slots[i]["events"][0]["clipped"] = True
    with pytest.raises(Invalid, match="ar378_ineligible"):
        d.intervene(slots, _rows(slots, i), "one")


def test_two_modes_respect_the_same_slot_and_all_other_fields():
    grid = _grid()
    cases, slots, _, _, _ = grid
    raw = deepcopy(slots)
    rows = _rows(slots, 8)
    rows[8]["two"] = False
    changed = d.intervene(slots, rows, "one")
    assert slots == raw == d.intervene(slots, rows, "two")
    before = raw[8]["events"][0]
    assert not before["ambiguous"]
    before.update(solo=False, ambiguous=True)
    assert encode(changed) == encode(raw)
    digests = d.check_scripts(grid, changed, rows, "one")
    assert tuple(digests) == d.previous.SEQUENCE
    assert all(len(x) == 64 for x in digests.values())
    rollup = d.acoustic(cases, slots, rows)
    assert rollup["forward"]["off_here"]["clear_other_one"] == 1
    assert rollup["reverse"]["all"]["one"] == 0
    assert rollup["any"]["all"]["one_changed"] == 1
    assert rollup["any"]["off_here"]["n"] == 12
    assert rollup["any"]["other_implicit"]["n"] == 24
    assert rollup["any"]["all"]["n"] == 696


@pytest.mark.parametrize(
    "field,bad", [("winner", 3), ("clipped", True), ("solo", True), ("samples", 24000)]
)
def test_script_check_rejects_edited_delivery(field, bad):
    grid = _grid()
    rows = _rows(grid[1], 8)
    changed = d.intervene(grid[1], rows, "two")
    changed[8]["events"][0][field] = bad
    with pytest.raises(Invalid, match="ar378_script"):
        d.check_scripts(grid, changed, rows, "two")


def test_cannot_double_count_order_repetitions():
    rows = [dict(mark(), origin="clear_other")] * 2
    assert d._union(rows)["two"] == d._union(rows)["clear_other_two"] == 1
    assert d._union(rows)["two_changed"] == 0
    rows[0] = dict(rows[0], origin="clear_source")
    cell = d._union(rows)
    assert cell["n"] == cell["clear_other_two"] == cell["clear_source_two"] == 1

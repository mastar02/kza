"""WT102-P. Synthetic fixed inventories and adversarial position counts."""

from copy import deepcopy

import numpy as np
import pytest

import ct2_paired as lab
from experiment import Invalid
import fresh_matrix
import function_journey
from hybrid_run import encode
import measure
from test_boundary_trace import _manifest
import voice_design_matrix

# An opaque shared signal. Reusing it must never deduplicate the positions.
_WAVE = np.frombuffer(bytes(4), dtype="<f4")


def _row(slot, status="read", *, partial=False):
    case, x, _ = slot
    words = measure.words(case["text"])
    r = dict.fromkeys(lab.FIELDS, 0)
    r.update(
        n=1,
        failed=int(x is None),
        named_reference=int(words[0] == "nexa"),
        target_eligible=int(case["request"] and "room" in case),
        reference_words=len(words),
        word_errors=len(words),
    )
    if x is None or status == "unpublished":
        r.update(missing=1, unpublished=int(x is not None))
    else:
        r[status] = 1
        r["partial" if partial else "full"] = 1
    return r


def _cells(slots):
    return {
        o: {v: {a: [_row(slot) for slot in slots] for a in lab.ARMS} for v in lab.VIEWS}
        for o in lab.ORDERS
    }


def _hit(r):
    r.update(
        exact=1,
        word_errors=0,
        initial_nexa_correct=1,
        named_intent=1,
        named_values=1,
        named_values_full=r["full"],
        qualified=r["target_eligible"],
        qualified_full=r["target_eligible"] * r["full"],
        accepted_named_proposal=1,
        proposal=1,
    )


def _risk(r):
    r.update(
        proposal=1,
        accepted_named_proposal=1,
        accepted_named_proposal_lost_marker=1,
        named_without_address=1,
        rival_to_nexa=1,
        veto_required=1,
    )


def _small(monkeypatch, suite="ba1"):
    text = [
        "Nexa, apagá la luz",
        "Nexa, apagá la luz",
        "Nexia, no apagues",
        "Nexia, no apagues",
        "Sentinel",
    ]
    monkeypatch.setitem(lab.ft97.COUNTS, suite, len(text))
    slots = []
    for i, t in enumerate(text):
        case = dict(
            split="holdout" if suite == "ba1" else "evaluation",
            text=t,
            cohort="reference" if i < 2 else "control",
            goal="f02" if i < 2 else None,
            expected="off" if i < 2 else "none",
            request=i < 2,
        )
        if suite == "ba1":
            case["room"] = "escritorio"
        slots.append((case, _WAVE, dict(slot=i, profile=("near", "far")[i % 2])))
    return slots, _cells(slots)


@pytest.mark.parametrize("suite", ("ba1", "vd54", "vd86"))
def test_request_flag_is_boolean(suite, monkeypatch):
    slots, cells = _small(monkeypatch, suite)
    slots[0][0]["request"] = 1
    with pytest.raises(Invalid, match="wt102p_target"):
        lab.report(suite, slots, cells)


def test_reverse_only_gain_and_word_error_direction(monkeypatch):
    slots, cells = _small(monkeypatch)
    _hit(cells["reverse"]["native"]["base"][1])
    _risk(cells["reverse"]["native"]["base"][2])
    delta = lab.report("ba1", slots, cells)["by_order_change"]["native"]["base"]["all"]
    assert delta["removed_errors"] == 4 and delta["added_errors"] == 0
    for k in ("exact", "proposal", "named_without_address"):
        assert delta["gained"][k] == (2 if k == "proposal" else 1)
        assert delta["lost"][k] == 0
    del slots[0][0]["request"]
    with pytest.raises(Invalid, match="wt102p_input"):
        lab.report("ba1", slots, cells)


def test_paired_arms_views_and_orders_preserve_compensated_changes(monkeypatch):
    slots, cells = _small(monkeypatch)
    forward = cells["forward"]
    for key in ("wla1", "base"):
        rows = forward["native"][key]
        i = int(key == "base")
        _hit(rows[i])
        _risk(rows[2 + i])
    _hit(forward["short"]["wla1"][1])
    _risk(forward["short"]["wla1"][3])
    reverse = cells["reverse"]["native"]["wla1"]
    _hit(reverse[1])
    _risk(reverse[3])
    saved = deepcopy(cells)
    result = lab.report("ba1", slots, cells)
    assert cells == saved
    panel = result["forward"]
    totals = panel["by_view"]["native"]["wla1"]
    assert totals["all"]["n"] == 5
    assert totals["request"]["n"] == 2
    assert totals["off_literal"]["qualified_full"] == 1
    assert totals["control"]["veto_required"] == 1
    assert totals["control"]["initial_nexa_without_address"] == 0
    for change in (
        panel["by_model_change"]["native"]["base_to_wla1"],
        panel["by_view_change"]["wla1"]["native_to_short"],
        result["by_order_change"]["native"]["wla1"],
    ):
        assert change["all"]["changed_rows"] == 4
        assert change["all"]["n"] == 5
        assert change["all"]["added_errors"] == change["all"]["removed_errors"] == 4
        for direction in ("gained", "lost"):
            for k in (
                "exact",
                "initial_nexa_correct",
                "named_values_full",
                "qualified_full",
            ):
                assert change["off_literal"][direction][k] == 1
                assert change["control"][direction][k] == 0
            for k in (
                "accepted_named_proposal",
                "rival_to_nexa",
                "accepted_named_proposal_lost_marker",
            ):
                assert change["control"][direction][k] == 1
    near = panel["by_model_change"]["native"]["base_to_wla1"]["profile/near/request"]
    assert near["gained"]["qualified_full"] == 1 and near["lost"]["qualified_full"] == 0
    assert (
        panel["by_model_change"]["native"]["base_to_wla2"]["all"]["gained"]["exact"]
        == 0
    )
    assert result["by_order_change"]["pause"]["base"]["all"]["changed_rows"] == 0
    assert not result["eos_observed"] and not result["physical_actions_measured"]
    assert b"Sentinel" not in encode(result)


def test_wer_counts_deletions_weighted_by_words_and_retains_holes(monkeypatch):
    slots, _ = _small(monkeypatch, "vd54")
    slots[0] = (slots[0][0], None, None)
    cells = _cells(slots)
    for views in cells.values():
        for rows in views["native"].values():
            rows[1] = _row(slots[1], partial=True)
            rows[2] = _row(slots[2], "unpublished")
            rows[3] = _row(slots[3], "empty")
            rows[4]["word_errors"] = 7  # Insertions can make WER exceed 100%.
    _hit(cells["forward"]["native"]["base"][1])
    result = lab.report("vd54", slots, cells)
    counts = result["forward"]["by_view"]["native"]["base"]
    all_rows = counts["all"]
    assert (
        all_rows["n"],
        all_rows["missing"],
        all_rows["failed"],
        all_rows["unpublished"],
    ) == (5, 2, 1, 1)
    assert all_rows["read"] == 2 and all_rows["empty"] == 1
    assert all_rows["reference_words"] == 15 and all_rows["word_errors"] == 17
    assert all_rows["wer_pct"] == 113.33
    assert all_rows["available"] == dict(
        n=3, reference_words=8, word_errors=10, wer_pct=125.0
    )
    assert all_rows["nonempty"] == dict(
        n=2, reference_words=5, word_errors=7, wer_pct=140.0
    )
    assert counts["profile/near/request"]["available"]["wer_pct"] is None
    assert counts["profile/far/control"]["nonempty"]["wer_pct"] is None
    assert counts["request"]["named_values"] == 1
    assert counts["request"]["named_values_full"] == 0
    assert counts["request"]["target_eligible"] == 0
    assert not result["room_scored"]
    assert result["reverse"]["by_view"]["native"]["base"]["all"]["exact"] == 0


def _inventory(suite):
    if suite == "ba1":
        for s in function_journey.SPLITS:
            for c in _manifest(s):
                c.update(function_journey._annotation(c))
                yield c, _WAVE, c
    elif suite == "vd54":
        for j, case in enumerate(voice_design_matrix.cases()):
            for profile in ("near", "far"):
                if j in (45, 72):
                    yield case, None, None
                else:
                    yield case, _WAVE, dict(profile=profile)
    else:
        for j, case in enumerate(fresh_matrix.cases()):
            for p, profile in enumerate(("near", "far", "overlap", "music")):
                yield case, _WAVE if j else None, dict(slot=4 * j + p, profile=profile)


@pytest.mark.parametrize(
    ("suite", "n", "failed"), [("ba1", 1204, 0), ("vd54", 240, 4), ("vd86", 1536, 4)]
)
def test_full_grids_remain_separate_compact_and_text_free(suite, n, failed):
    slots = list(_inventory(suite))
    cells = _cells(slots)
    result = lab.report(suite, slots, cells)
    groups = result["cohorts"]
    assert (
        result["slots"] == groups["all"] == groups["request"] + groups["control"] == n
    )
    assert groups["off_literal"] > 0
    assert groups["off_literal"] + groups["off_variant"] == groups["f02"]
    assert result["room_scored"] is (suite == "ba1")
    for order in lab.ORDERS:
        for view in lab.VIEWS:
            for arm in lab.ARMS:
                totals = result[order]["by_view"][view][arm]["all"]
                assert totals["failed"] == failed
                assert totals["n"] == n
                assert totals["target_eligible"] == (
                    groups["request"] if suite == "ba1" else 0
                )
                assert totals["read"] == n - failed
                assert totals["wer_pct"] == 100.0
    raw = encode(result)
    assert len(raw) < 5 << 20
    assert b'"text"' not in raw and b'"id"' not in raw and b'"key"' not in raw


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (dict(n=True), "counts"),
        (dict(n=2), "counts"),
        (dict(word_errors=-1), "counts"),
        (dict(read=2), "counts"),
        (dict(extra=0), "counts"),
        (dict(full=1.0), "counts"),
        (dict(failed=1), "partition"),
        (dict(missing=1), "partition"),
        (dict(empty=1), "partition"),
        (dict(partial=1), "partition"),
        (dict(reference_words=5), "reference"),
        (dict(named_reference=0), "reference"),
        (dict(target_eligible=0), "reference"),
        (dict(exact=1), "words"),
        (dict(word_errors=0), "words"),
        (dict(initial_nexa_without_address=1), "words"),
        (dict(exact=1, word_errors=0), "words"),
        (dict(named_values=1, named_values_full=1), "values"),
        (dict(named_values_full=1), "values"),
        (dict(qualified=1, qualified_full=1), "values"),
        (dict(qualified_full=1), "values"),
        (dict(accepted_named_proposal=1), "risk"),
        (dict(veto_required=1), "risk"),
        (dict(named_without_address=1), "risk"),
        (dict(rival_to_nexa=1), "risk"),
        (
            dict(
                accepted_named_proposal_lost_marker=1,
                proposal=1,
                accepted_named_proposal=1,
            ),
            "risk",
        ),
        (dict(full=0, partial=1), "geometry"),
    ],
)
def test_reject_one_forged_row_even_at_last_traversal(monkeypatch, edit, reason):
    slots, cells = _small(monkeypatch)
    cells["reverse"]["pause"]["wla2"][0].update(edit)
    with pytest.raises(Invalid, match=f"^wt102p_{reason}$"):
        lab.report("ba1", slots, cells)


@pytest.mark.parametrize("suite", ["vd54", "vd86"])
@pytest.mark.parametrize("bad", ["room", "target", "qualified"])
def test_never_infer_room_even_from_a_named_match(monkeypatch, suite, bad):
    slots, cells = _small(monkeypatch, suite)
    r = cells["forward"]["native"]["base"][1]
    _hit(r)
    if bad == "room":
        slots[1][0]["room"] = "escritorio"
        reason = "slot"
    elif bad == "target":
        r["target_eligible"] = 1
        reason = "reference"
    else:
        r.update(qualified=1, qualified_full=1)
        reason = "values"
    with pytest.raises(Invalid, match=f"^wt102p_{reason}$"):
        lab.report(suite, slots, cells)


@pytest.mark.parametrize("kind", ["unpublished", "empty", "failed"])
@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (dict(word_errors=0, exact=1), "words"),
        (dict(named_intent=1), "values"),
        (dict(proposal=1), "risk"),
    ],
)
def test_unavailable_or_empty_gets_no_credit(monkeypatch, kind, edit, reason):
    slots, _ = _small(monkeypatch, "vd54")
    if kind == "failed":
        slots[0] = (slots[0][0], None, None)
    cells = _cells(slots)
    for views in cells.values():
        for rows in views["pause"].values():
            rows[0] = _row(slots[0], kind)
    cells["reverse"]["pause"]["base"][0].update(edit)
    with pytest.raises(Invalid, match=f"^wt102p_{reason}$"):
        lab.report("vd54", slots, cells)


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        ("suite", "slots"),
        ("slots", "slots"),
        ("slot", "slot"),
        ("target", "target"),
        ("order", "domain"),
        ("view", "domain"),
        ("arm", "domain"),
        ("truncated", "length"),
        ("extra", "length"),
        ("swapped", "reference"),
        ("request_on_control", "values"),
        ("lost_marker", "risk"),
        ("rival", "risk"),
        ("no_field", "counts"),
    ],
)
def test_bank_binding_denominators_and_grid(monkeypatch, bad, reason):
    suite = "vd86"
    slots, cells = _small(monkeypatch, suite)
    rows = cells["reverse"]["short"]["wla2"]
    if bad == "suite":
        suite = "VD86"
    elif bad == "slots":
        slots.pop()
    elif bad == "slot":
        slots[-1][2]["slot"] = 3
    elif bad == "target":
        slots[-1][0]["expected"] = "on"
    elif bad == "order":
        del cells["reverse"]
    elif bad == "view":
        cells["forward"]["unexpected"] = cells["forward"]["native"]
    elif bad == "arm":
        cells["reverse"]["short"]["base2"] = cells["reverse"]["short"].pop("base")
    elif bad == "truncated":
        rows.pop()
    elif bad == "extra":
        rows.append(rows[-1])
    elif bad == "swapped":
        rows.reverse()
    elif bad == "request_on_control":
        rows[-1]["named_intent"] = 1
    elif bad == "lost_marker":
        rows[2]["accepted_named_proposal_lost_marker"] = 1
    elif bad == "rival":
        rows[2]["named_without_address"] = 1
    elif bad == "no_field":
        del rows[-1]["veto_required"]
    with pytest.raises(Invalid, match=f"^wt102p_{reason}$"):
        lab.report(suite, slots, cells)


def test_zero_clip_column_is_not_omitted_or_compared_as_a_repeat(monkeypatch):
    slots, cells = _small(monkeypatch)
    for views in cells.values():
        for arm in lab.ARMS:
            views["native"][arm] = [_row(s, "unpublished") for s in slots]
            _hit(views["pause"][arm][0])
    # Reverse dict insertion order without changing any position or outcome.
    result = lab.report("ba1", slots, dict(reversed(cells.items())))
    native = result["forward"]["by_view"]["native"]["base"]["all"]
    assert native["missing"] == native["unpublished"] == native["n"] == 5
    assert native["wer_pct"] == 100 and native["available"]["wer_pct"] is None
    for arm in lab.ARMS:
        view = result["reverse"]["by_view_change"][arm]["native_to_pause"]["all"]
        assert view["gained"]["exact"] == view["gained"]["qualified_full"] == 1
        assert view["lost"]["qualified_full"] == 0
        assert result["by_order_change"]["pause"][arm]["all"]["changed_rows"] == 0


def test_budget_is_strict(monkeypatch):
    slots, cells = _small(monkeypatch)
    monkeypatch.setattr(lab, "encode", lambda _: range(5 << 20))
    with pytest.raises(Invalid, match="^wt102p_limit$"):
        lab.report("ba1", slots, cells)

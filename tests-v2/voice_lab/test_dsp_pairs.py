"""HF211-S. Invented offers on one interval, without inference or a router."""

import pytest

from dsp_pairs import report
import edge_outcomes as scoring
import edge_reads as lp
from experiment import Invalid
from hybrid_run import encode
import onset_evidence as ft97
import test_edge_reads as native
from test_resume_counts import _blank, _cell, _hit

study = native.study
REQUEST = ("all", "request")
CONTROL = ("all", "control")
VIEWS = ("raw", "web1", "sp12")


def _row(i, raw, web1, sp12, tags=REQUEST):
    # Column order cannot determine the direction of either contrast.
    return i, tags, dict(sp12=sp12.copy(), raw=raw.copy(), web1=web1.copy())


def _cut(cell):
    return dict(cell, full=0, partial=1, named_values_full=0, qualified_full=0)


def test_no_offers_are_distinct_from_empty_reads():
    assert report(()) == dict(
        n=0,
        control_exposure=[],
        nominal_cut=[],
        web1=None,
        sp12=None,
        veto=False,
    )
    empty = _blank()
    result = report((_row(0, empty, empty, empty),))
    assert result["n"] == 1 and not result["veto"]
    for name in ("web1", "sp12"):
        assert result[name]["groups"]["all"]["candidate"]["empty"] == 1


def test_an_offer_alone_vetoes_a_control_even_without_words_or_proposals():
    blank = _cell(full=1, empty=1, word_errors=4)
    result = report((_row(32, blank, blank, blank, CONTROL),))
    assert result["control_exposure"] == [32] and not result["nominal_cut"]
    assert result["veto"] and not result["web1"]["veto"] and not result["sp12"]["veto"]


def test_both_improvements_are_measured_without_selecting_a_winner():
    hit = dict(_hit(), target_eligible=0, qualified=0, qualified_full=0)
    empty = dict(_blank(), target_eligible=0)
    result = report((_row(11, empty, hit, dict(hit, word_errors=1, exact=0)),))
    assert result["n"] == 1 and result["veto"] is False
    web = result["web1"]["groups"]["all"]["paired"]
    sp = result["sp12"]["groups"]["all"]["paired"]
    assert (web["removed_errors"], sp["removed_errors"]) == (4, 3)
    assert web["gained"]["named_values_full"] == sp["gained"]["named_values_full"] == 1
    assert web["gained"]["qualified_full"] == sp["gained"]["qualified_full"] == 0


def test_real_score_retains_groups_and_denominators_when_every_key_is_shared(study):
    _, groups, pcm, calls, tapes, receipts, _ = study
    column = lp.fixture.prior.observer._columns(pcm, tapes, receipts)["reverse"]["base"]
    rows = []
    for i, slot, _, views in groups["ba1"]:
        case, wave, marks = slot
        slot = dict(case, split="design"), wave, marks
        tags = tuple(ft97._groups("vd54", i, slot))
        parts = dict.fromkeys(VIEWS, views["candidate"])
        rows.append(lp._score((i, slot, tags, parts), column, receipts))
    assert len({row[3]["candidate"]["key"] for row in groups["ba1"]}) == 1
    rows = tuple(rows)
    before = encode(rows)
    result = report(rows)
    assert result["n"] == 2 and result["control_exposure"] == [1] and result["veto"]
    assert result["nominal_cut"] == [] and result["web1"] == result["sp12"]
    assert not result["web1"]["veto"]
    panel = result["web1"]["groups"]
    assert panel["all"]["paired"]["n"] == 2
    assert panel["off_literal"]["paired"]["n"] == 1
    assert panel["profile/far/control"]["paired"]["n"] == 1
    assert not calls and encode(rows) == before
    for k, (text, _) in column.items():
        assert text and text.encode() not in encode(result)
        assert k.encode() not in encode(result)
    for receipt in receipts:
        assert receipt.encode() not in encode(result)


def test_one_reader_disagrees_on_aligned_views_and_a_boundary_is_cut(study):
    _, groups, pcm, _, tapes, receipts, _ = study
    i, (case, wave, marks), _, views = groups["ba1"][0]
    slot = dict(case, split="design"), wave, marks
    tags = tuple(ft97._groups("vd54", i, slot))
    column = lp.fixture.prior.observer._columns(pcm, tapes, receipts)["forward"]["base"]
    assert len(column) == 2
    k = views["current"]["key"]
    column[k] = ("", True)
    # Give a second signal its own lookup on the same nominal interval.
    # No sample acquisition is involved in this scoring test.
    parts = {v: views["candidate"].copy() for v in VIEWS}
    parts["sp12"]["key"] = k
    row = lp._score((i, slot, tags, parts), column, receipts)
    summary = report((row,))
    assert summary["sp12"]["veto"] and not summary["web1"]["veto"]
    assert summary["sp12"]["groups"]["all"]["paired"]["lost_hit_rows"] == 1
    for v in parts.values():
        v["start"] = marks["onset"] + 1280
    cut = report((lp._score((i, slot, tags, parts), column, receipts),))
    assert cut["veto"] and cut["nominal_cut"] == [i]


def test_even_empty_controls_veto_and_cuts_keep_their_original_slot_numbers():
    empty = _cell(full=1, empty=1, word_errors=4)
    partial = _cut(empty)
    result = report(
        (
            _row(7, empty, empty, empty, CONTROL),
            _row(44, partial, partial, partial),
            _row(155, partial, partial, partial, CONTROL),
            _row(239, empty, empty, empty),
        )
    )
    assert result["n"] == 4 and result["veto"] is True
    assert result["control_exposure"] == [7, 155]
    assert result["nominal_cut"] == [44, 155]
    assert not result["web1"]["veto"] and not result["sp12"]["veto"]


def test_one_nominal_cut_alone_vetoes_even_with_exact_transcripts():
    cut = _cut(_hit())
    result = report((_row(10, cut, cut, cut),))
    assert result["veto"] and result["nominal_cut"] == [10]
    assert result["control_exposure"] == []
    for name in ("web1", "sp12"):
        assert not result[name]["veto"]
        assert result[name]["groups"]["all"]["candidate"]["exact"] == 1


@pytest.mark.parametrize("worse", ("web1", "sp12"))
def test_each_contrast_uses_the_same_raw_reference_and_keeps_individual_losses(worse):
    good, empty = _hit(), _blank()
    rows = (_row(3, good, good, good), _row(18, empty, empty, empty))
    rows[0][2][worse] = empty
    rows[1][2][worse] = good
    result = report(rows)
    assert (
        result["veto"] and not result["control_exposure"] and not result["nominal_cut"]
    )
    for name in ("web1", "sp12"):
        paired = tuple(
            (i, tags, dict(current=c["raw"], candidate=c[name])) for i, tags, c in rows
        )
        assert result[name] == scoring.report(paired)
        assert result[name]["veto"] is (name == worse)
        group = result[name]["groups"]["all"]
        assert group["current"] == group["candidate"]
        assert (
            group["paired"]["higher_wer_rows"]
            == group["paired"]["lost_hit_rows"]
            == int(name == worse)
        )


def test_losing_required_veto_does_not_depend_on_wer():
    hit = _hit()
    result = report((_row(8, hit, hit, dict(hit, veto_required=0)),))
    assert result["veto"] and not result["web1"]["veto"]
    pair = result["sp12"]["groups"]["all"]["paired"]
    assert pair["lost_required_veto_rows"] == 1 and not pair["higher_wer_rows"]


def test_filters_must_agree_on_the_rival_when_raw_did_not_observe_it():
    raw = _cell(full=1, read=1, word_errors=1)
    web = dict(raw, named_without_address=1, proposal=1, accepted_named_proposal=1)
    rival = dict(web, rival_to_nexa=1)
    with pytest.raises(Invalid, match="^hf211_reference$"):
        report((_row(2, raw, web, rival, CONTROL),))
    result = report((_row(2, raw, rival, raw, CONTROL),))
    assert result["control_exposure"] == [2] and not result["sp12"]["veto"]
    pair = result["web1"]["groups"]["control"]["paired"]
    assert pair["gained"]["proposal_on_rival"] == pair["new_risk_rows"] == 1


@pytest.mark.parametrize("name", VIEWS)
@pytest.mark.parametrize(
    "change,reason",
    [
        (dict(full=True), "lp200_cell"),
        (dict(failed=1), "lp200_present"),
        (dict(named_reference=0), "lp200_reference"),
        (dict(target_eligible=0), "lp200_reference"),
        (dict(reference_words=5, word_errors=5), "lp200_reference"),
        (dict(partial=1, full=0), "hf211_coverage"),
    ],
)
def test_cell_and_same_interval_contract(name, change, reason):
    blank = _blank()
    row = _row(4, blank, blank, blank)
    row[2][name].update(change)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        report((row,))


def test_schema_and_order_fail_closed():
    hit = _hit()
    row = _row(2, hit, hit, hit)
    other = _row(1, hit, hit, hit)
    i, tags, cells = row
    for bad, reason in (
        ([], "hf211_rows"),
        ([row], "hf211_rows"),
        ((list(row),), "hf211_row"),
        ((row[:2],), "hf211_row"),
        (((True, tags, cells),), "hf211_slot"),
        (((240, tags, cells),), "hf211_slot"),
        (((i, tags, dict(cells, extra=hit)),), "hf211_views"),
        (((i, tags, {"raw": hit, "web1": hit}),), "hf211_views"),
        (((i, tags, dict(cells, raw=None)),), "lp200_cell"),
        (((i, (*tags, "control"), cells),), "lp200_groups"),
        ((row, row), "lp200_slot"),
        ((row, other), "lp200_slot"),
    ):
        with pytest.raises(Invalid, match=f"^{reason}$"):
            report(bad)

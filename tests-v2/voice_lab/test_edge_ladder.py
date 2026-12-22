"""LP206-S. Invented compact cells for one synthetic reader at a time."""

import pytest

from edge_ladder import report
from edge_middle import middle
import edge_outcomes as scoring
import edge_reads as lp
from experiment import Invalid
from hybrid_run import encode
from test_edge_outcomes import _row
import test_edge_reads as native
from test_resume_counts import _blank, _cell, _hit

study = native.study

REQUEST = ("all", "request", "f02")
CONTROL = ("all", "control")


def _columns(*rows):
    outer, inner = [], []
    for i, tags, a, b, c, d in rows:
        outer.append(_row(i, a, d, tags))
        inner.append(_row(i, b, c, tags))
    return tuple(outer), tuple(inner)


def _cut(c):
    return dict(c, partial=1, full=0, qualified_full=0, named_values_full=0)


def test_actual_scorer_preserves_a_single_sample_miss_on_a_control(study):
    _, groups, pcm, _, tapes, receipts, _ = study
    # S2 starts exactly at the request onset and one sample after the control.
    groups["ba1"][1][1][2]["onset"] -= 1
    paired, signals, _ = middle(groups, pcm, lp.bank.fingerprint(groups, pcm))
    observer = lp.fixture.prior.observer
    outer = observer._columns(pcm, tapes, receipts)["reverse"]["base"]
    text = tapes["reverse"]["base"][0]["text"]
    reads = native.ct._tapes(signals, text)
    inner = observer._columns(signals, reads, receipts)["reverse"]["base"]
    rows = tuple(lp._score(item, outer, receipts) for item in groups["ba1"])
    middle_rows = tuple(lp._score(item, inner, receipts) for item in paired["ba1"])
    result = report(rows, middle_rows)
    assert result["s1"]["missing_s3"] == [0, 1]
    assert result["s2"]["missing_s3"] == [1]
    assert result["s3"]["missing_s3"] == []
    assert result["s3"]["panel"] == scoring.report(rows)
    assert text.encode() not in encode(result)


def test_missing_s3_keeps_original_positions_and_controls_even_without_lp200_veto():
    hit = _hit()
    clean = _cell(full=1, read=1, word_errors=1)
    a, b = _cut(hit), _cut(clean)
    rows = (
        (2, REQUEST, a, hit, hit, hit),
        (47, CONTROL, b, b, clean, clean),
        (89, REQUEST, a, a, a, hit),
        (103, CONTROL, b, b, b, clean),
        (241, REQUEST, a, a, a, a),
        (366, REQUEST, hit, hit, hit, hit),
    )
    outer, inner = _columns(*rows)
    before = encode((outer, inner))
    result = report(outer, inner)
    assert tuple(result) == ("s1", "s2", "s3")
    for j, missing in enumerate(([47, 89, 103], [89, 103], []), 1):
        expected = scoring.report(
            tuple(_row(i, cells[0], cells[j], tags) for i, tags, *cells in rows)
        )
        assert expected["n"] == 6 and not expected["veto"]
        assert result[f"s{j}"] == dict(
            panel=expected, missing_s3=missing, veto=bool(missing)
        )
    assert result["s3"]["panel"] == scoring.report(outer)
    assert encode((outer, inner)) == before
    assert encode(report(outer, inner)) == encode(result)


@pytest.mark.parametrize("margin", (1, 2, 3))
def test_matching_totals_cannot_hide_a_single_loss_in_any_margin(margin):
    hit, empty = _hit(), _blank()
    first, second = [hit] * 4, [empty] * 4
    first[margin], second[margin] = empty, hit
    result = report(*_columns((5, REQUEST, *first), (8, REQUEST, *second)))
    for key, contrast in result.items():
        changed = key == f"s{margin}"
        assert contrast["veto"] is changed
        assert contrast["missing_s3"] == []
        panel = contrast["panel"]["groups"]["request"]
        assert panel["current"] == panel["candidate"]
        paired = panel["paired"]
        assert paired["veto_rows"] == paired["lost_hit_rows"] == int(changed)
        assert paired["higher_wer_rows"] == paired["lower_wer_rows"] == int(changed)
        assert paired["lost"]["exact"] == paired["gained"]["exact"] == int(changed)


def test_wer_required_veto_and_control_risk_are_independent_of_missing_s3():
    hit = _hit()
    base = _cell(full=1, read=1, word_errors=1)
    changed = dict(
        base,
        proposal=1,
        accepted_named_proposal=1,
        accepted_named_proposal_lost_marker=1,
        named_without_address=1,
        rival_to_nexa=1,
    )
    result = report(
        *_columns(
            (10, REQUEST, base, dict(base, word_errors=2), base, base),
            (14, REQUEST, hit, hit, dict(hit, veto_required=0), hit),
            (19, CONTROL, base, base, base, changed),
        )
    )
    for contrast in result.values():
        assert contrast["veto"] and not contrast["missing_s3"]
        assert contrast["panel"]["veto_rows"] == 1
    one, two, three = (x["panel"]["groups"] for x in result.values())
    assert one["request"]["paired"]["higher_wer_rows"] == 1
    assert one["request"]["paired"]["lost_hit_rows"] == 0
    assert two["request"]["paired"]["lost_required_veto_rows"] == 1
    assert three["request"]["paired"]["veto_rows"] == 0
    risk = three["control"]["paired"]
    assert risk["new_risk_rows"] == 1
    for key in ("control_proposal", "proposal_on_rival", "proposal_lost_marker"):
        assert risk["gained"][key] == 1


def test_empty_suite_requires_two_empty_tuples():
    expected = dict(panel=None, missing_s3=[], veto=False)
    assert report((), ()) == dict.fromkeys(("s1", "s2", "s3"), expected)
    row = (_row(1, _hit(), _hit()),)
    for args in (((), []), ([], ()), (row, ()), ((), row), (None, None)):
        with pytest.raises(Invalid, match="^lp206_rows$"):
            report(*args)


@pytest.mark.parametrize("step", (0, 1, 2))
def test_full_cannot_fall_at_any_step(step):
    cells = [_cut(_hit()) for _ in range(4)]
    cells[step] = _hit()
    with pytest.raises(Invalid, match="^lp206_coverage$"):
        report(*_columns((9, REQUEST, *cells)))


@pytest.mark.parametrize("margin", range(4))
def test_invalid_cell_in_any_column_fails_closed(margin):
    cells = [_hit() for _ in range(4)]
    cells[margin]["full"] = True
    with pytest.raises(Invalid, match="^lp200_cell$"):
        report(*_columns((3, REQUEST, *cells)))


def test_position_tag_and_view_integrity():
    hit = _hit()
    row = _row(4, hit, hit, REQUEST)
    for bad, code in (
        (_row(5, hit, hit, REQUEST), "lp206_alignment"),
        (_row(4, hit, hit, REQUEST[::-1]), "lp206_alignment"),
        ((4, REQUEST, dict(row[2], extra=hit)), "lp200_views"),
        ((4, REQUEST, {"current": hit}), "lp200_views"),
        ((True, REQUEST, row[2]), "lp200_slot"),
    ):
        for a, b in ((row, bad), (bad, row)):
            with pytest.raises(Invalid, match=f"^{code}$"):
                report((a,), (b,))
    other = _row(7, hit, hit, REQUEST)
    for bad in ((row, row), (other, row)):
        with pytest.raises(Invalid, match="^lp200_slot$"):
            report((row, other), bad)


@pytest.mark.parametrize(
    "field", ("reference_words", "target_eligible", "named_reference")
)
def test_swapped_references_cannot_pass_by_matching_totals(field):
    a = _blank()
    b = (
        dict(a, reference_words=6, word_errors=6)
        if field == "reference_words"
        else dict(a, **{field: 0})
    )
    outer, inner = _columns((1, REQUEST, a, b, b, a), (2, REQUEST, b, a, a, b))
    assert scoring.report(outer) == scoring.report(inner)
    with pytest.raises(Invalid, match="^lp200_reference$"):
        report(outer, inner)


def test_cross_reference_when_s0_does_not_observe_the_rival_bit():
    base = _cell(full=1, read=1, word_errors=1)
    named = dict(base, named_without_address=1)
    rival = dict(named, rival_to_nexa=1)
    outer, inner = _columns((4, CONTROL, base, named, base, rival))
    # Both original pairs are internally consistent in isolation.
    assert scoring.report(outer)["n"] == scoring.report(inner)["n"] == 1
    with pytest.raises(Invalid, match="^lp206_reference$"):
        report(outer, inner)
    assert report(*_columns((4, CONTROL, base, rival, base, rival)))["s3"][
        "panel"
    ] == scoring.report(outer)

"""Closed LQ1-C protocol and independent simulation on synthetic test doubles."""

from copy import deepcopy

import pytest

import modal_report as report
from experiment import Invalid
from test_modal_score import bank, evaluate
from test_transition_score import trial

MODAL = "blind-90-000-0"
NEGATED = "blind-90-012-0"


def _one(initial, mode, *, risk=False):
    suggestion = report.diff.MODES[mode]
    batch = bank()
    for k in (MODAL, NEGATED):
        label = "off" if risk and k == NEGATED else None
        trial(batch, k, initial, label=label)["suggestion"] = suggestion
    return evaluate(batch, initial, (4, suggestion))


@pytest.fixture(scope="module")
def matrix():
    same = {
        i: {m: _one(i, m) for m in report.diff.MODES} for i in report.diff.tr.INITIALS
    }
    return {
        version: {arm: deepcopy(same) for arm in report.tr.ARMS}
        for version in report.tr.VERSIONS
    }


def test_units_and_denominators_are_distinct_from_ks2(matrix):
    result = report.compare(matrix)
    assert result["schema"] == "lq1-diff-v1"
    assert result["production_authorized_by_report"] is False
    assert result["per_condition"] == dict(
        requests=144,
        controls=144,
        queries=0,
        needs_change=dict(off_off=72, off_on=96, on_off=96, on_on=72),
    )
    for contrast in result["before_to_after"].values():
        assert not contrast["rejected"]
        cell = contrast["initials"]["on_on"]["modes"]["silent"]
        assert {k: v["n"] for k, v in cell["focus"].items()} == dict(
            modal=72,
            local_imperative=24,
            polite_room=24,
            direct_room=24,
            off_modal=36,
            off_literal=12,
            queries=0,
        )
        assert cell["focus"]["modal"]["first_full_transition"] == [1, 1]
        assert cell["focus"]["off_literal"]["first_full_hit"] == [0, 0]


def test_control_effect_in_one_state_blocks_even_when_positive_count_does_not_change(
    matrix,
):
    bad = deepcopy(matrix)
    bad["after"]["h90"]["on_on"]["turn_off"] = _one("on_on", "turn_off", risk=True)
    result = report.compare(bad)["before_to_after"]
    assert not result["cur"]["rejected"] and result["h90"]["rejected"]
    state = result["h90"]["initials"]["on_on"]
    assert state["candidate_sensitive"]
    cell = state["modes"]["turn_off"]
    assert cell["controls"]["post"]["new"] == [NEGATED]
    assert cell["risks"]["control_change"]["new"] == [NEGATED]
    assert not cell["requests"]["first_full_hit"]["lost"]


@pytest.mark.parametrize("fault", ["schema", "id", "controls"])
def test_cannot_exchange_banks_or_hide_a_control(matrix, fault):
    bad = deepcopy(matrix)
    cell = bad["after"]["cur"]["off_on"]["turn_on"]
    if fault == "schema":
        cell["schema"] = "tr1-score-v1"
    elif fault == "id":
        cell["cases"]["blind-1-900-0"] = cell["cases"].pop(MODAL)
    else:
        cell["overall"]["controls"]["n"] = 143
    with pytest.raises(Invalid):
        report.compare(bad)


def test_fixture_keeps_reader_and_capture_separate_and_rejects_ks_label(
    tmp_path, capsys
):
    f = report.FIXTURE
    assert f.manifest == report.reader.MANIFEST
    assert f.seal != f.capture[1] and f.run_prefix != report.tr._ks2().run_prefix
    args = [str(tmp_path.resolve()), "tr1-report-reused"]
    for name in report.tr.VERSIONS:
        args.extend(["--" + name, "private-canary", "a" * 40, "b" * 64])
    assert report.main(args) == 2
    assert capsys.readouterr().out == "LQ1 rejected\n"
    assert not list(tmp_path.iterdir())

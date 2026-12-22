"""CR192. No real audio. Endpoints include exact one-sample contacts."""

from dataclasses import replace

import pytest

from experiment import Invalid
import resume_score as score

F = score.F
QUIET = (0.0,) * 14
FIRST = (0.9, 0.5) + QUIET
BOTH = FIRST + FIRST


def trial(zones, scores=BOTH):
    return score.Trial(len(scores), zones, score.observe(scores), ("all",))


def test_delay_and_retention_are_different_costs():
    t = trial(((0, 7 * F, True),))
    c = score.compare(t)
    assert c["pause"]["early"] and not c["pause"]["whole"]
    assert c["retain"]["whole"] and c["retain"]["closed_whole"]
    delta = c["pause/retain"]
    assert delta["changed"] == delta["gained"] == 1
    assert delta["extra_samples"] == 2 * F and not delta["extra_wait"]
    assert c["retain/resume"]["extra_wait"] == 16 * F
    assert c["retain/resume"]["extra_samples"] == 24 * F


@pytest.mark.parametrize("boundary", [8 * F, 8 * F - 1])
def test_one_sample_contact_can_invalidate_an_isolated_request(boundary):
    t = trial(((0, F, True), (boundary, 13 * F, False)))
    c = score.compare(t)
    assert c["pause"]["isolated_requests"] == 1
    for name in ("pause/retain", "retain/resume"):
        changed = (boundary == 8 * F) == (name == "retain/resume")
        edge = c[name]
        assert (
            edge["new_mix"] == edge["new_controls"] == edge["lost_requests"] == changed
        )
    assert not c["resume"]["whole"] and c["resume"]["mixed"]


def test_pair_counts_both_contacts_even_if_no_zone_is_whole():
    values = [0.0] * 12 + list(BOTH)
    t = trial(((0, 8 * F, False), (30 * F, 44 * F, False)), tuple(values))
    c = score.compare(t)
    assert c["resume"]["mixed"] and c["resume"]["control_contacts"] == 2
    assert c["resume"]["whole"] == 0
    assert c["pause/resume"]["new_controls"] == 1


def test_absences_and_open_ends_are_not_closed():
    zones = ((0, F, True),)
    t = trial(zones, QUIET)
    u = trial(zones, (0.8, 0.5))
    counts = score.summarize([(1, t), (2, u)], [("all", "request")])["groups"]
    for k in score.VIEWS:
        c = counts["all"][k]
        assert c["available"] == 2 and c["unavailable"] == 1
        assert c["delivered"] == c["whole"] == 1
        assert not c["closed"] and not c["closed_whole"]
        assert counts["request"][k]["unavailable"] == 1


@pytest.mark.parametrize(
    "zones",
    [
        (),
        ((False, 1, True),),
        ((1, 1, True),),
        ((1, 33 * F, True),),
        ((1, 2, 1),),
        ((0, 9, True), (8, 20, False)),
    ],
)
def test_rejects_invalid_or_overlapping_zones(zones):
    with pytest.raises(Invalid):
        score.compare(trial(zones))


@pytest.mark.parametrize(
    "fault", ["bounds", "first", "early", "closed", "key", "vanish"]
)
def test_differential_check_against_ft56v(monkeypatch, fault):
    original = score.rule.cuts

    def bad(scores):
        values = original(scores)
        if fault == "bounds":
            values["resume"] = (0, 10, True, 32 * F)
        if fault == "first":
            values["pause"] = values["retain"]
        if fault == "early":
            values["resume"] = (0, 30 * F, True, 30 * F)
        if fault == "closed":
            values["pause"] = (0, 6 * F, 1, 16 * F)
        if fault == "key":
            values["other"] = None
        if fault == "vanish":
            values["resume"] = None
        return values

    monkeypatch.setattr(score.rule, "cuts", bad)
    with pytest.raises(Invalid):
        score.observe(BOTH)


def test_no_partial_evidence_allowed_for_comparison():
    t = trial(((0, F, True),))
    for invalid in (
        dict.fromkeys(score.VIEWS, (5 * F, 2 * F, True, 0)),
        dict.fromkeys(score.VIEWS, (0, F, True, 33 * F)),
        dict(t.cuts, extra=None),
    ):
        with pytest.raises(Invalid):
            score.compare(replace(t, cuts=invalid))
    with pytest.raises(Invalid):
        score.compare(replace(t, cuts=dict(t.cuts, retain=None)))
    with pytest.raises(Invalid):
        score.compare(replace(t, cuts=dict(t.cuts, resume=(0, 6 * F, True, 16 * F))))


def rows():
    data = []
    for i in range(360):
        gap = score.GAPS[i % 5]
        start = (gap + 1) * F + 1
        zones = ((0, F - 1, i < 120 or i >= 240), (start, start + F, i < 240))
        data.append((str(i), BOTH + (0.0,) * 80, gap, zones))
    return tuple(data)


def test_balanced_pairs_keep_both_positions_and_veto():
    report = score.pairs(rows())
    assert report["veto"]["pause/retain"] == {}
    assert report["veto"]["retain/resume"] == dict(
        new_mix=144, new_controls=48, lost_requests=96
    )
    assert len(report["alternatives"]) == 360
    for gap in score.GAPS:
        group = report["groups"][f"gap/{gap}/RC"]
        assert group["pause"]["whole_0"] == (0 if gap == 4 else 24)
        assert group["resume"]["mixed"] == (24 if gap <= 24 else 0)
    c = score.compare(
        trial(((0, F, False), (17 * F, 18 * F, True)), (0.0,) * 16 + FIRST)
    )
    assert c["pause"]["whole_1"] == 1 and c["pause"]["isolated_requests"] == 1
    assert not c["pause"]["control_contacts"]


def test_rejects_partial_duplicated_or_imbalanced_grid():
    data = rows()
    changes = (
        data[:-1],
        data[:-1] + (data[0],),
        (("0", BOTH, 8, data[0][3]),) + data[1:],
        (("0", data[0][1], 4, data[120][3]),) + data[1:],
        (("0", data[0][1], 4, (data[0][3][0], (8 * F, 9 * F, True))),) + data[1:],
        (("cut",),) + data[1:],
        (("0", BOTH, 4, ((0, 1), (2, 3, False))),) + data[1:],
    )
    reasons = ("count", "identity", "gap", "balance", "gap", "count", "zone")
    for v, reason in zip(changes, reasons, strict=True):
        with pytest.raises(Invalid, match=f"^cr192_{reason}$"):
            score.pairs(v)
    # Replace a four-frame example with another valid eight-frame one.
    with pytest.raises(Invalid, match="^cr192_balance$"):
        score.pairs((("0", *data[1][1:]),) + data[1:])

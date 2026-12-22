"""AR231-V. Synthetic holdout calendar and invented publication receipts only."""

from copy import deepcopy
from itertools import product
import json

import pytest

import array_reserve_score as study
import corpus
from experiment import Invalid

_MIXES = ("gain", "equal", "opposite", "echo", "skew")
_RUNS = tuple(product(range(4), ("forward", "reverse")))
_F = 1280


def _grid():
    cases = {}
    for voice, (i, (text, label)), p in product(
        range(2), enumerate(corpus.phrases("holdout")), range(4)
    ):
        key = f"holdout-{voice}-{i:03}-{p}"
        cases[key] = dict(
            schema="nexa-synthetic-v1",
            split="holdout",
            id=key,
            voice=corpus.VOICES["holdout"][voice][0],
            profile=("near", "far", "pause", "overlap")[p],
            text=text,
            expected=label,
            named=text.startswith("Nexa,"),
            request=label != "none",
            action=label in corpus.EFFECTS,
            room="escritorio",
            onset=12 * _F,
            end=21 * _F,
            samples=100 * _F,
        )
    rows = [
        dict(
            id=key,
            profile=mix,
            rotation=r,
            order=o,
            detected=[False] * 4,
            events=[],
            clock_ok=True,
            objection=None,
        )
        for key, mix, (r, o) in product(sorted(cases), _MIXES, _RUNS)
    ]
    return cases, rows


def _block(rows, wave, mix="gain"):
    i = 40 * wave + 8 * _MIXES.index(mix)
    return rows[i : i + 8]


def _publish(rows, winner=0, vote="eligible", **changes):
    for r in rows:
        r["detected"][winner] = True
        event = dict(
            winner=winner,
            ambiguous=False,
            clipped=False,
            recovered=False,
            solo=False,
            start=0,
            samples=26 * _F,
            sha256=f"{winner+1:064x}",
            full=True,
        )
        r["events"].append(event | changes)
        if vote is not None:
            r["objection"] = dict(
                eligible=vote != "abstain",
                relative=vote in ("relative", "joint"),
                joint=vote == "joint",
            )


def test_primary_partition_even_with_missing_repeats_and_no_eligible_triple():
    cases, rows = _grid()
    _publish(_block(rows, 0), 1, "joint")
    for row in _block(rows, 1):
        row["detected"][2] = True
        row["clock_ok"] = False
    _publish(_block(rows, 2), vote=None, ambiguous=True, clipped=True)
    _publish(_block(rows, 3), vote=None, clipped=True)
    _publish(_block(rows, 4), vote=None)
    for row in _block(rows, 4):
        row["clock_ok"] = False
    _publish(_block(rows, 5), vote=None)
    _publish(_block(rows, 5), vote=None, start=30 * _F, full=False, sha256="9" * 64)
    _publish(_block(rows, 6), vote="abstain", start=13 * _F, full=False)
    _publish(_block(rows, 7), vote=None, recovered=True)
    _publish(_block(rows, 8), 2, "relative")
    for row in _block(rows, 8):
        row["detected"][0] = True
    _publish(_block(rows, 60), 1, "joint")  # First control
    original = deepcopy((cases, rows))
    output = study.report(cases, rows)
    assert (cases, rows) == original
    assert output["cases"] == 280 and output["trials"] == 11200
    assert output["production_authorized_by_report"] is False
    assert tuple(output["primary"]) == _MIXES
    for groups in output["primary"].values():
        for name, count in (("all", 280), ("request", 120), ("control", 160)):
            g = groups[name]
            assert g["all"]["cases"] == count
            assert g["v0"]["cases"] == g["v1"]["cases"] == count // 2
            assert all(
                g[s]["cases"] == count // 4 for s in ("near", "far", "pause", "overlap")
            )
    gain = output["primary"]["gain"]
    q = gain["request"]["all"]
    assert (q["not_detected"], q["detected"], q["detected_unpublished"]) == (111, 9, 1)
    assert (q["published"], q["publications"], q["unpublished"]) == (8, 9, 112)
    assert (q["multiple"], q["ambiguous"], q["protected"]) == (1, 1, 2)
    assert (q["clock_excluded"], q["clock_disagreement"]) == (1, 2)
    assert (
        q["clear_source"] == 1
        and q["clear_source_full"] == q["clear_source_eligible"] == 0
    )
    assert q["clear_other"] == q["clear_other_full_relative"] == 2
    # Both solo flags are false, only one trial has exactly one detector.
    assert q["clear_other_single"] == q["clear_other_single_full_joint"] == 1
    assert gain["control"]["near"]["clear_other_joint"] == 1
    assert gain["control"]["v1"]["clear_other_joint"] == 0
    assert not any(output["veto"].values())
    body = json.dumps(output, ensure_ascii=False, allow_nan=False)
    assert "holdout-" not in body and "Nexa" not in body and "9" * 64 not in body
    assert all(c["voice"] not in body for c in cases.values())


def test_order_and_rotation_are_not_independent_support_and_raw_room_is_not_role():
    cases, rows = _grid()
    group = _block(rows, 140, "equal")
    _publish(group, 1, "joint")
    result = study.report(cases, rows)
    assert result["primary"]["equal"]["request"]["v1"]["clear_other_joint"] == 1
    changes = result["changes"]["equal"]["request"]
    assert list(changes) == [f"{i}_{o}" for i, o in _RUNS[1:]]
    for name, cell in changes.items():
        assert cell["cases"] == 120 and cell["both_clear"] == 1
        assert cell["room_changed"] == int(name != "0_reverse")
        assert (
            cell["signal_changed"]
            == cell["role_changed"]
            == cell["objection_changed"]
            == 0
        )

    # In rotation one, role zero occupies the original winner's room.
    for row in group[2:4]:
        row["events"][0].update(winner=0, sha256="e" * 64)
        row["detected"] = [True, False, False, False]
    result = study.report(cases, rows)
    delta = result["changes"]["equal"]["request"]["1_forward"]
    assert (
        delta["role_changed"]
        == delta["signal_changed"]
        == delta["detection_changed"]
        == 1
    )
    assert delta["room_changed"] == 0
    union = result["any_run"]["equal"]["request"]
    assert union["cases"] == 120
    assert (
        union["role_changed"]
        == union["clear_source_joint"]
        == union["clear_other_joint"]
        == 1
    )
    assert all(result["veto"].values())


def test_local_objection_in_a_repeat_vetoes_even_if_it_only_occurs_on_a_control():
    cases, rows = _grid()
    _publish(_block(rows, 0), 1, "joint")
    controls = _block(rows, 60, "skew")
    _publish(controls)
    for r in controls[-2:]:
        r["objection"]["relative"] = True
    result = study.report(cases, rows)
    assert result["veto"] == dict(relative=True, joint=False)
    assert result["primary"]["skew"]["all"]["all"]["clear_source_relative"] == 0
    assert result["any_run"]["skew"]["control"]["clear_source_relative"] == 1
    change = result["changes"]["skew"]["control"]["3_reverse"]
    assert change["objection_changed"] == change["relative_changed"] == 1
    assert change["joint_changed"] == change["signal_changed"] == 0


def test_only_an_objection_to_an_other_room_request_in_the_primary_counts_as_benefit():
    cases, rows = _grid()
    _publish(_block(rows, 60), 1, "joint")
    group = _block(rows, 0)
    _publish(group, 1, "relative")
    group[-1]["objection"]["joint"] = True
    assert study.report(cases, rows)["veto"] == dict(relative=False, joint=True)


@pytest.mark.parametrize("change", ["new_delivery", "signal_changed"])
def test_extra_or_changed_signal_even_after_first_publication_vetoes_both(change):
    cases, rows = _grid()
    _publish(_block(rows, 0), 1, "joint")
    group = _block(rows, 1)
    _publish(group, vote=None, clipped=True)
    if change == "signal_changed":
        _publish(group, vote=None, start=30 * _F, full=False, sha256="2" * 64)
        group[-1]["events"][1]["sha256"] = "7" * 64
    else:
        _publish(group[-1:], vote=None, start=30 * _F, full=False, sha256="7" * 64)
    result = study.report(cases, rows)
    assert result["any_run"]["gain"]["all"][change] == 1
    assert result["changes"]["gain"]["request"]["3_reverse"][change] == 1
    assert result["veto"] == dict(relative=True, joint=True)


@pytest.mark.parametrize(
    ("mix", "role", "shift", "late"),
    [
        ("gain", 0, 0, 0),
        ("equal", 1, 1280, 0),
        ("opposite", 2, 2560, 0),
        ("echo", 1, 112, 461),
        ("skew", 3, 672, 631),
    ],
)
def test_coverage_includes_late_reflection_and_allows_half_frame_end(
    mix, role, shift, late
):
    cases, rows = _grid()
    first = _block(rows, 0, mix)[0]
    case = cases[first["id"]]
    start, size = 12 * _F, 14 * _F + 640
    case.update(onset=start - shift, end=start + size - shift - late)
    _publish([first], role, start=start, samples=size)
    study._validate(cases, rows)
    case["end"] += 1
    with pytest.raises(Invalid, match="^ar231_coverage$"):
        study._validate(cases, rows)
    case["end"] -= 1
    case["onset"] -= 1
    with pytest.raises(Invalid, match="^ar231_coverage$"):
        study._validate(cases, rows)
    first["events"][0]["full"] = False
    study._validate(cases, rows)


def test_missing_clock_or_missing_publication_does_not_count_as_a_changed_vote():
    cases, rows = _grid()
    group = _block(rows, 0)
    _publish(group, 1, "joint")
    group[1].update(clock_ok=False, objection=None)
    group[2].update(events=[], objection=None)
    result = study.report(cases, rows)
    changes = result["changes"]["gain"]["request"]
    assert changes["0_reverse"]["clock_changed"] == 1
    assert changes["1_forward"]["lost_delivery"] == 1
    for name in ("0_reverse", "1_forward"):
        assert changes[name]["ceased_clear"] == 1
        assert changes[name]["objection_changed"] == changes[name]["joint_changed"] == 0
    assert result["any_run"]["gain"]["request"]["ceased_clear"] == 1


@pytest.mark.parametrize(
    ("part", "patch", "reason"),
    [
        ("case", dict(voice="v0"), "case"),
        ("case", dict(profile="pause"), "case"),
        ("case", dict(request=False), "case"),
        ("case", dict(action=1), "case"),
        ("row", dict(rotation=False), "calendar"),
        ("row", dict(payload="canary"), "calendar"),
        ("row", dict(clock_ok=1), "row"),
        ("row", dict(detected=[1, 0, 0, 0]), "row"),
        ("row", dict(events=()), "row"),
        ("row", dict(detected=[False] * 4), "winner"),
        ("event", dict(winner=False), "winner"),
        ("event", dict(full=1), "event"),
        ("event", dict(sha256="z" * 64), "event"),
        ("event", dict(ambiguous=True, solo=True), "event"),
        ("event", dict(start=True), "span"),
        ("event", dict(samples=112640), "span"),
        ("event", dict(start=90 * _F), "span"),
        ("row", dict(objection=None), "objection"),
        ("vote", dict(relative=False), "objection"),
        ("vote", dict(eligible=1), "objection"),
        ("row", dict(detected=[True] * 4), "objection"),
        ("row", dict(clock_ok=False), "excluded"),
        ("event", dict(clipped=True), "excluded"),
        ("event", dict(recovered=True), "excluded"),
        ("event", dict(ambiguous=True), "excluded"),
        ("row", dict(events=[]), "excluded"),
    ],
)
def test_malformed_timeline_fails_closed(part, patch, reason):
    cases, rows = _grid()
    r = rows[0]
    _publish([r], 0, "joint")
    where = dict(case=cases[r["id"]], row=r, event=r["events"][0], vote=r["objection"])
    where[part].update(patch)
    with pytest.raises(Invalid, match=f"^ar231_{reason}$"):
        study.report(cases, rows)


@pytest.mark.parametrize(("i", "j"), [(-1, -2), (0, 40), (0, 8), (0, 2)])
def test_order_of_every_axis_and_last_pair(i, j):
    cases, rows = _grid()
    rows[i], rows[j] = rows[j], rows[i]
    with pytest.raises(Invalid, match="^ar231_calendar$"):
        study.report(cases, rows)


def test_full_calendar_with_no_missing_or_repeated_trials_and_no_vote_on_multiple():
    cases, rows = _grid()
    with pytest.raises(Invalid, match="^ar231_size$"):
        study.report(cases, rows[:-1])
    with pytest.raises(Invalid, match="^ar231_bank$"):
        study.report(dict(list(cases.items())[:-1]), rows)
    with pytest.raises(Invalid, match="^ar231_calendar$"):
        study.report(cases, [*rows[:-1], rows[0]])
    _publish(rows[:1], 0, "joint")
    _publish(rows[:1], 1, "joint")
    with pytest.raises(Invalid, match="^ar231_excluded$"):
        study.report(cases, rows)

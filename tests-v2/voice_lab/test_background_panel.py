"""AC994. Synthetic scheduling, interval accounting and independent first-clip vetoes."""

from copy import deepcopy
import json

import pytest

import background_panel as panel
from experiment import Invalid
import function_journey as fj

F = 1280
OFF = "tune-0-001-0"
ROOM = "holdout-0-009-0"
CONTROL = "guard-0-000-0"
UNNAMED = "tune-0-017-0"


def _delivery(
    kind=1,
    *,
    counts=(0, 1, 4),
    start=4 * F,
    end=9 * F,
    cut=False,
    silent=False,
    ambiguous=False,
):
    clip = dict(kind=kind, start=start, end=end, leading_speech_cut=cut)
    partial = bool((end - start) % F)
    voice, middle, background = (None,) * 3 if partial or ambiguous else counts
    obs = dict(
        partial=partial,
        ambiguous=ambiguous,
        silent=silent,
        voice=voice,
        middle=middle,
        background=background,
    )
    return clip, obs


def _bank(*rows):
    cases, events, observations = {}, {}, {}
    for key, expected, *deliveries in rows:
        case = dict(
            id=key,
            split=key.split("-")[0],
            named=key != UNNAMED,
            expected=expected,
            request=expected != "none",
            samples=20 * F,
            onset=4 * F - 1600,
            end=9 * F,
        )
        cases[key] = case | fj._annotation(case)
        events[key] = dict(id=key, clips=[c for c, _ in deliveries])
        observations[key] = tuple(o for _, o in deliveries)
    return cases, events, observations


def _sample():
    return _bank(
        (
            OFF,
            "off",
            _delivery(silent=True),
            _delivery(5, start=10 * F, end=12 * F, counts=(0, 0, 2)),
        ),
        (ROOM, "room_off", _delivery(5, counts=(1, 2, 2))),
        (CONTROL, "none", _delivery(5, counts=(0, 0, 5))),
        (
            UNNAMED,
            "none",
            _delivery(end=9 * F + 640, ambiguous=True, silent=True),
            _delivery(5, counts=(0, 0, 5)),
        ),
        ("tune-0-000-0", "on"),
        ("guard-0-003-0", "none"),
    )


def _conserve(a, parts):
    if type(a) is int:
        assert a >= 0 and a == sum(parts)
    else:
        assert type(a) is dict
        for key, value in a.items():
            _conserve(value, [p[key] for p in parts])


def test_waves_distinct_from_publications_across_splits_routes_and_ordinals():
    args = _sample()
    snapshot = deepcopy(args)
    result = panel.report(*args)
    assert args == snapshot
    body = json.dumps(result, allow_nan=False)
    assert all(k not in body for k in args[0])
    assert result == panel.report(*(dict(reversed(x.items())) for x in args))
    splits, total = result["by_split"], result["total"]
    assert set(splits) == {"tune", "guard", "holdout"}
    assert set(total) == {"all", "requests", "controls", "f02", "f04"}
    _conserve(total, list(splits.values()))
    _conserve(total["all"], [total["requests"], total["controls"]])
    for group in total.values():
        assert group["n"] == group["absent"] + group["published"]
        assert group["published"] == group["first"]["all"]["n"]
        _conserve(group["publications"], [group["first"], group["later"]])
        for ordinal in ("first", "later", "publications"):
            routes = group[ordinal]
            _conserve(routes["all"], [routes["primary"], routes["multirate"]])
            for c in routes.values():
                assert c["measured"] + c["unknown"] == c["n"]
                assert c["voice"] + c["middle"] + c["background"] == c["frames"]
                assert c["full_all_background"] <= c["full_no_voice"] <= c["full"]
    all_waves = total["all"]
    assert all_waves["n"] == 6 and all_waves["published"] == 4
    assert all_waves["absent"] == all_waves["multiple"] == 2
    clips = all_waves["publications"]
    assert clips["all"]["n"] == 6
    assert clips["primary"]["n"] == 2 and clips["multirate"]["n"] == 4
    assert clips["all"]["frames"] == 22
    assert clips["all"]["voice"] == 1 and clips["all"]["middle"] == 3
    assert clips["all"]["background"] == 18
    assert total["requests"]["n"] == 3 and total["controls"]["absent"] == 1
    assert splits["guard"]["requests"]["n"] == 0
    assert splits["holdout"]["f02"]["n"] == 0
    assert splits["holdout"]["f04"]["first"]["multirate"]["voice"] == 1
    assert splits["tune"]["f02"]["first"]["primary"]["no_voice"] == 1


def test_only_measurable_first_publication_affects_each_exclusion():
    r = panel.report(*_sample())
    totals = r["total"]
    assert totals["f02"]["later"]["multirate"]["all_background"] == 1
    assert totals["controls"]["later"]["all"]["all_background"] == 1
    first = totals["controls"]["first"]["all"]
    assert first["n"] == 2 and first["measured"] == 1
    assert first["partial"] == first["ambiguous"] == first["unknown"] == 1
    assert first["silent"] == first["full_unknown"] == 1
    assert first["no_voice"] == first["all_background"] == 1
    assert r["veto"] == {
        "no_voice": dict(
            lost_full_requests=1,
            removed_controls=1,
            blocked=True,
            no_observed_gain=False,
        ),
        "all_background": dict(
            lost_full_requests=0,
            removed_controls=1,
            blocked=False,
            no_observed_gain=False,
        ),
    }


@pytest.mark.parametrize(
    "partial,ambiguous", [(True, False), (False, True), (True, True)]
)
def test_unknown_kept_even_when_later_delivery_is_all_background(partial, ambiguous):
    first = _delivery(end=9 * F + 640 * partial, ambiguous=ambiguous, silent=True)
    second = _delivery(start=10 * F, end=15 * F, counts=(0, 0, 5))
    r = panel.report(*_bank((CONTROL, "none", first, second)))
    c = r["total"]["all"]["first"]["all"]
    assert c["partial"] == int(partial) and c["ambiguous"] == int(ambiguous)
    assert c["unknown"] == c["silent"] == 1
    assert c["frames"] == c["no_voice"] == c["all_background"] == 0
    for rule in r["veto"].values():
        assert not rule["removed_controls"] and rule["no_observed_gain"]
        assert not rule["blocked"]


@pytest.mark.parametrize("fault", [None, "late", "early", "cut"])
def test_inclusive_100ms_and_exact_end_both_required_without_cut(fault):
    first = _delivery(5, cut=fault == "cut", counts=(0, 0, 5))
    args = _bank((ROOM, "room_off", first))
    case = args[0][ROOM]
    case["onset"] -= int(fault == "late")
    case["end"] += int(fault == "early")
    r = panel.report(*args)
    c = r["total"]["f04"]["first"]["multirate"]
    assert c["onset"] == int(fault != "late")
    assert c["end"] == int(fault != "early")
    assert c["cut"] == int(fault == "cut")
    assert c["silent"] == 0 and c["no_voice"] == c["all_background"] == 1
    assert c["full"] == int(fault is None)
    for rule in r["veto"].values():
        assert rule["blocked"] is (fault is None)
        assert rule["lost_full_requests"] == c["full"]
        assert rule["no_observed_gain"]


@pytest.mark.parametrize("column", [1, 2])
@pytest.mark.parametrize("mutation", ["invert", "omit"])
def test_requires_complete_ordered_inventory_even_when_no_delivery(column, mutation):
    args = _sample()
    if mutation == "invert":
        first = next(iter(args[column]))
        args[column][first] = args[column].pop(first)
    else:
        args[column].popitem()
    with pytest.raises(Invalid, match="^ac994_inventory$"):
        panel.report(*args)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "list", "wrong_event"])
def test_requires_bound_clip_observation_pairs(mutation):
    cases, events, obs = _sample()
    if mutation == "wrong_event":
        events[OFF]["id"] = ROOM
    else:
        seq = obs[OFF]
        obs[OFF] = {"missing": seq[:-1], "duplicate": seq + seq, "list": list(seq)}[
            mutation
        ]
    with pytest.raises(Invalid, match="^ac994_binding$"):
        panel.report(cases, events, obs)


@pytest.mark.parametrize(
    "patch",
    [
        dict(voice=True),
        dict(middle=1.0),
        dict(background=None),
        dict(voice=-1, background=5),
        dict(background=3),
        dict(background=5),
    ],
)
def test_reject_invalid_frame_accounting(patch):
    args = _sample()
    args[2][OFF][0].update(patch)
    with pytest.raises(Invalid, match="^ac994_frames$"):
        panel.report(*args)


@pytest.mark.parametrize(
    "patch",
    [
        dict(partial=True),
        dict(ambiguous=1),
        dict(silent=0),
        dict(extra=0),
    ],
)
def test_reject_inconsistent_or_open_observations(patch):
    args = _sample()
    args[2][OFF][0].update(patch)
    with pytest.raises(Invalid, match="^ac994_observation$"):
        panel.report(*args)


@pytest.mark.parametrize(
    "key,patch,reason",
    [
        (OFF, dict(goal="f04"), "annotation"),
        (ROOM, dict(request=False), "annotation"),
        (OFF, dict(onset=True), "case"),
        (CONTROL, dict(end=30 * F), "case"),
    ],
)
def test_reject_changed_tags_or_marks(key, patch, reason):
    args = _sample()
    args[0][key].update(patch)
    with pytest.raises(Invalid, match=f"^ac994_{reason}$"):
        panel.report(*args)


def test_partial_with_zero_instead_of_missing_or_unknown_ordinal():
    args = _sample()
    args[2][UNNAMED][0]["middle"] = 0
    with pytest.raises(Invalid, match="^ac994_unknown$"):
        panel.report(*args)
    args = _sample()
    args[2][UNNAMED] = args[2][UNNAMED][::-1]
    with pytest.raises(Invalid, match="^ac994_observation$"):
        panel.report(*args)


@pytest.mark.parametrize(
    "patch",
    [
        dict(kind=True),
        dict(kind=4),
        dict(start=1),
        dict(end=4 * F),
        dict(end=21 * F),
        dict(leading_speech_cut=0),
    ],
)
def test_reject_invalid_delivery(patch):
    args = _sample()
    args[1][OFF]["clips"][0].update(patch)
    with pytest.raises(Invalid, match="^ac994_clip$"):
        panel.report(*args)

"""Synthetic classification only. No transport, PCM or conversation data."""

import itertools
import pytest
import review_switch_pairs as s


def _done(name=True, intent="light_off", target="escritorio", percent=None):
    return "done", dict(named=name, intent=intent, target=target, percent=percent)


def _voice(first=4):
    return dict(
        frames=9,
        voiced=3,
        strong=3,
        longest=3,
        bounds=dict(
            first=first, last=first + 2, first_strong=first, last_strong=first + 2
        ),
    )


def _compare(a, b, c, voice=None):
    return s.compare_views(
        "escritorio", dict(zip(s.PROFILES, (a, b, c), strict=True)), voice
    )


def _only(row, *ones):
    assert len(row) == 42 and tuple(row) == s.FIELDS
    assert all(type(value) is int and value in (0, 1) for value in row.values())
    assert {key for key, value in row.items() if value} == {"rows", *ones}


@pytest.mark.parametrize("room", ["escritorio", "living", "cocina", "hall"])
@pytest.mark.parametrize(
    "pair,left,right,absent",
    [
        ("np", "neutral", "peak", "missing"),
        ("nh", "neutral", "hp100", "pending"),
        ("ph", "peak", "hp100", "unavailable"),
    ],
)
def test_local_pair_directions_with_one_absent_profile(room, pair, left, right, absent):
    named = _done(target=room)
    unnamed = _done(False, target=room)
    on = _done(False, "light_on", room)
    # Deliberately reverse insertion order. Only the profiles determine direction.
    views = dict.fromkeys(("hp100", "peak", "neutral"), (absent, None))
    for a, b, changes in (
        (named, on, ("name_loss", "off_loss", "opposite")),
        (on, named, ("name_gain", "off_gain", "opposite")),
        (named, unnamed, ("name_loss", "both_off", "same_off_loss_name")),
        (unnamed, named, ("name_gain", "both_off", "same_off_gain_name")),
    ):
        views[left], views[right] = a, b
        _only(
            s.compare_views(room, views, None),
            "unmeasured",
            "any_off",
            *(("incompatible",) if "opposite" in changes else ()),
            *(f"{pair}_{flag}" for flag in ("available", *changes)),
        )


@pytest.mark.parametrize("first,span", [(3, "early"), (4, "prefix")])
@pytest.mark.parametrize(
    "vote,off,paired",
    [
        (_done(), ("all_off", "all_named_off"), ("both_off", "both_named_off")),
        (_done(False), ("all_off",), ("both_off",)),
        (_done(intent="light_on"), (), ()),
        (_done(intent="room_off"), (), ()),
        (_done(target="living"), (), ()),
    ],
)
def test_identical_complete_views(first, span, vote, off, paired):
    row = _compare(vote, vote, vote, _voice(first))
    _only(
        row,
        span,
        "complete",
        *(("any_off", span + "_off", *off) if off else ()),
        *(f"{p}_{flag}" for p in ("np", "nh", "ph") for flag in ("available", *paired)),
    )


def test_no_guesses_is_not_off_or_a_disagreement():
    _only(
        _compare(("missing", None), ("pending", None), ("unavailable", None)),
        "unmeasured",
    )


@pytest.mark.parametrize("pct", [0, 1, 50, 100])
def test_brightness_never_counts_as_a_switch(pct):
    level = _done(intent="brightness", percent=pct)
    _only(
        _compare(_done(), level, _done(intent="light_on", target="other"), _voice(3)),
        "early",
        "early_off",
        "complete",
        "any_off",
        "np_available",
        "np_off_loss",
        "nh_available",
        "nh_off_loss",
        "ph_available",
    )


@pytest.mark.parametrize("pct", [None, -1, 101, 0.0, 100.0, False, True, "50"])
def test_brightness_requires_an_integer_percent(pct):
    with pytest.raises(ValueError, match="^rv600_projection$"):
        _compare(_done(), _done(), _done(intent="brightness", percent=pct))


@pytest.mark.parametrize(
    "first,span",
    [(1, "early"), (2, "early"), (3, "early"), (4, "prefix"), (7, "prefix")],
)
def test_three_full_frames_before_one_based_first(first, span):
    c = _compare(_done(False), _done(), _done(False), _voice(first))
    assert c["all_off"] == c["rows"] == c[span] == c[span + "_off"] == 1
    assert c["np_same_off_gain_name"] == c["ph_same_off_loss_name"] == 1
    assert c["nh_same_off_gain_name"] == c["all_named_off"] == 0


@pytest.mark.parametrize("reason", ["pending", "missing", "unavailable"])
def test_no_lost_vote_when_there_was_no_reading(reason):
    c = _compare(_done(), (reason, None), _done())
    assert c["np_available"] == c["ph_available"] == 0
    assert c["np_name_loss"] == c["ph_name_gain"] == 0
    assert c["complete"] == c["all_off"] == c["all_named_off"] == 0
    assert c["nh_available"] == c["nh_both_named_off"] == c["unmeasured"] == 1


def test_local_is_explicit_in_both_views_and_is_not_cosmos():
    other = _done(target="living")
    room = _done(intent="room_off")
    unknown = _done(target=None)
    for candidate in (
        other,
        room,
        unknown,
        _done(target="other"),
        _done(intent="blocked"),
    ):
        r = _compare(candidate, _done(), candidate)
        assert r["np_off_gain"] == r["ph_off_loss"] == 1
        assert not r["np_both_off"] and not r["incompatible"]
    assert _compare(other, room, unknown)["any_off"] == 0


def test_all_orders_and_missing_votes_are_disjoint_and_bounded():
    votes = (
        ("missing", None),
        _done(),
        _done(False),
        _done(intent="light_on"),
        _done(intent="room_off"),
        _done(target="cocina"),
    )
    for triad in itertools.product(votes, repeat=3):
        c = _compare(*triad)
        assert list(c) == list(s.FIELDS)
        assert all(type(v) is int and v in (0, 1) for v in c.values())
        assert c["all_named_off"] <= c["all_off"] <= c["any_off"]
        assert c["incompatible"] == max(c[p + "_opposite"] for p in ("np", "nh", "ph"))
        assert sum(c[k] for k in ("brief", "prefix", "early", "unmeasured")) == 1
        for k, i, j in (("np", 0, 1), ("nh", 0, 2), ("ph", 1, 2)):
            pair = triad[i][1], triad[j][1]
            assert c[k + "_available"] == int(None not in pair)
            assert c[k + "_name_loss"] + c[k + "_name_gain"] <= c[k + "_available"]
            assert (
                c[k + "_off_loss"] + c[k + "_off_gain"] + c[k + "_both_off"]
                <= c[k + "_available"]
            )
            assert c[k + "_both_named_off"] <= c[k + "_both_off"]
            if None not in pair:
                assert (
                    c[k + "_name_gain"] - c[k + "_name_loss"]
                    == pair[1]["named"] - pair[0]["named"]
                )


def test_a_rejected_neutral_read_can_still_have_voice_bounds():
    c = _compare(("unavailable", None), _done(), _done(), _voice(3))
    assert c["early_off"] == c["ph_both_named_off"] == 1
    assert c["complete"] == 0


def test_missing_bounds_and_brief_voice_do_not_become_a_measured_prefix():
    clip = _voice()
    clip.pop("bounds")
    assert _compare(*[_done()] * 3, voice=clip)["unmeasured"] == 1
    for n in (0, 1, 2):
        first = int(n > 0)
        s = _compare(
            *[_done()] * 3,
            voice=dict(
                frames=8,
                voiced=n,
                strong=n,
                longest=n,
                bounds=dict(first=first, last=n, first_strong=first, last_strong=n),
            ),
        )
        assert s["brief"] == 1 and s["prefix"] == s["early"] == 0


@pytest.mark.parametrize(
    "invalid",
    [
        {"named": 1},
        {"intent": "new"},
        {"percent": 1},
        {"percent": 0},
        {"target": "unlisted"},
        {"target": []},
        {"text": ""},
        {"audio": b""},
        {"token": ""},
        {"named": None},
        {"intent": []},
    ],
)
def test_no_additional_fields_or_free_text(invalid):
    with pytest.raises(ValueError, match="^rv600_projection$"):
        _compare(_done(), ("done", _done()[1] | invalid), _done())


@pytest.mark.parametrize(
    "entry",
    [
        None,
        ("pending", _done()[1]),
        ("unavailable", _done()[1]),
        ("missing", _done()[1]),
        ("error", None),
        (False, None),
        ("pending",),
        ("done", None),
        ("done", []),
        ["done", _done()[1]],
    ],
)
def test_unknown_or_inconsistent_status_fails_closed(entry):
    with pytest.raises(ValueError, match="^rv600_projection$"):
        _compare(_done(), entry, _done())


@pytest.mark.parametrize(
    "patch",
    [
        {"bounds": None},
        {"bounds": []},
        {"frames": True},
        {"voiced": 2},
        {"longest": 0},
        {"frames": 88},
        {"bounds": _voice()["bounds"] | {"first": 0}},
        {"bounds": _voice()["bounds"] | {"first_strong": 3}},
        {"bounds": _voice()["bounds"] | {"last": 7}},
        {"bounds": _voice()["bounds"] | {"first": True}},
        {"longest": 2},
        {"strong": 2},
        {"extra": 0},
    ],
)
def test_invalid_neutral_anchors(patch):
    with pytest.raises(ValueError, match="^rv600_projection$"):
        _compare(_done(), _done(), _done(), _voice() | patch)


@pytest.mark.parametrize("room", ["other", "Hall", "", None, [], 0])
def test_room_must_be_one_of_the_four_sources(room):
    with pytest.raises(ValueError, match="^rv600_projection$"):
        s.compare_views(room, dict.fromkeys(s.PROFILES, _done()), None)


@pytest.mark.parametrize("level", ["views", "guess", "voice", "bounds"])
def test_exact_closed_objects_at_each_level(level):
    views = dict(neutral=_done(), peak=_done(), hp100=_done())
    voice = _voice()
    obj = {
        "views": views,
        "guess": views["hp100"][1],
        "voice": voice,
        "bounds": voice["bounds"],
    }[level]

    class Key(str):
        pass

    for key in tuple(obj):
        if level == "voice" and key == "bounds":
            continue  # Legacy activity may omit the entire extension.
        original = obj.pop(key)
        with pytest.raises(ValueError, match="^rv600_projection$"):
            s.compare_views("escritorio", views, voice)
        obj[Key(key)] = original  # Same spelling and equality, wrong key type.
        with pytest.raises(ValueError, match="^rv600_projection$"):
            s.compare_views("escritorio", views, voice)
        obj[key] = obj.pop(key)
    assert s.compare_views("escritorio", views, voice)["all_named_off"] == 1
    obj["extra"] = None
    with pytest.raises(ValueError, match="^rv600_projection$"):
        s.compare_views("escritorio", views, voice)


def test_single_frame_counts_and_bounds_reject_boolean_and_float_aliases():
    voice = dict(
        frames=1,
        voiced=1,
        strong=1,
        longest=1,
        bounds=dict(first=1, last=1, first_strong=1, last_strong=1),
    )
    assert _compare(_done(), _done(), _done(), voice)["brief"] == 1
    for obj in (voice, voice["bounds"]):
        for key in obj.keys() - {"bounds"}:
            for imitation in (True, 1.0):
                obj[key] = imitation
                with pytest.raises(ValueError, match="^rv600_projection$"):
                    _compare(_done(), _done(), _done(), voice)
            obj[key] = 1


def _gapped():
    # Weak endpoints 3 and 11, strong runs 4..6 and 8..10, gap at 7.
    return dict(
        frames=11,
        voiced=8,
        strong=6,
        longest=3,
        bounds=dict(first=3, last=11, first_strong=4, last_strong=10),
    )


def test_weak_edges_determine_the_prefix_even_with_a_gap_between_strong_runs():
    voice = _gapped()
    assert _compare(_done(), _done(), _done(), voice)["early_off"] == 1
    voice["bounds"]["first"] = 4
    voice["voiced"] -= 1
    assert _compare(_done(), _done(), _done(), voice)["prefix_off"] == 1
    assert (
        _compare(_done(), _done(), _done(), _voice(85) | {"frames": 87})["prefix_off"]
        == 1
    )


@pytest.mark.parametrize(
    "patch,edges",
    [
        ({"voiced": 7}, {}),  # Two outer endpoints require two weak frames.
        ({"longest": 2}, {}),  # Six strong frames need two gaps inside their span.
        ({"longest": 6}, {}),  # A single run cannot cover a gap.
        ({}, {"first_strong": 2}),  # Outside the voiced span.
        ({"frames": 12}, {"last_strong": 12}),
        ({}, {"last_strong": 8}),  # Too narrow for six strong frames.
        ({"strong": 1, "longest": 1}, {}),  # A singleton has identical bounds.
        ({"strong": 0, "longest": 0}, {}),  # No strong voice requires zero bounds.
    ],
)
def test_impossible_gaps_and_edges_fail_closed(patch, edges):
    voice = _gapped() | patch
    voice["bounds"].update(edges)
    with pytest.raises(ValueError, match="^rv600_projection$"):
        _compare(_done(), _done(), _done(), voice)

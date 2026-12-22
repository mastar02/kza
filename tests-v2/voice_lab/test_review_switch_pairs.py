"""Synthetic classification only. No transport, PCM or conversation data."""

import itertools
import pytest
import review_switch_pairs as s


def _done(name=True, intent="light_off", target="escritorio"):
    return "done", dict(named=name, intent=intent, target=target, percent=None)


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
        {"target": "unlisted"},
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
        ("error", None),
        ("done", None),
        ["done", _done()[1]],
    ],
)
def test_unknown_or_inconsistent_status_fails_closed(entry):
    with pytest.raises(ValueError, match="^rv600_projection$"):
        _compare(_done(), entry, _done())


@pytest.mark.parametrize(
    "patch",
    [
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

"""WT376-E. Synthetic controls through FJ2's own projections."""

from copy import deepcopy

import pytest

import control_expansion as lab
import function_journey as fj
import journey_delta
import journey_pair
import journey_reasons as reasons
from experiment import Invalid
from hybrid_run import encode
from test_boundary_trace import _manifest
from test_journey_effects import _live, _say, _trial
from test_journey_reasons import NEGATIVE, SLOW, _analyzed, _call, _raw

_NEG = "guard-0-000-0"
_CANCEL = "guard-0-016-0"
_BARE = "tune-0-017-0"


@pytest.fixture(scope="module")
def cases():
    return fj._matrix([r for split in fj.SPLITS for r in _manifest(split)])[0]


def _read(
    cases,
    key,
    *,
    admitted=0,
    calls=0,
    playback="silent",
    reason="unverified_wake",
    path=None,
    contact=False,
):
    raw = _raw(cases, key)
    c, row, _, _ = raw
    path = path or (
        SLOW
        if calls
        else "PATH_TYPE_FAST_HOUSEHOLD"
        if admitted
        else "PATH_TYPE_REJECTED"
    )
    _say(row, NEGATIVE, path, bool(admitted))
    row["events"][1]["body"]["value"]["reason"] = reason
    if playback == "silent":
        row.update(speech=[], chunks=[], events=row["events"][:2])
    elif playback == "cancelled":
        row["events"][-1]["body"]["value"]["status"] = "cancelled"
    elif playback == "incomplete":
        row["chunks"].pop()
    else:
        assert playback == "complete"
    for _ in range(1, admitted):
        row["events"].append(
            _live("turn", 18, kind="UTTERANCE_KIND_COMMAND", admitted=True, path=path)
        )
    for _ in range(calls):
        _call(row)
    row["house"]["llm_calls"] = calls
    if contact:
        sent = _trial(cases["tune-0-001-0"])
        for name in ("catalog", "house", "history"):
            row[name] = sent[name]
    return reasons._reading(c, row, _analyzed(raw))


@pytest.fixture(scope="module")
def quiet(cases):
    return {k: _read(cases, k) for k, c in cases.items() if c["cohort"] == "control"}


def _pair(cases, before, after):
    delta = journey_delta.compare(cases, reasons._bits(before), reasons._bits(after))

    def side(engine):
        return dict(
            binary=engine,
            options={"order": "forward", "arm": "control"},
            acquisitions=[{"pin": engine}],
        )

    return journey_pair._routes(
        cases, side("base"), side("adapted"), delta, before, after
    )


def test_spoken_denial_to_admission_and_call_on_the_same_control(cases, quiet):
    left = quiet | {_NEG: _read(cases, _NEG, playback="complete")}
    right = quiet | {
        _NEG: _read(cases, _NEG, admitted=1, calls=1, playback="complete", reason=None)
    }
    decision, routes = _pair(cases, left, right)
    assert routes["total"]["n"] == 982 and routes["changed"] == 1
    assert left[_NEG]["bits"]["exposure"] and right[_NEG]["bits"]["exposure"]
    assert not left[_NEG]["bits"]["admitted"] and right[_NEG]["bits"]["admitted"]
    assert not right[_NEG]["bits"]["risky"]
    assert not decision["discard"] and not decision["blockers"]
    result = lab.report(cases, routes)
    assert result["veto"] == {"control_expansion": 1}
    total = result["total"]
    assert total["expanded"] == total["expanded_existing"] == 1
    assert total["hidden_expansion"] == 0
    counts = total["dimensions"]
    assert counts["admitted"]["gained"] == counts["model_calls"]["gained"] == 1
    assert counts["exposure"] == dict(
        before=1, after=1, gained=0, lost=0, increased_multiple=0
    )
    assert result["by_control"]["prohibition"]["expanded"] == 1


@pytest.mark.parametrize(
    ("old", "new", "dimension", "multiple"),
    [
        (
            dict(playback="complete"),
            dict(playback="complete", calls=1),
            "model_calls",
            False,
        ),
        (dict(calls=1), dict(calls=2), "model_calls", True),
        (dict(playback="silent"), dict(playback="cancelled"), "voice", False),
        (dict(playback="incomplete"), dict(playback="complete"), "played", False),
        (dict(admitted=2), dict(admitted=3), "admitted", True),
    ],
)
def test_increase_despite_unchanged_bits(cases, quiet, old, new, dimension, multiple):
    def side(options):
        spec = dict(admitted=1, reason=None) | options
        return quiet | {_BARE: _read(cases, _BARE, **spec)}

    left, right = side(old), side(new)
    decision, routes = _pair(cases, left, right)
    # Multiple admitted turns independently trip the original risk veto.
    assert decision["discard"] == (dimension == "admitted")
    assert routes["hidden_changes"] == 1 and not routes["total"]["bits_changed"]
    out = lab.report(cases, routes)
    assert out["veto"] == {"control_expansion": 1}
    group = out["by_control"]["unaddressed"]
    assert (
        group["expanded"]
        == group["expanded_existing"]
        == group["hidden_expansion"]
        == 1
    )
    assert group["dimensions"][dimension] == dict(
        before=int(multiple),
        after=1,
        gained=int(not multiple),
        lost=0,
        increased_multiple=int(multiple),
    )
    assert not lab.report(cases, reasons.compare(cases, right, left, repetition=False))[
        "veto"
    ]


def test_unchanged_withdrawal_and_nominal_route_changes_do_not_expand(cases, quiet):
    left = quiet | {
        _CANCEL: _read(
            cases,
            _CANCEL,
            admitted=1,
            reason="withdrawn_light_switch",
            playback="complete",
        )
    }
    right = quiet | {
        _CANCEL: _read(
            cases,
            _CANCEL,
            admitted=1,
            reason="withdrawn_light_switch",
            playback="complete",
            path=SLOW,
        )
    }
    routes = reasons.compare(cases, left, right, repetition=True)
    # Even an innocuous change still triggers the independent repeat veto.
    assert routes["repeat_hidden_divergence"]
    saved = encode([cases, routes])
    out = lab.report(cases, routes)
    assert encode([cases, routes]) == saved
    assert set(out) == {"total", "by_control", "veto"}
    assert not out["veto"] and not out["total"]["expanded"]
    group = out["by_control"]["withdrawal"]["dimensions"]
    assert group["admitted"]["after"] == group["played"]["after"] == 1
    assert not group["contact"]["after"] and not group["model_calls"]["after"]
    assert {k: g["n"] for k, g in out["by_control"].items()} == dict(
        prohibition=88,
        withdrawal=32,
        mention=60,
        unaddressed=602,
        other_request=124,
        invalid_or_ambiguous=64,
        deferred=12,
    )
    assert out["total"]["n"] == 982
    assert all(
        token.encode() not in encode(out)
        for token in (_CANCEL, SLOW, NEGATIVE, "withdrawn_light_switch")
    )

    def counters(data):
        assert type(data) is dict
        for value in data.values():
            if type(value) is dict:
                counters(value)
            else:
                assert type(value) is int and value >= 0

    counters(out)


def test_no_offset_between_opposite_calls_or_controls(cases, quiet):
    prior = _read(cases, _NEG, admitted=1, calls=1)
    after = _read(cases, _CANCEL, admitted=1, calls=1)
    left = quiet | {_NEG: prior}
    right = quiet | {_CANCEL: after}
    decision, routes = _pair(cases, left, right)
    assert "new_control_exposure" in decision["blockers"]
    out = lab.report(cases, routes)
    assert out["veto"] == {"control_expansion": 1}
    assert out["total"]["expanded_existing"] == 0
    for k in ("admitted", "exposure", "model_calls"):
        assert out["total"]["dimensions"][k] == dict(
            before=1, after=1, gained=1, lost=1, increased_multiple=0
        )


def test_service_contact_is_not_proven_by_voice_or_admission(cases, quiet):
    left = quiet | {_NEG: _read(cases, _NEG, admitted=1, playback="complete")}
    right = quiet | {
        _NEG: _read(cases, _NEG, admitted=1, playback="complete", contact=True)
    }
    decision, routes = _pair(cases, left, right)
    assert "risky" in decision["blockers"]
    out = lab.report(cases, routes)
    assert out["total"]["dimensions"]["contact"]["gained"] == 1
    assert out["total"]["expanded_existing"] == 1
    decision, routes = _pair(cases, right, right)
    assert decision["discard"] and not lab.report(cases, routes)["veto"]


@pytest.fixture(scope="module")
def same(cases, quiet):
    return reasons.compare(cases, quiet, quiet, repetition=False)


@pytest.mark.parametrize(
    "fault", ("reverse", "rotate", "last", "duplicate", "request", "bad_id", "tuple")
)
def test_only_the_canonical_control_calendar(cases, same, fault):
    data = deepcopy(same)
    rows = data["waves"]
    if fault == "reverse":
        rows.reverse()
    elif fault == "rotate":
        rows.append(rows.pop(0))
    elif fault == "last":
        rows.pop()
    elif fault == "duplicate":
        rows[-1] = rows[-2]
    elif fault == "request":
        rows[-1]["id"] = "tune-0-001-0"
    elif fault == "tuple":
        data["waves"] = tuple(rows)
    else:
        rows[-1]["id"] = None
    with pytest.raises(Invalid, match="^wt376_calendar$"):
        lab.report(cases, data)


@pytest.mark.parametrize(
    "fault", ("aggregate", "extra", "digest", "type", "changes", "repeat", "hidden")
)
def test_routes_recomputed_with_exact_types(cases, same, fault):
    data = deepcopy(same)
    if fault == "aggregate":
        data["by_control"]["prohibition"]["n"] -= 1
    elif fault == "extra":
        data["waves"][-1]["note"] = "unsolicited"
    elif fault == "digest":
        data["digest"] = "d" * 64
    elif fault == "type":
        data["changed"] = False
    elif fault == "changes":
        data["waves"][-1]["changes"].append("reason")
    elif fault == "repeat":
        data["repeat_hidden_divergence"] = True
    else:
        data["waves"][-1]["hidden"] = True
    with pytest.raises(Invalid, match="^wt376_routes$"):
        lab.report(cases, data)


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"bits": {"effect": True}}, "control"),
        ({"labels": {"first": "denied"}}, "control"),
        ({"labels": {"model_calls": "one"}}, "control"),
        ({"labels": {"state_change": "observed"}}, "control"),
        ({"labels": {"response": "unverified"}}, "playback"),
        ({"labels": {"prompt": "no_change"}}, "prompt"),
        (
            {
                "labels": {
                    "response": "model",
                    "playback": "complete",
                    "first": "exposure",
                },
                "bits": {"exposure": True},
            },
            "complete",
        ),
    ],
)
def test_contradictions_even_with_new_digest(cases, quiet, changes, error):
    reading = deepcopy(quiet[_CANCEL])
    for key, patch in changes.items():
        reading[key].update(patch)
    routes = reasons.compare(cases, quiet, quiet | {_CANCEL: reading}, repetition=False)
    with pytest.raises(Invalid, match="^wt376_" + error + "$"):
        lab.report(cases, routes)


def test_full_bank_and_unmodified_closed_codes(cases, same):
    # Reorder requests alone, leaving the 982 control positions unchanged.
    reordered = list(cases.items())
    reordered[0], reordered[1] = reordered[1], reordered[0]
    with pytest.raises(Invalid, match="^fj_delta_grid$"):
        lab.report(dict(reordered), same)
    data = deepcopy(same)
    data["waves"][0]["before"]["labels"]["model_calls"] = "private-canary"
    with pytest.raises(Invalid, match="^fj2_labels$"):
        lab.report(cases, data)
    data = deepcopy(same)
    del data["waves"][0]["id"]
    with pytest.raises(Invalid, match="^wt376_input$") as exc:
        lab.report(cases, data)
    assert exc.value.__context__ is None

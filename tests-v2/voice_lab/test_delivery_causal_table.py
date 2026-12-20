"""FT75. No future island, second pass or label can repair a missing vote."""

import pytest

import delivery_causal_table as table
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_reach as fixtures
from test_transfer_projection import T, result

matrix = fixtures.matrix
bank = fixtures.bank
inputs = fixtures.inputs
trial = fixtures.trial


def _ready():
    ballot = dict.fromkeys(table.inputs.NAMES, (True, True))
    event = table.timing.Evidence(10, 12, 30, None, None, None, 51)
    tail = table.veto._observe([(0.0, 0.01)] * 90, 41, 51)
    return ballot, event, tail


@pytest.mark.parametrize("key", ["primary", "bank"])
def test_bounded_pulse_does_not_wait_for_its_next_frame(key):
    ballot, event, tail = _ready()
    for i, crossed in ((4, True), (29, True), (30, False), (40, False), (None, False)):
        opened = table._before_vote(ballot, event._replace(**{key: i}), tail)
        assert opened["joint"] == opened["pulse"] == (crossed, crossed)
        assert opened["either"] == opened["stable"] == (True, True)
    assert table._before_vote(ballot, event._replace(probe=7), tail)["pulse"] == (
        False,
        False,
    )


def test_no_combining_margin_votes_from_opposite_orders():
    ballot, event, tail = _ready()
    ballot["l6k4"] = (True, False)
    ballot["l6k2"] = (False, True)
    opened = table._before_vote(ballot, event, tail)
    assert opened["ipa"] == (True, False)
    assert opened["stable"] == opened["either"] == (False, False)
    assert opened["closed"] == (True, True)


@pytest.mark.parametrize(
    "event", [None, table.timing.Evidence(7, 9, 12, 8, 9, 8, None)]
)
def test_no_closed_island_has_no_exposure(event):
    assert not any(any(v) for v in table._gates(None, event, None).values())


def test_missing_lead_is_not_synthetic_silence():
    ballot, event, tail = _ready()
    assert table._gates(ballot, event._replace(onset=6), tail)["ipa", "immediate"] == (
        True,
        True,
    )
    event = event._replace(onset=5)
    assert not any(any(v) for v in table._gates(None, event, tail).values())
    with pytest.raises(Invalid):
        table._gates(ballot, event, tail)


@pytest.mark.parametrize(
    "change",
    ["absent", "order", "truthy", "length", "truncated", "warped", "expired", "extra"],
)
def test_malformed_observations_do_not_authorize(change):
    ballot, event, tail = _ready()
    if change == "absent":
        ballot = None
    elif change == "order":
        ballot = dict(reversed(list(ballot.items())))
    elif change == "truthy":
        ballot["l6k4"] = (1, True)
    elif change == "length":
        ballot["l6k2"] = (True,)
    elif change == "truncated":
        tail = tail._replace(available=23)
    elif change == "warped":
        tail = tail._replace(closed_at=50)
    elif change == "expired":
        tail = tail._replace(original=tail.original._replace(state="unknown"))
    else:
        tail = tail._replace(combined=tail.combined._replace(state="continued"))
    with pytest.raises(Invalid):
        table._gates(ballot, event, tail)


@pytest.mark.parametrize(
    "suffix,allowed",
    [
        ([(0.0, 0.01)] * 23, (True, False, False)),
        ([(0.0, 0.01)] * 24, (True, True, True)),
        ([(0.0, 0.01)] * 24 + [(1.0, 0.4)] * 2, (True, True, True)),
        ([(0.0, 0.01)] * 22 + [(1.0, 0.4)] * 2, (True, False, False)),
        ([(0.0, 0.01)] * 23 + [(0.0, 0.0)], (True, False, False)),
        (
            [(1.0, 0.4), (0.0, 0.01), (1.0, 0.4)] + [(0.0, 0.01)] * 21,
            (True, True, False),
        ),
        ([(1.0, 0.001)] * 3 + [(0.0, 0.01)] * 21, (True, True, False)),
    ],
)
def test_bounded_tail_is_only_a_veto(suffix, allowed):
    ballot, event, _ = _ready()
    tail = table.veto._observe([(0.0, 0.01)] * 51 + suffix, 41, 51)
    grid = table._gates(ballot, event, tail)
    assert tuple(grid["ipa", w] for w in table.WAIT) == tuple((v, v) for v in allowed)


def test_disagreement_or_partial_only_debits_light_risk():
    case = dict(
        request=True,
        cohort="reference",
        control=None,
        room="escritorio",
        goal="f02",
        expected="off",
    )
    a = result(T)
    b = result(T, explicit_room=True, targeted=True)
    for pair, complete in [((a, b), True), ((None, a), True), ((b, b), False)]:
        bits = table._bits(case, complete, pair)
        assert bits["light"] and bits["light_without_credit"]
        assert not bits["qualified"] and not bits["strict"]
    assert table._bits(case, True, (a, a))["strict"]
    assert table._bits(case, True, (b, b))["qualified"]
    assert not table._bits(case, True, (b, b))["strict"]


def test_clock_is_signed_and_reports_cost_only_for_observed_waves():
    rows = [dict(end=52 * 1280), dict(end=48 * 1280)]
    events = [_ready()[1]] * 2
    assert table._time(rows, events, set(), "combined")["p50"] is None
    assert table._time(rows, events, {0, 1}, "immediate") == dict(
        n=2, early=1, p50=-80, p95=240, p99=240
    )
    assert table._time(rows, events, {0, 1}, "original")["p50"] == 1840


def _new(trial):
    tape = {}
    for k, event in zip(trial["cases"], trial["clock"]["pause"], strict=True):
        eligible = (
            event is not None and event.closed_at is not None and event.onset >= 6
        )
        tape[k] = dict.fromkeys(table.inputs.NAMES, (True, True)) if eligible else None
    return {k: v for k, v in trial.items() if k != "flags"} | dict(tape=tape)


def test_full_matrix_distinguishes_following_speech_from_open_and_quiet(trial):
    prior = table.reach.report(**trial)
    report = table.report(**_new(trial))
    raw = encode(report)
    assert report["prior_totals_sha256"] == sha(encode(prior))
    assert report["groups"]["all"]["n"] == 1204
    assert report["groups"]["holdout_missed"]["n"] <= report["groups"]["missed"]["n"]
    assert not any(k.encode() in raw for k in trial["cases"])
    assert T.encode() not in raw
    assert report["synthetic_only"] and not report["physical_actions_measured"]
    assert (
        not report["production_authorized_by_report"]
        and not report["independent_validation"]
    )
    assert not report["repeats_are_independent"]
    old = prior["groups"]["prohibition"]["masks"]["long"]["masked"]
    new = report["groups"]["prohibition"]["gates"]["stable"]
    assert old["n"] == 2
    assert new["immediate"]["both"] == 3
    assert new["original"]["both"] == new["combined"]["both"] == 1
    for arm in ("nano+turbo", "turbo", "nano"):
        assert new["immediate"]["readers"][arm]["light_without_credit"] == 3
        assert new["original"]["readers"][arm]["light_without_credit"] == 1


def test_future_data_and_labels_not_visible_to_gates(trial):
    values = _new(trial)
    select = ("tape", "views", "clock", "tails", "readings", "outcomes")

    def observe():
        return table._observe(*(values[k] for k in select))

    original = observe()
    parts = values["views"]["pause"]
    i = fixtures._positions(trial, "prohibition")[2]
    assert len(parts[i]) > 1 and parts[i][0]["closed"]
    assert original[i][0]["closed", "immediate"] == (True, True)
    parts[i] = parts[i][:1]
    values["cases"].clear()
    assert observe() == original


@pytest.mark.parametrize("field", ["combined", "persistent", "two_of_three"])
def test_verdict_types_are_not_interchangeable(field):
    ballot, event, tail = _ready()
    fake = (
        tuple(tail.original)
        if field == "combined"
        else tail.original._replace(frames=24.0)
    )
    with pytest.raises(Invalid):
        table._gates(ballot, event, tail._replace(**{field: fake}))


def test_inverted_grid_fails_before_scoring(trial):
    values = _new(trial)
    values["tape"] = dict(reversed(list(values["tape"].items())))
    with pytest.raises(Invalid):
        table.report(**values)


@pytest.mark.parametrize("kind", ["two_of_three", "persistent"])
def test_additional_veto_has_to_precede_an_adjacent_native_veto(kind):
    hot = (1.0, 0.2)
    quiet = (0.0, 0.01)
    soft = (1.0, 0.001)
    seq = [hot, quiet, hot, hot] if kind == "two_of_three" else [soft] * 3 + [hot, hot]
    t = table.veto._observe([quiet] * 51 + seq, 41, 51)
    assert t.combined.reason == kind and t.original.reason == "adjacent"
    assert table._wait(t) == dict(immediate=True, original=False, combined=False)
    changed = t.combined._replace(frames=t.original.frames)
    with pytest.raises(Invalid):
        table._wait(t._replace(combined=changed, **{kind: changed}))

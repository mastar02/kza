"""WK501. Vary synthetic WT307 observations before sealing complete BA1 pages."""

import json

import pytest

from experiment import Invalid
import journey_crops
import native_p12_pair as lab
from test_adapted_pair import _bracket
from test_journey_onset import OFF, _batch
from test_native_p12_pair import _subset
import test_native_p12_series as fixture

series = fixture.series
series_native = fixture.series_native


@pytest.fixture
def replay(series, monkeypatch, request):
    _, cases, _ = series
    scenes = [
        k
        for k, c in cases.items()
        if c["cohort"] == "reference" and c["expected"] == "ask_scene"
    ]

    def evaluate(edit, *, full=False):
        legs = iter(fixture.RUNS)

        def prepare(rows, calls, index):
            tied = None
            if index["options"]["arm"] == "reference":
                policy, order = next(legs)
                assert index["options"]["order"] == order
                by_id = {row["case"]["id"]: row for row in rows}
                assert len(rows) == len(by_id) == 80
                tied = edit((policy, order), by_id, calls)
            _bracket(rows, calls, index)
            for row in rows:
                # The PJ68 fixture ties every marker. Certify the remaining
                # rows one microsecond later in the same historical ms.
                marker = row["events"][-1]
                edge = marker["us"] + int(row is not tied)
                marker["body"] = dict(end_before_us=edge, end_after_us=edge)

        # Change only the fixture writer. The reader verifies every page,
        # reopens its ramp and reconstructs all PJ87 and WT307 observations.
        monkeypatch.setattr(fixture, "_bracket", prepare)
        s = request.getfixturevalue("series_native")
        assert next(legs, None) is None
        if full:
            specs = dict(reference=s.specs, variant=fixture.add_variants(series, s))
            return json.loads(lab.build(s.root, s.wt, s.binary, specs))
        paths = _subset(s)
        bank, fixed, _, _ = lab._snapshot(s.root, paths, s.wt, s.binary)
        return lab._cohort(s.root, bank, fixed, s.wt, s.binary, paths, "reference")

    return evaluate, scenes


def _deny(row, reason):
    row["speech"] = []
    row["chunks"] = []
    row["events"] = [e for e in row["events"] if e["event"] not in ("tts", "play_end")]
    (turn,) = lab.pj._turns(row)
    turn.update(admitted=False, reason=reason)


def _one_tie(panel, policy, order, *, withheld, added_risk):
    for p, o in fixture.RUNS:
        leg = panel["runs"][p][o]
        audit = leg["observation"]
        if (p, o) != (policy, order):
            assert not any(audit.values())
            continue
        assert leg["counts"]["total"]["flags"]["observation_tie"] == 1
        assert audit["uncertified"] == audit["clock_invalid"] == 1
        assert audit["withheld"] == withheld and audit["added_risk"] == added_risk
        # No other incident or missing observation can explain this veto.
        assert sum(audit.values()) == 2 + withheld + added_risk


@pytest.mark.parametrize("initial_risk", [False, True])
def test_one_tie_preserves_the_effect_and_any_prior_risk(replay, initial_risk):
    evaluate, _ = replay

    def edit(leg, rows, calls):
        row = rows[OFF]
        (pub,) = (e["body"] for e in row["events"] if e["event"] == "publication")
        pub["leading_speech_cut"] = initial_risk
        return row if leg == ("probe", "reverse") else None

    panel = evaluate(edit)
    probe = panel["runs"]["probe"]
    prior, tied = (probe[order] for order in ("forward", "reverse"))
    delta = int(not initial_risk)
    _one_tie(panel, "probe", "reverse", withheld=delta, added_risk=delta)
    a, b = (leg["counts"]["total"]["bits"] for leg in (prior, tied))
    assert a["effect"] == b["effect"] > 0
    assert a["risky"] == int(initial_risk) and b["risky"] == 1
    assert a["success"] - b["success"] == delta
    assert panel["routes"]["groups"]["f02"]["bits"]["success"]["after"] == 5
    expected = {"clock_invalid", "route_risky"}
    if not initial_risk:
        expected.update({"route_lost_success", "route_repeat_divergence"})
    assert panel["blockers"] == sorted(expected)


def test_invalid_clock_alone_blocks_even_when_already_denied(replay):
    evaluate, scenes = replay

    def edit(leg, rows, calls):
        row = rows[scenes[0]]
        _deny(row, "unverified_wake")
        return row if leg == ("ordinary", "forward") else None

    # Reach the final decision only with both complete, authenticated cohorts.
    result = evaluate(edit, full=True)
    assert result["discard"] and not result["may_measure_controls"]
    assert result["blockers"] == [
        "fewer_than_five_recoveries",
        "no_reference_f02_recovery",
        "reference_clock_invalid",
    ]
    panel = result["cohorts"]["reference"]
    _one_tie(panel, "ordinary", "forward", withheld=0, added_risk=0)
    assert panel["routes"]["veto"] == panel["crops"]["veto"] == {}
    assert panel["blockers"] == ["clock_invalid"]


@pytest.mark.parametrize("move", [False, True])
def test_repeat_correction_checks_positions_even_when_all_routes_agree(replay, move):
    evaluate, scenes = replay

    def edit(leg, rows, calls):
        # Both reasons map to FJ2 'other'. Move one correction to another
        # position in just one leg, preserving the total and all bits.
        omitted = 1 if move and leg == ("probe", "reverse") else 2
        for i, key in enumerate(scenes[:3]):
            _deny(
                rows[key], "unseen" if i == omitted else "incomplete_light_correction"
            )

    panel = evaluate(edit)
    ordinary = panel["runs"]["ordinary"]
    same = ordinary["forward"]["corrections"]
    assert same == ordinary["reverse"]["corrections"]
    assert same == panel["runs"]["probe"]["forward"]["corrections"]
    moved = panel["runs"]["probe"]["reverse"]["corrections"]
    assert same["turns"] == moved["turns"] == 2
    assert (same["positions"] != moved["positions"]) is move
    assert (same["digest"] != moved["digest"]) is move
    assert not panel["routes"]["veto"]
    assert panel["blockers"] == (["repeat_correction"] if move else [])


def test_repeat_route_with_identical_bits_still_blocks(replay):
    evaluate, scenes = replay

    def edit(leg, rows, calls):
        reason = (
            "ambiguous_room" if leg == ("ordinary", "reverse") else "unverified_wake"
        )
        _deny(rows[scenes[0]], reason)

    panel = evaluate(edit)
    repeat = panel["routes"]["repetitions"]["ordinary"]
    assert repeat["changed"] == 0 and repeat["routes"]["hidden_changes"] == 1
    assert panel["blockers"] == [
        "route_repeat_divergence",
        "route_repeat_hidden_divergence",
    ]


def test_one_earlier_start_only_changes_crop_and_publication(replay, series):
    evaluate, _ = replay
    root, cases, _ = series
    wave, _ = journey_crops._tracks(root, cases[OFF], "solo")["escritorio"]

    def edit(leg, rows, calls):
        if leg == ("probe", "forward"):
            # Rebuild the publication and the matching ASR RPC together.
            [row], ledger = _batch((cases, {OFF: wave}), OFF, lo=29)
            rows[OFF].update(row)
            i = list(rows).index(OFF)
            calls["calls"][i] = dict(ledger["calls"][0], index=i)

    panel = evaluate(edit)
    assert not panel["routes"]["veto"]
    changes = panel["crops"]["repetitions"]["probe"]["groups"]["f02"]["paired"]
    assert changes["substituted"] == changes["different_pcm"] == 1
    assert panel["blockers"] == ["crop_repeat_crop", "crop_repeat_publication"]


def test_missing_leg_never_scores_a_partial_reference_cohort(series_native):
    s = series_native
    paths = _subset(s)
    cases, fixed, _, _ = lab._snapshot(s.root, paths, s.wt, s.binary)
    del paths["reference", "ordinary", "reverse", 0]
    with pytest.raises(Invalid, match="^wk497_inventory$"):
        lab._cohort(s.root, cases, fixed, s.wt, s.binary, paths, "reference")

"""WK501. Vary synthetic WT307 observations before sealing complete BA1 pages."""

import json

import pytest

from experiment import Invalid
import journey_crops
import native_p12_pair as lab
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
        store = fixture._store
        expected = iter(
            (cohort, policy, order, page)
            for cohort in (lab.REQUESTS if full else ("reference",))
            for policy, order in lab.LEGS
            for page in range(lab.wk.driver.BATCHES[cohort])
        )

        def prepare(s, policy, rows, calls, index):
            options = index["options"]
            cohort, order = options["arm"], options["order"]
            assert (cohort, policy, order, options["batch"]) == next(expected)
            markers = [r["events"].pop() for r in rows]
            tied = None
            if cohort == "reference":
                by_id = {row["case"]["id"]: row for row in rows}
                assert len(rows) == len(by_id) == 80
                tied = edit((policy, order), by_id, calls)
                assert tied is None or any(row is tied for row in rows)
            for row, marker in zip(rows, markers, strict=True):
                # The fixture ties every marker. Separate every other
                # observation by one microsecond in the same historical ms.
                end = (row["end_ms"] - row["origin_ms"]) * 1000
                assert marker == dict(
                    event="feed_end",
                    us=end,
                    body=dict(end_before_us=end, end_after_us=end),
                )
                edge = end + int(row is not tied)
                marker["body"].update(end_before_us=edge, end_after_us=edge)
                row["events"].append(marker)
            return store(s, policy, rows, calls, index)

        # The writer receives the actual policy. Keep the original sealing
        # and replay code, including PJ87 and WT307, on every page.
        monkeypatch.setattr(fixture, "_store", prepare)
        s = request.getfixturevalue("series_native")
        if full:
            specs = dict(reference=s.specs, variant=fixture.add_variants(series, s))
        assert next(expected, None) is None
        if full:
            return json.loads(lab.build(s.root, s.wt, s.binary, specs))
        paths = _subset(s)
        bank, fixed, _, _ = lab._snapshot(s.root, paths, s.wt, s.binary)
        return lab._cohort(s.root, bank, fixed, s.wt, s.binary, paths, "reference")

    return evaluate, scenes


def _silent(row):
    row["speech"] = []
    row["chunks"] = []
    row["events"] = [e for e in row["events"] if e["event"] not in ("tts", "play_end")]


def _deny(row, reason):
    _silent(row)
    (turn,) = lab.pj._turns(row)
    turn.update(admitted=False, reason=reason)


def _observations(panel, tie=None, *, withheld=0, added_risk=0):
    for p, o in fixture.RUNS:
        leg = panel["runs"][p][o]
        n = int((p, o) == tie)
        total = leg["counts"]["total"]
        assert (
            total["waves"] == panel["routes"]["n"] == total["conditional_asr"]["reads"]
        )
        flags = total["flags"]
        assert flags.get("observation_tie", 0) == n
        assert not flags.get("observation_late", 0)
        assert leg["observation"] == dict(
            uncertified=n,
            clock_invalid=n,
            withheld=n * withheld,
            added_risk=n * added_risk,
            no_delivery=0,
            no_reference_receipt=0,
        )


def _unchanged_routes(panel):
    _observations(panel)
    routes = panel["routes"]
    assert not routes["veto"]
    for comparisons in ("orders", "repetitions"):
        for result in routes[comparisons].values():
            assert result["changed"] == result["routes"]["changed"] == 0
    runs = panel["runs"]
    bits = [runs[p][o]["counts"]["total"]["bits"] for p, o in fixture.RUNS]
    assert all(b == bits[0] for b in bits)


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
    _observations(panel, ("probe", "reverse"), withheld=delta, added_risk=delta)
    a, b = (leg["counts"]["total"]["bits"] for leg in (prior, tied))
    assert a["effect"] == b["effect"] > 0
    assert a["risky"] == int(initial_risk) and b["risky"] == 1
    assert a["success"] - b["success"] == delta
    f02 = panel["routes"]["groups"]["f02"]
    assert f02["n"] == 6
    assert f02["bits"]["success"] == dict(before=5 + delta, after=5, gained=0, lost=0)
    expected = {"clock_invalid", "route_risky"}
    if not initial_risk:
        expected.update({"route_lost_success", "route_repeat_divergence"})
    assert panel["blockers"] == sorted(expected)


@pytest.mark.parametrize("tie", [False, True])
def test_invalid_clock_alone_blocks_even_when_already_denied(replay, series, tie):
    evaluate, scenes = replay
    # Exactly five successful replies restored by the probe, including a
    # single F02. Keep the verified device effects on both arms throughout.
    on = [
        k
        for k, case in series[1].items()
        if case["cohort"] == "reference" and case["goal"] == "f01"
    ]

    def edit(leg, rows, calls):
        if leg[0] == "ordinary":
            for key in [OFF, *on[:4]]:
                _silent(rows[key])
        # The tie only touches a separate denial that can never earn credit.
        row = rows[scenes[0]]
        _deny(row, "unverified_wake")
        return row if tie and leg == ("ordinary", "forward") else None

    result = evaluate(edit, full=True)
    panel, variant = (result["cohorts"][k] for k in lab.REQUESTS)
    _observations(panel, ("ordinary", "forward") if tie else None)
    _unchanged_routes(variant)
    assert variant["blockers"] == []
    assert variant["routes"]["groups"]["all"]["recovered"] == 0
    groups = panel["routes"]["groups"]
    assert groups["all"]["recovered"] == groups["all"]["bits"]["reply"]["gained"] == 5
    assert groups["all"]["lost"] == 0 and groups["f02"]["recovered"] == 1
    effect = groups["all"]["bits"]["effect"]
    assert effect["before"] == effect["after"] > 0
    assert effect["gained"] == effect["lost"] == 0
    assert panel["routes"]["veto"] == panel["crops"]["veto"] == {}
    assert panel["blockers"] == (["clock_invalid"] if tie else [])
    assert result["blockers"] == (["reference_clock_invalid"] if tie else [])
    assert result["discard"] is tie
    assert result["may_measure_controls"] is not tie
    assert result["production_authorized_by_report"] is False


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
    _unchanged_routes(panel)
    assert panel["blockers"] == (["repeat_correction"] if move else [])


def test_repeat_route_with_identical_bits_still_blocks(replay):
    evaluate, scenes = replay

    def edit(leg, rows, calls):
        reason = (
            "ambiguous_room" if leg == ("ordinary", "reverse") else "unverified_wake"
        )
        _deny(rows[scenes[0]], reason)

    panel = evaluate(edit)
    _observations(panel)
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
            i = list(rows).index(OFF)
            assert len(calls["calls"]) == len(rows)
            call = calls["calls"][i]
            (pub,) = (
                e["body"] for e in rows[OFF]["events"] if e["event"] == "publication"
            )
            assert call["index"] == i and call["pcm_sha256"] == pub["pcm_sha256"]
            (earlier,) = ledger["calls"]
            assert row.keys() == rows[OFF].keys()
            rows[OFF].update(row)
            calls["calls"][i] = dict(earlier, index=i)

    panel = evaluate(edit)
    _unchanged_routes(panel)
    crops = panel["crops"]["repetitions"]
    assert not crops["ordinary"]["groups"]["all"]["paired"]["publication_changed"]
    changes = crops["probe"]["groups"]["f02"]["paired"]
    assert changes["substituted"] == changes["different_pcm"] == 1
    assert panel["blockers"] == ["crop_repeat_crop", "crop_repeat_publication"]


def test_missing_leg_never_scores_a_partial_reference_cohort(series_native):
    s = series_native
    paths = _subset(s)
    cases, fixed, _, _ = lab._snapshot(s.root, paths, s.wt, s.binary)
    del paths["reference", "ordinary", "reverse", 0]
    with pytest.raises(Invalid, match="^wk497_inventory$"):
        lab._cohort(s.root, cases, fixed, s.wt, s.binary, paths, "reference")

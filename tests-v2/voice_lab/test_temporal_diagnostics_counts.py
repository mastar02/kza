"""HX922. Invented BA1 labels, HX859 captures and HX908 receipts."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
import temporal_diagnostics_counts as study
import test_temporal_diagnostics_probe as stages
import test_temporal_diagnostics_read as source
import test_temporal_endpoint_score as native

F = native.F
OFF, VAR, ROOM, QUERY = native.OFF, native.VARIANT, native.ROOM, native.QUERY
NEG, CANCEL, BARE = native.NEGATED, native.CANCEL, native.UNNAMED


def _clip():
    return dict(source.clip(), rms=0.1)


def _grid(*keys):
    cases, base, trial, _ = native._rows(*keys)
    for k in keys:
        cases[k].update(onset=24 * F, end=64 * F, samples=110 * F)
        for event in (base[k], trial[k]):
            event.update(
                frames=110,
                trace=[[0.0, 0.0, 1.25] for _ in range(110)],
                peak=0.0,
                secondary=0.0,
            )
        native._publish(trial[k], _clip())
    ticks = dict.fromkeys(keys, 44)
    return cases, base, trial, {k: source.row() for k in keys}, ticks, ticks.copy(), {}


def _stop(probe, handoff=None):
    return dict(probe=probe.copy(), literal=[0] * 4, receipt=None, handoff=handoff)


def _check_counts(obj):
    if type(obj) is dict:
        for name, item in obj.items():
            assert type(name) is str
            _check_counts(item)
    else:
        assert type(obj) is int and obj >= 0


def test_groups_paired_once_and_no_credit_for_discordant_or_unscheduled():
    grid = _grid(OFF, ROOM, QUERY, NEG, BARE, VAR, CANCEL)
    cases, base, trial, rows, ticks, budget, conflicts = grid
    for key in (ROOM, QUERY, NEG):
        native._publish(base[key], native.fake._clip())
    ticks[QUERY] = budget[QUERY] = budget[BARE] = None
    trial[QUERY] = deepcopy(base[QUERY])
    rows[QUERY] = _stop(stages.IDLE)
    conflicts[NEG] = ["baseline_repeat", "stages"]
    conflicts[VAR] = ["diagnostic_repeat", "stages", "forward", "inverse"]
    rows[VAR]["probe"].update(revocation="bank", revoked_at=91)
    saved = deepcopy(grid)
    result = study.report(*grid)
    assert grid == saved
    assert tuple(result) == study.scoring._GROUPS
    group = result["all"]
    assert (group["n"], group["discordant"]) == (7, 2)
    assert (group["absent_n"], group["absent_discordant"]) == (4, 1)
    assert (group["budget_n"], group["budget_discordant"]) == (5, 2)
    assert (group["absent_budget_n"], group["absent_budget_discordant"]) == (3, 1)
    assert group["conflicts"] == dict(
        baseline_repeat=1, diagnostic_repeat=1, stages=2, forward=1, inverse=1
    )
    panels = ("total", "absent", "budget", "absent_budget")
    assert [group[p]["n"] for p in panels] == [5, 3, 3, 2]
    assert group["total"]["terminal"] == {"received": 4, "unknown": 1}
    assert group["total"]["base"]["published"] == 2
    assert group["total"]["trial"]["published"] == 5
    assert group["total"]["stages"]["scheduled"] == 4
    assert group["total"]["revocation"] == {}
    assert result["requests"]["absent_n"] == result["f02"]["n"] == 2
    assert result["actions"]["n"] == result["off"]["n"] == 3
    assert result["controls"]["n"] == 3
    assert result["named_controls"]["n"] == 2
    assert result["unnamed"] == result["unaddressed"]
    assert result["unnamed"]["total"]["receipt"]["n"] == 1
    assert result["unnamed"]["budget"]["n"] == 0
    assert result["withdrawal"]["budget"]["n"] == 1
    assert result["prohibition"]["n"] == 1
    assert result["prohibition"]["total"] == result["deferred"]["total"]
    for g in result.values():
        assert g["n"] == g["discordant"] + g["total"]["n"]
        assert g["absent_n"] == g["absent_discordant"] + g["absent"]["n"]
        for subset in ("budget", "absent_budget"):
            assert g[subset + "_n"] == g[subset + "_discordant"] + g[subset]["n"]
        for panel in panels:
            c = g[panel]
            assert sum(c["terminal"].values()) == c["n"]
            assert sum(c["votes"].values()) == c["stages"]["opened"]
            assert c["receipt"]["n"] == c["receipt"]["first"] + c["receipt"]["later"]
    _check_counts(result)
    raw = json.dumps(result, ensure_ascii=False)
    assert not any(
        s in raw for s in (*cases, _clip()["shadow"], native.fake._clip()["shadow"])
    )


def test_a_native_crossing_and_ordinary_publication_cannot_credit_a_probe():
    grid = _grid(OFF)
    _, base, trial, rows, *_ = grid
    # The bank spent the opportunity before the scheduled and observed pulse.
    for e in (base[OFF], trial[OFF]):
        e["trace"][21][1] = e["secondary"] = native.fake.f32(0.7)
    native._publish(trial[OFF], native.fake._clip())
    rows[OFF] = _stop(dict(stages.IDLE, pulse=44, terminal="bank", terminal_at=22))
    panel = study.report(*grid)["f02"]["absent_budget"]
    assert (
        panel["base"]["secondary_crossed"] == panel["trial"]["secondary_crossed"] == 1
    )
    assert panel["base"]["primary_crossed"] == panel["base"]["published"] == 0
    assert panel["trial"]["published"] == panel["trial"]["detected"] == 1
    assert panel["stages"]["spent_before_pulse"] == panel["stages"]["pulse"] == 1
    assert panel["terminal"] == {"bank": 1}
    assert panel["receipt"]["n"] == panel["literal"]["published"] == 0


def test_only_the_receipted_ordinal_can_cover_the_annotation_or_match_literal():
    grid = _grid(OFF, VAR, ROOM, QUERY)
    cases, _, trial, rows, *_ = grid
    # Full text on a different publication is neither a receipt nor a match.
    other = dict(_clip(), start=F, end=65 * F)
    native._publish(trial[OFF], other, _clip())
    rows[OFF]["receipt"] = 2
    cases[OFF]["onset"] -= 1
    native._publish(
        trial[VAR], dict(other, start=25 * F), dict(_clip(), shadow="Nada.")
    )
    rows[VAR].update(literal=[1, 0, 1, 0], receipt=2)
    cases[ROOM]["end"] += 1
    rows[QUERY]["receipt"] = None
    result = study.report(*grid)
    total = result["all"]["total"]
    assert total["trial"]["published"] == 4
    assert total["trial"]["publications"] == 6
    assert total["trial"]["multiple"] == total["trial"]["full"] == 2
    assert total["literal"] == dict(checked=4, matched=3, published=4, both=3)
    assert total["receipt"] == dict(
        n=3,
        first=1,
        later=2,
        ordinals={"1": 1, "2": 2},
        full=1,
        literal=2,
        literal_full=0,
    )
    assert total["terminal"] == {"received": 3, "published_unconfirmed": 1}
    assert total["uncertain"] == 1
    assert result["f02"]["total"]["receipt"]["full"] == 1


def test_weak_votes_can_complete_and_later_revocation_does_not_rewrite_the_outcome():
    grid = _grid(OFF, VAR, ROOM, NEG, CANCEL, BARE, QUERY)
    _, _, trial, rows, *_ = grid
    rows[OFF]["probe"].update(
        preroll_votes=2, voice_ms=240, revocation="bank", revoked_at=89
    )
    for key in (VAR, ROOM, NEG, CANCEL, BARE, QUERY):
        trial[key]["clips"] = []
    rows[VAR] = _stop(stages.NO_SPEECH)
    rows[ROOM] = _stop(stages.UNPROVEN)
    rows[NEG] = _stop(stages.SUBMITTED, "queue_rejected")
    rows[CANCEL] = _stop(stages.ENQUEUED)
    rows[BARE] = _stop(stages.ENQUEUED, "permit_expired")
    rows[QUERY] = _stop(stages.ENQUEUED, "secondary_yield")
    rows[QUERY]["literal"] = [1, 1, 0, 0]
    for key in (VAR, ROOM):
        native._publish(trial[key])
    total = study.report(*grid)["all"]["total"]
    assert total["votes"] == {str(i): {2: 2, 3: 5}.get(i, 0) for i in range(1, 16)}
    assert total["stages"] == dict(
        scheduled=7,
        spent_before_pulse=0,
        pulse=7,
        armed=7,
        expired=7,
        onset_valid=7,
        onset_rejected=0,
        opened=7,
        votes_lt3=2,
        votes_lt3_complete=1,
        votes_lt3_received=1,
        complete=6,
        no_speech=1,
        tail_quiet=5,
        tail_unproven=1,
        submitted=5,
        enqueued=4,
    )
    assert total["terminal"] == dict(
        received=1,
        no_speech=1,
        tail_unproven=1,
        queue_rejected=1,
        handoff_unknown=1,
        permit_expired=1,
        secondary_yield=1,
    )
    assert total["uncertain"] == 1
    assert total["revocation"] == {"bank": 1}
    assert total["literal"] == dict(checked=2, matched=2, published=1, both=1)
    assert total["receipt"]["literal_full"] == 1


def test_spent_requires_an_earlier_stamp_not_merely_a_missing_pulse():
    grid = _grid(OFF, VAR, ROOM, NEG, CANCEL, BARE)
    _, _, trial, rows, *_ = grid
    for e in trial.values():
        native._publish(e)
    rows[OFF] = _stop(dict(stages.IDLE, pulse=44, terminal="bank", terminal_at=43))
    rows[VAR] = _stop(dict(stages.IDLE, pulse=44, terminal="bank", terminal_at=44))
    rows[ROOM] = _stop(dict(stages.IDLE, terminal="external_veto"))
    rows[NEG] = _stop(dict(stages.IDLE, terminal="missing_bank", terminal_at=43))
    rows[CANCEL] = _stop(
        dict(stages.EXPIRED, onset=False, terminal="onset_rejected", terminal_at=49)
    )
    rows[BARE] = _stop(stages.LISTENING)
    total = study.report(*grid)["all"]["total"]
    s = total["stages"]
    assert (s["scheduled"], s["pulse"], s["spent_before_pulse"]) == (6, 4, 2)
    assert (s["expired"], s["onset_valid"], s["onset_rejected"]) == (2, 1, 1)
    assert total["terminal"] == dict(
        bank=2, external_veto=1, missing_bank=1, onset_rejected=1, unknown=1
    )
    assert total["uncertain"] == 1


@pytest.mark.parametrize("index", range(6))
def test_canonical_join_requires_all_keys_in_order(index):
    grid = list(_grid(OFF, VAR))
    grid[index] = dict(reversed(grid[index].items()))
    with pytest.raises(Invalid, match="^hx922_inventory$"):
        study.report(*grid)
    grid[index].pop(OFF)
    with pytest.raises(Invalid, match="^hx922_inventory$"):
        study.report(*grid)


@pytest.mark.parametrize(
    "conflicts,reason",
    [
        ({OFF: []}, "hx922_conflict"),
        ({OFF: ["stages", "stages"]}, "hx922_conflict"),
        ({OFF: ["invented"]}, "hx922_conflict"),
        ({OFF: [False]}, "hx922_conflict"),
        ({OFF: ("forward",)}, "hx922_conflict"),
        ({VAR: ["forward"], OFF: ["inverse"]}, "hx922_inventory"),
        ({ROOM: ["inverse"]}, "hx922_inventory"),
    ],
)
def test_conflicts_are_sparse_closed_and_ordered(conflicts, reason):
    grid = _grid(OFF, VAR)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        study.report(*grid[:-1], conflicts)


@pytest.mark.parametrize(
    "index,change,reason",
    [
        (1, dict(id=VAR), "hx922_identity"),
        (2, dict(sha256="b" * 64), "bad_capture"),
        (3, dict(receipt=True), "hx908_fields"),
        (3, dict(receipt=2), "hx908_fields"),
        (3, dict(handoff="invented"), "hx908_literal"),
        (3, dict(literal=[1, 0, 1, 0]), "hx908_clip"),
        (4, 43, "hx902_pulse"),
        (4, True, "hx902_tick"),
        (5, 44.0, "hx922_budget"),
        (5, 43, "hx922_budget"),
    ],
)
def test_conflict_cannot_mask_a_broken_input(index, change, reason):
    grid = _grid(OFF, VAR)
    if index == 4:
        grid[5][OFF] = None
    if type(change) is dict:
        grid[index][OFF].update(change)
    else:
        grid[index][OFF] = change
    grid[6][OFF] = ["diagnostic_repeat"]
    with pytest.raises(Invalid, match=f"^{reason}$"):
        study.report(*grid)

"""HF359. Synthetic idle powers only. The WE3 timer is the single-hit oracle."""

from copy import deepcopy
from dataclasses import replace

import pytest

from deferred_crossing import inspect
from experiment import Invalid
from test_wake_onset_gate import below, event, f32, tick
import wake_onset_gate as gate


def _scene(*highs, n=37):
    # At 33 the isolated vote still sits at the left edge. By 36 it is gone.
    ticks = [tick()] * n
    ticks[9] = tick(vad=0.35)
    ticks[18:33] = [tick(800, 0.8)] * 15
    for i in highs:
        ticks[i] = replace(ticks[i], bank=f32(0.55))
    return [replace(t, probe=None) for t in ticks]


def _only(ticks, cross):
    masked = [t if i == cross else replace(t, bank=0.0) for i, t in enumerate(ticks)]
    (candidate,) = gate.describe(masked, event(masked))["candidates"]
    return candidate


def _counts(**values):
    return (
        dict(
            absorbed=0,
            rejected_host=0,
            no_prior_vad=0,
            not_later=0,
            truncated=0,
            rejected=0,
            valid=0,
            overlap=0,
            dispatch_veto=0,
            isolated=0,
        )
        | values
    )


def test_expiry_crossing_30_33_36_is_a_geometry_only_comparison():
    ticks = _scene(30, 33)
    e = event(ticks)
    before = deepcopy((ticks, e))
    source, alternative = (_only(ticks, i) for i in (30, 33))
    assert source["fire"] == 33 and source["at_fire"]["reject"] == ["short_lead"]
    assert alternative["at_cross"] == source["at_fire"]
    assert alternative["fire"] == 36 and alternative["at_fire"]["ok"]
    assert inspect(ticks, e) == dict(
        bank_crossings=2,
        candidates=1,
        onset_rejected=1,
        acoustic_pass=0,
        at_fire=_counts(absorbed=1, rejected_host=1, valid=1, isolated=1),
        during_wait=_counts(),
    )
    assert (ticks, e) == before


def test_without_isolated_vote_original_dispatches_and_no_failure_is_assumed():
    ticks = _scene(30, 33, 36)
    ticks[9] = tick(vad=below(0.35))
    assert _only(ticks, 30)["fire"] == 36
    result = inspect(ticks, event(ticks))
    assert result["onset_rejected"] == 0 and result["acoustic_pass"] == 1
    assert result["at_fire"] == result["during_wait"] == _counts(absorbed=1)


def test_multiple_absorbed_scores_share_a_later_due_without_becoming_a_new_wait():
    ticks = [tick()] * 40
    ticks[6] = ticks[21] = tick(800, 0.35)
    ticks[30:34] = [tick(bank=0.55)] * 4
    ticks[34:38] = [tick(800, 0.8)] * 4
    assert [_only(ticks, i)["fire"] for i in range(30, 34)] == [33, 39, 39, 39]
    result = inspect(ticks, event(ticks))
    assert result["candidates"] == 1 and result["bank_crossings"] == 4
    for key, n in (("during_wait", 2), ("at_fire", 1)):
        assert result[key] == _counts(absorbed=n, rejected_host=n, valid=n, isolated=n)


def test_expired_voice_and_current_frame_cannot_arm_a_timer():
    ticks = [tick()] * 34
    ticks[6] = tick(500, 0.35)
    ticks[30] = tick(bank=0.55)
    ticks[33] = tick(500, 0.9, 0.9)
    assert _only(ticks, 33)["status"] == "no_prior_vad"
    no_wait = [tick(bank=0.55)] * 8
    original = inspect(no_wait, event(no_wait))
    assert original["candidates"] == original["bank_crossings"] == 8
    assert original["at_fire"] == original["during_wait"] == _counts()
    assert inspect(ticks, event(ticks))["at_fire"] == _counts(
        absorbed=1, rejected_host=1, no_prior_vad=1
    )


def test_unfinished_host_vs_unfinished_alternative_and_due_sample_boundary():
    ticks = _scene(30, 31, 33)
    early = inspect(ticks[:33], event(ticks[:33]))
    assert early["during_wait"] == _counts(absorbed=1)
    assert early["at_fire"] == _counts()
    for length in (34, 35, 36):
        result = inspect(ticks[:length], event(ticks[:length]))
        assert result["at_fire"] == _counts(absorbed=1, rejected_host=1, truncated=1)
        assert result["during_wait"]["valid"] == int(length > 34)
    assert inspect(ticks, event(ticks))["at_fire"]["isolated"] == 1


@pytest.mark.parametrize(
    "following,n,overlap,veto",
    [(34, 37, 1, 0), (36, 37, 1, 0), (37, 38, 0, 0), (34, 38, 1, 1)],
)
def test_later_original_timer_and_whole_wave_dispatch_are_independent(
    following, n, overlap, veto
):
    ticks = _scene(30, 33, following, n=n)
    result = inspect(ticks, event(ticks))
    assert result["acoustic_pass"] == veto
    assert result["at_fire"] == _counts(
        absorbed=1,
        rejected_host=1,
        valid=1,
        overlap=overlap,
        dispatch_veto=veto,
        isolated=int(not (overlap or veto)),
    )


@pytest.mark.parametrize("prior", [True, False])
def test_nonoverlapping_original_pass_anywhere_still_excludes_isolated(prior):
    failure, success = _scene(30, 33), _scene(30)
    success[9] = tick()
    ticks = success + failure if prior else failure + success
    assert inspect(ticks, event(ticks))["at_fire"] == _counts(
        absorbed=1, rejected_host=1, valid=1, dispatch_veto=1
    )


@pytest.mark.parametrize("update", [False, True])
def test_thirteenth_ambient_level_before_alternative_due_changes_its_veto(update):
    ticks = _scene(30, 33)
    ticks[:9] = [tick(128)] * 9
    for i in (10, 11, 14):
        ticks[i] = tick(128)
    for i in (12, 13, 15, 16, 17, 33, 34):
        ticks[i] = replace(ticks[i], vad=f32(0.2))
    for i in range(18, 33):
        ticks[i] = tick(300, 0.35, ticks[i].bank)
    ticks[35] = tick(128, below(0.2) if update else 0.2)
    ticks[36] = tick(128)
    alternative = _only(ticks, 33)
    assert alternative["at_cross"]["floor"] == f32(0.002)
    assert alternative["at_fire"]["floor"] == (128 / 32768 if update else f32(0.002))
    assert alternative["at_fire"]["reject"] == (["no_strong_pair"] if update else [])
    assert inspect(ticks, event(ticks))["at_fire"] == _counts(
        absorbed=1,
        rejected_host=1,
        rejected=int(update),
        valid=int(not update),
        isolated=int(not update),
    )


def test_earlier_crossing_with_same_due_is_not_a_new_opportunity():
    ticks = [tick()] * 40
    ticks[17] = tick(800, 0.35)
    ticks[30:33] = [tick(bank=0.55)] * 3
    assert [_only(ticks, i)["fire"] for i in range(30, 33)] == [35, 35, 35]
    result = inspect(ticks, event(ticks))
    assert result["during_wait"] == _counts(absorbed=2, rejected_host=2, not_later=2)
    assert result["at_fire"] == _counts()


def test_all_retained_ages_match_original_windows_when_only_host_score_is_removed(
    monkeypatch,
):
    # The oldest vote arms 30 and expires just before 31. Different later
    # votes force all delays at 31. Start after more than 125 idle observations
    # to compare both the rolling floor and exact age, not just the verdict.
    observed = {}
    window = gate._window

    def record(ticks, i, noise, last):
        observed[i] = window(ticks, i, noise, last)
        return observed[i]

    monkeypatch.setattr(gate, "_window", record)
    history = [tick(2)] * 100 + [tick(70 + i % 40) for i in range(106)]
    offset = len(history)
    for age in range(1, 25):
        ticks = [tick()] * 42
        ticks[6] = ticks[31 - age] = tick(700, 0.35)
        ticks[33:41] = [tick(700, 0.35)] * 8
        for i in (30, 31):
            ticks[i] = replace(ticks[i], bank=f32(0.55))
        ticks = history + ticks
        alternative = _only(ticks, offset + 31)
        observed.clear()
        result = inspect(ticks, event(ticks))
        assert observed[offset + 31] == alternative["at_cross"]
        assert observed[alternative["fire"]] == alternative["at_fire"]
        ok = alternative["at_fire"]["ok"]
        assert result["during_wait"] == _counts(
            absorbed=1,
            rejected_host=1,
            valid=int(ok),
            isolated=int(ok),
            rejected=int(not ok),
        )


@pytest.mark.parametrize(
    "key", ["guard", "detected", "selected", "dropped", "incomplete", "no_speech"]
)
def test_rejects_non_idle_event(key):
    ticks = _scene(30, 33)
    with pytest.raises(Invalid, match="^we3_idle$"):
        inspect(ticks, event(ticks) | {key: 1})


def test_rejects_delivery_primary_and_unbound_or_invalid_evidence():
    ticks = _scene(30, 33)
    e = event(ticks)
    with pytest.raises(Invalid, match="^we3_event$"):
        inspect(ticks, e | {"clips": [{}]})
    with pytest.raises(Invalid, match="^we3_no_bank$"):
        inspect([tick(bank=below(0.55))], event([tick(bank=below(0.55))]))
    with pytest.raises(Invalid, match="^we3_trace$"):
        inspect(ticks, event(_scene(30, 32)))
    with pytest.raises(Invalid, match="^we3_signal$"):
        inspect([*ticks[:-1], replace(ticks[-1], energy=-1)], e)
    crossed = ticks + [tick(primary=0.4)]
    with pytest.raises(Invalid, match="^we3_primary$"):
        inspect(crossed, event(crossed))

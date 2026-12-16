"""Synthetic paired outcomes exercise the registered head and control vetoes."""

import copy

import experiment as exp
import mic_levels_score as score
import mic_levels_signal as audio
import pytest
import wake_signal as wake


def sample(group, change=None):
    views = {}
    for name in audio.VIEWS:
        heads = {h: dict(peak=0.0, frame=1, crossed=False) for h in wake.GATES}
        if name == change:
            heads["primary"] = dict(peak=1.0, frame=wake.FRAMES + 1, crossed=True)
        views[name] = dict(ms=1, saturated=0, over_range=0, near_full=0, heads=heads)
    return dict(
        group=group,
        views=views,
        mixing=dict(
            end_outside=False, levels={m: dict(exceeded=False) for m in audio.LEVELS}
        ),
    )


def test_paired_counts_do_not_net_out_control_exposures_or_tail_peaks():
    a = sample("request", "A+6")
    b = sample("request", "A0")
    b["mixing"]["end_outside"] = True
    summary = score.report([a, b])["groups"]["request"]
    assert summary["end_outside"] == 1 and len(summary["pairs"]) == 17
    assert summary["views"]["A+6"]["primary"]["tail_above"] == 1
    delta = summary["pairs"]["A0_to_A+6"]["primary"]
    assert delta["gained"] == delta["lost"] == 1 and delta["net"] == 0
    assert delta["gained_with_tail_peak"] == delta["lost_with_tail_peak"] == 1
    assert delta["shifted"] == 2
    assert summary["pairs"]["A0_to_B0"]["primary"]["lost"] == 1
    assert summary["pairs"]["original_to_A0"]["primary"]["gained"] == 1


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "lost",
        "addressed",
        "unaddressed",
        "saturation",
        "no_holdout",
        "net_saturation",
    ],
)
def test_all_banks_mixtures_and_negative_groups_must_be_harmless(failure):
    rows = {
        "tune": [sample("request", "A+6")],
        "guard": [sample("unaddressed")],
        "holdout": [sample("request", "C+6")],
    }
    if failure == "lost":
        rows["holdout"].append(sample("request", "B0"))
    elif failure == "addressed":
        rows["guard"].append(sample("addressed_control", "C+6"))
    elif failure == "unaddressed":
        rows["tune"].append(sample("unaddressed", "B+6"))
    elif failure in ("saturation", "net_saturation"):
        rows["guard"][0]["views"]["B+6"]["saturated"] = 1
        if failure == "net_saturation":
            rows["guard"].append(sample("addressed_control"))
            rows["guard"][-1]["views"]["B0"]["saturated"] = 2
    elif failure == "no_holdout":
        rows["holdout"] = [sample("request", "C-6")]
    reports = {k: score.report(v) for k, v in rows.items()}
    criteria = score.criterion(reports)
    assert criteria["primary"]["+6"]["additional_lab_test_only"] is (failure is None)
    assert not criteria["probe"]["+6"]["additional_lab_test_only"]
    assert not criteria["primary"]["-6"]["additional_lab_test_only"]
    with pytest.raises(exp.Invalid):
        score.decision({"tune": copy.deepcopy(reports["tune"])}, "primary", 6)

"""FA1 with synthetic digests and log scores, no models, PCM or filesystem."""

import hashlib
import json
import math
from dataclasses import replace

import pytest

import forced_score as lab
import off_contrast_bank as bank
from experiment import Invalid


def _logs(ratio, index=0):
    values = [-10000.0] * 20
    values[index], values[3] = 0.0, -math.log(ratio)
    return values


def _read(hit):
    return {
        "named": True,
        "exact": False,
        "form": "apaga" if hit else "other",
        "no": False,
        "missing_off_form": not hit,
        "polarity": "off" if hit else "none",
        "starts_off": hit,
    }


def _inputs():
    waves, baseline, rows = {}, [], []
    for case in bank.grid():
        twin = case.group == "removed_quote"
        source = replace(case, target=True).key if twin else case.key
        waves[case.key] = hashlib.sha256(source.encode()).hexdigest()
        identity = {"id": case.key, "wave": waves[case.key]}
        ipa = dict.fromkeys(lab.IPA_KEYS, 0.0)
        ipa.update(named=False, previous=False)
        baseline.append({**identity, "ipa": ipa, "turbo": _read(False)})
        rows.append(
            {**identity, "logp": _logs(2000 if case.target and not twin else 1)}
        )
    return waves, baseline, rows


def _set_wave(data, index, value):
    waves, baseline, rows = data
    waves[rows[index]["id"]] = baseline[index]["wave"] = rows[index]["wave"] = value


@pytest.mark.parametrize("index", range(3))
def test_thresholds_and_closed_class_mass(index):
    scores = _logs(10, index)
    high = lab._signal(scores, True)
    assert high.margin == math.log(10)
    assert high.mass == pytest.approx(10 / 11)
    assert high.decisions(None) == {"turbo": True, "margin": True, "veto": True}
    assert not lab._signal(scores, False).decisions(None)["veto"]
    scores[19] = scores[3]
    diffuse = lab._signal(scores, True)
    assert diffuse.mass == pytest.approx(10 / 12)
    assert diffuse.passes(10) and not diffuse.decisions(None)["veto"]
    scores[19] = math.nextafter(scores[3], 0.0)
    assert not lab._signal(scores, True).passes(10)


def test_ties_and_tiny_masses():
    for competitor in (1, 2, 3, 19):
        values = _logs(3000)
        values[competitor] = values[0]
        assert not lab._signal(values, True).passes(2)
    values = [-10000.0] * 20
    equal = lab._signal(values, False)
    assert not equal.unique and equal.mass == pytest.approx(3 / 20)
    values[2] = -9990.0
    assert lab._signal(values, True).decisions(1000)["fit_margin"]
    values[18] = 0.0
    assert not lab._signal(values, True).passes(2)


def test_full_grid_separation_and_repeatability():
    data = _inputs()
    before = json.dumps(data, sort_keys=True)
    result = lab.score(*data)
    assert result["synthetic_only"] and not result["production_authorized_by_report"]
    assert json.loads(json.dumps(result, allow_nan=False)) == lab.score(*data)
    assert json.dumps(data, sort_keys=True) == before
    assert len(result["pairs"]) == 480
    assert result["calibration"]["selected_ratio"] == 1000
    assert result["checks"]["margin"]["consider_another_test"]
    for split, voices in (("fit", 3), ("validation", 2)):
        groups = result["reports"][split]
        n = 4 * voices
        assert groups["all"]["pairs"] == 24 * n
        assert groups["all"]["counted_targets"] == 23 * n
        assert groups["primary"]["pairs"] == 17 * n
        assert groups["infinitive"]["pairs"] == groups["form/apagar"]["pairs"] == 6 * n
        assert groups["removed_quote"]["counted_targets"] == 0
        assert groups["removed_quote"]["pairs"] == n
        assert groups["shared_complement"]["pairs"] == n
        assert groups["primary/changed_complement"]["pairs"] == 16 * n
        assert groups["complement/la luz"]["pairs"] == n
        assert groups["profile/pause"]["pairs"] == 24 * voices
        assert groups["form/apagá"]["pairs"] == 6 * n
        assert groups["voice/0"]["pairs"] == 96
        assert groups["primary/voice/0"]["pairs"] == 68
        assert groups["primary/profile/pause"]["pairs"] == 17 * voices
        assert groups["primary/form/apagame"]["pairs"] == 5 * n
        assert groups["primary"]["changes"]["margin"]["target_gained"] == 17 * n
        assert groups["all"]["methods"]["veto"]["targets"] == 0
        for group, *_ in bank.PAIRS:
            assert groups["contrast/" + group]["pairs"] == n


def test_strict_no_compensation_and_control_cells():
    waves, baseline, rows = _inputs()
    # Four consecutive pairs. New crossing with and without detection of the
    # target, lost target, and removal of a previous crossing.
    rows[1]["logp"] = rows[3]["logp"] = _logs(2000)
    rows[2]["logp"] = rows[4]["logp"] = _logs(1)
    baseline[4]["turbo"] = baseline[7]["turbo"] = _read(True)
    result = lab.score(waves, baseline, rows)
    group = result["reports"]["fit"]["contrast/paga_voseo"]
    assert group["methods"]["margin"] == {
        "both": 1,
        "control_only": 1,
        "target_only": 9,
        "neither": 1,
        "targets": 10,
        "controls": 2,
    }
    assert group["changes"]["margin"] == {
        "target_gained": 10,
        "target_lost": 1,
        "contrast_added": 2,
        "contrast_removed": 1,
    }
    assert result["pairs"][rows[0]["id"]]["control_id"] == rows[1]["id"]
    assert result["pairs"][rows[0]["id"]]["changes"]["margin"] == [
        "target_gained",
        "contrast_added",
    ]
    check = result["checks"]["margin"]
    assert not check["relative_both"]
    assert set(check["fit"]["blocks"]) == {
        "target_lost",
        "contrast_added",
        "residual_controls",
    }
    assert result["calibration"]["selected_ratio"] is None
    assert "fit_margin" not in result["checks"]
    assert "fit_margin" not in result["reports"]["validation"]["all"]["methods"]


def test_infinitive_target_loss_blocks_selection_despite_primary_improvement():
    data = _inputs()
    i = next(i for i, c in enumerate(bank.grid()) if c.target and c.form == "apagar")
    data[1][i]["turbo"] = _read(True)
    data[2][i]["logp"] = _logs(1)
    result = lab.score(*data)
    groups = result["reports"]["fit"]
    assert groups["infinitive"]["changes"]["margin"]["target_lost"] == 1
    assert groups["primary"]["changes"]["margin"]["target_lost"] == 0
    assert result["checks"]["margin"]["fit"]["blocks"] == ["target_lost"]
    assert result["calibration"]["selected_ratio"] is None


def test_veto_can_improve_exclusivity_but_cannot_gain_targets():
    data = _inputs()
    for c, ref in zip(bank.grid(), data[1], strict=True):
        ref["turbo"] = _read(
            (c.target and c.group != "removed_quote") or c.group == "no_apagues"
        )
    result = lab.score(*data)
    check = result["checks"]["veto"]
    assert check["relative_both"] and not check["fit"]["sensitivity_gain"]
    assert result["calibration"]["selected_ratio"] is None
    group = result["reports"]["validation"]["contrast/no_apagues"]
    assert group["changes"]["veto"]["contrast_removed"] == 8
    assert group["changes"]["veto"]["target_gained"] == 0


def test_missing_context_never_scores_as_gain_but_blocks_if_crossed():
    data = _inputs()
    for c, row in zip(bank.grid(), data[2], strict=True):
        if c.group == "removed_quote":
            row["logp"] = _logs(10000)
    result = lab.score(*data)
    twins = result["reports"]["fit"]["removed_quote"]
    assert twins["methods"]["margin"]["both"] == 12
    assert twins["methods"]["margin"]["targets"] == 0
    assert twins["changes"]["margin"]["target_gained"] == 0
    assert twins["changes"]["margin"]["contrast_added"] == 12
    assert not result["checks"]["margin"]["relative_both"]
    for c, ref in zip(bank.grid(), data[1], strict=True):
        if c.group == "removed_quote":
            ref["turbo"] = _read(True)
    check = lab.score(*data)["checks"]["margin"]
    assert check["relative_both"] and not check["consider_another_test"]
    assert check["validation"]["blocks"] == ["residual_controls"]


def test_calibration_fit_only_and_strict_rank():
    data = _inputs()
    data[2][0]["logp"] = _logs(200)
    data[2][1]["logp"] = _logs(4)
    a = lab.score(*data)
    assert a["calibration"]["selected_ratio"] == 100
    trials = a["calibration"]["trials"]
    assert [trial["ratio"] for trial in trials] == [2, 10, 100, 1000]
    assert trials[0]["blocks"] == ["contrast_added"]
    assert a["checks"]["fit_margin"]["relative_both"]
    for row in data[2][576:]:
        row["logp"] = _logs(1)
    b = lab.score(*data)
    assert a["calibration"] == b["calibration"]
    assert a["reports"]["fit"] == b["reports"]["fit"]
    assert not b["checks"]["fit_margin"]["relative_both"]


def test_shared_complement_alone_is_insufficient():
    data = _inputs()
    for c, row in zip(bank.grid(), data[2], strict=True):
        if c.group != "paga_voseo":
            row["logp"] = _logs(1)
    check = lab.score(*data)["checks"]["margin"]
    assert check["relative_both"] and not check["consider_another_test"]
    assert check["fit"]["blocks"] == ["no_changed_complement_improvement"]


@pytest.mark.parametrize(
    "value",
    [False, 0, -1, None, "0", float("nan"), -math.inf, math.inf, 0.001, -10000.1],
)
def test_invalid_numbers(value):
    data = _inputs()
    data[2][-1]["logp"][19] = value
    with pytest.raises(Invalid, match="invalid_prefix_scores"):
        lab.score(*data)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "extra",
        "reorder",
        "duplicate",
        "reference",
        "waves",
        "mismatch",
        "malformed",
        "extra_key",
        "short",
        "long",
        "tuple",
        "ipa_keys",
        "ipa_nan",
        "ipa_mass",
        "empty_turbo",
        "turbo_bool",
        "turbo_start",
        "turbo_form",
        "twin",
        "twin_logp",
        "twin_zero",
        "twin_ipa",
        "twin_turbo",
        "within",
        "across",
    ],
)
def test_reject_bad_inputs(fault):
    data = _inputs()
    waves, baseline, rows = data
    twin = next(
        i
        for i, c in enumerate(bank.grid())
        if not c.target and c.group == "removed_quote"
    )
    if fault == "missing":
        rows.pop()
    elif fault == "extra":
        baseline.append(baseline[-1])
    elif fault == "reorder":
        rows[:2] = rows[1::-1]
        baseline[:2] = baseline[1::-1]
    elif fault == "duplicate":
        rows[0] = rows[1]
    elif fault == "reference":
        baseline[0] = baseline[1]
    elif fault == "waves":
        waves["unknown"] = waves.pop(rows[0]["id"])
    elif fault == "mismatch":
        rows[0]["wave"] = rows[1]["wave"]
    elif fault == "malformed":
        _set_wave(data, 0, "z" * 64)
    elif fault == "extra_key":
        rows[0]["class"] = 0
    elif fault == "short":
        rows[0]["logp"].pop()
    elif fault == "long":
        rows[0]["logp"].append(0.0)
    elif fault == "tuple":
        rows[0]["logp"] = tuple(rows[0]["logp"])
    elif fault == "ipa_keys":
        baseline[0]["ipa"].pop("terminal")
    elif fault == "ipa_nan":
        baseline[0]["ipa"]["shared"] = math.nan
    elif fault == "ipa_mass":
        baseline[0]["ipa"].update(rival=0.8, negative=0.8)
    elif fault == "empty_turbo":
        baseline[0]["turbo"] = {}
    elif fault == "turbo_bool":
        baseline[0]["turbo"]["no"] = 0
    elif fault == "turbo_start":
        baseline[0]["turbo"]["starts_off"] = True
    elif fault == "turbo_form":
        baseline[0]["turbo"]["form"] = "unknown"
    elif fault == "twin":
        _set_wave(data, twin, "f" * 64)
    elif fault == "twin_logp":
        rows[twin]["logp"][19] = -9999.0
    elif fault == "twin_zero":
        rows[twin]["logp"][0] = -0.0
    elif fault == "twin_ipa":
        baseline[twin]["ipa"]["anchor"] = 0.1
    elif fault == "twin_turbo":
        baseline[twin]["turbo"]["exact"] = True
    elif fault == "within":
        _set_wave(data, 4, rows[0]["wave"])
    elif fault == "across":
        _set_wave(data, 576, rows[0]["wave"])
    else:
        pytest.fail("unknown fault")
    with pytest.raises(Invalid):
        lab.score(*data)

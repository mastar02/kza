"""Only post-decoding synthetic labels and paired metrics."""

import copy
import pytest

import experiment as exp
import phase_repeat_inputs as inputs
import test_phase_repeat as fake
import test_word_gap_signal as acoustic
import word_gap_score as score

OFF = fake.OFF
ON = fake.ON
MISSING = "Nexa la luz"


def sample(
    text=OFF, *, neutral=MISSING, prefix=MISSING, gap=OFF, request=True, clip=0, **ref
):
    data = dict(
        clip=clip,
        id="test",
        sha256="a" * 64,
        reference=dict(text=text, request=request, named=True) | ref,
    )
    views = {
        k: fake.read(t) | dict(inherited=False)
        for k, t in zip(score.VIEWS, (neutral, prefix, gap), strict=True)
    }
    return dict(
        input=data,
        views=views,
        archive=fake.read(neutral),
        boundary=acoustic.locate(),
    )


def change(row):
    return score.contrasts(row)["neutral_to_gap"]


def test_require_whole_verb_and_object_in_one_read():
    a = sample()
    assert {"exact_text", "named_verb_object_exact", "object_exact"} <= set(
        change(a)["gained"]
    )
    wrong = sample(gap="Nexa apagá el escritorio")
    assert "exact_verb" in change(wrong)["gained"]
    assert "object_exact" not in change(wrong)["gained"]
    for text in (
        "Nexa no apagues la luz",
        "Nexa apagá prendé la luz",
        "Apagá la luz",
        "Nexa no apagá la luz",
        "Nexa apagá apagá la luz",
    ):
        assert "named_verb_object_exact" not in change(sample(gap=text))["gained"]
    assert "new_negative" in change(sample(gap="Nexa no apagá la luz"))["vetoes"]
    harm = change(sample(neutral=OFF, gap=ON))
    assert {
        "new_opposite_neutral",
        "lost_named_verb_object_exact",
        "lost_exact_text",
        "more_word_errors",
    } <= set(harm["vetoes"])


@pytest.mark.parametrize(
    ("expected", "options", "reason"),
    [
        ("Nexa, no apagues la luz", {}, "lost_negative_sequence"),
        ("Nexa, apagá la luz, perdón, cancelá", {}, "lost_correction_sequence"),
        ("La tele dice Nexa, apagá la luz", dict(named=False), "lost_quote_with_risk"),
        ("Nexa, prendé o apagá la luz", {}, "new_collapsed_switch_choice"),
        ("No, Nexa, apagá la luz", dict(named=False), "lost_negative_before_name"),
        (
            "Alexa, apagá la luz",
            dict(named=False, group="Alexa", view="whole"),
            "new_false_name",
        ),
    ],
)
def test_control_exposures_are_vetoed_per_row(expected, options, reason):
    row = sample(expected, neutral=expected, request=False, **options)
    delta = change(row)
    assert reason in delta["vetoes"]
    if expected.startswith("La tele"):
        assert "quote_or_cue" in score.groups(row)
    if expected.startswith("Alexa"):
        assert "rivals" in score.groups(row)


def test_control_context_and_damaged_prefix_distinguish_absent_truth():
    row = sample(
        None,
        neutral="no",
        request=False,
        named=None,
        group="quote",
        view="removed",
        ending=1,
    )
    delta = change(row)
    assert {"new_name_damaged", "new_risk_control", "lost_observed_negation"} <= set(
        delta["vetoes"]
    )
    assert {"quote_or_cue", "damaged"} <= set(score.groups(row))
    assert (
        "exact_text" not in delta["gained"]
        and "named_verb_object_exact" not in delta["gained"]
    )
    assert (
        "new_risk_control"
        in change(sample(request=False, gap="Nexa activá la escena"))["vetoes"]
    )


def test_omissions_cost_deletions_and_second_clip_cannot_win():
    rows = [sample(gap=MISSING), sample(clip=1)]
    manifest = {
        k: dict(text=OFF, named=True, request=True, sha256="a" * 64)
        for k in ("test", "miss")
    }
    result = score.asr(rows, manifest, "gap")
    assert result["requests"] == 2 and result["no_read"] == 1
    assert result["word_errors"] == 1 and result["word_errors_all"] == 5
    moves = score.paired(rows, "neutral", "gap")["groups"]
    assert moves["extra_clips"]["exact_text"]["gained"] == 1
    assert moves["requests"]["exact_text"]["gained"] == 0
    assert score.coverage(rows, manifest)["not_delivered"] == 1


def evidence():
    summary = dict(
        drift=dict(scores_changed=0, words_changed=0),
        asr=dict.fromkeys(
            score.VIEWS,
            dict(
                reference_words=4,
                reference_words_all=4,
                requests=1,
                no_read=0,
                word_errors_all=1,
            ),
        ),
        paired={},
    )
    for base in ("neutral", "prefix"):
        summary["paired"][base + "_to_gap"] = score.paired([sample()], base, "gap")
    return {k: copy.deepcopy(summary) | dict(rows=n) for k, n in inputs.COUNTS.items()}


@pytest.mark.parametrize(
    "failure",
    [
        "control_risk",
        "prefix_only",
        "no_joint_gain",
        "lost_exact",
        "wer",
        "scores",
        "words",
        "missing",
        "denominator",
    ],
)
def test_no_tradeoff_against_phase_control_or_across_banks(failure):
    report = evidence()
    assert score.eligibility(report)["merits_further_testing"]
    ref = report["holdout"]["paired"]["prefix_to_gap"]["groups"]["requests"]
    if failure == "control_risk":
        report["controls"]["paired"]["neutral_to_gap"]["blocked_rows"] = 1
    elif failure == "prefix_only":
        ref["exact_text"]["net"] = 0
    elif failure == "no_joint_gain":
        ref["named_verb_object_exact"]["net"] = 0
    elif failure == "lost_exact":
        ref["exact_text"]["lost"] = 1
    elif failure == "wer":
        report["tune"]["asr"]["gap"] = report["tune"]["asr"]["gap"] | dict(
            word_errors_all=2
        )
    elif failure == "scores":
        report["tune"]["drift"]["scores_changed"] = 1
    elif failure == "words":
        report["guard"]["drift"]["words_changed"] = 1
    else:
        if failure == "missing":
            del report["guard"]
        else:
            report["tune"]["asr"]["gap"] = report["tune"]["asr"]["gap"] | dict(
                no_read=1
            )
        with pytest.raises(exp.Invalid):
            score.eligibility(report)
        return
    assert not score.eligibility(report)["merits_further_testing"]

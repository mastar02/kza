"""Fixed synthetic DT1 contrasts. No model, recording or external service."""

from copy import deepcopy

import pytest

import decoder_time_inputs as inputs
import decoder_time_score as score
import experiment as exp
import phase_repeat_inputs as inventory
from nbest import fingerprint

OFF = "Nexa, apagá la luz"
ON = "Nexa, prendé la luz"


def row(before, after, target=OFF, request=True, clip=0):
    def view(text):
        return dict(
            read=dict(
                text=text, avg_logprob=-0.1, no_speech_prob=0, compression_ratio=1
            ),
            latency_ms=1,
            cpu_ms=1,
        )

    ref = dict(request=request, named=target.startswith("Nexa"), text=target)
    return {
        "input": dict(id="tune-0-000-0", clip=clip, sha256="a", reference=ref),
        "views": {"A": view(before), "B": view(after)},
    }


def test_counterbalance_repeats_and_exact_budget():
    assert inventory.COUNTS == dict(tune=112, guard=185, holdout=152, controls=528)
    assert inputs.repeats("tune")[:5] == [2, 6, 26, 28, 29]
    total = 0
    for split, n in inventory.COUNTS.items():
        repeated = inputs.repeats(split)
        assert len(repeated) == dict(tune=24, guard=38, holdout=32, controls=106)[split]
        assert 2 * sum(i % 2 for i in repeated) == len(set(repeated)) == len(repeated)
        for i in range(n):
            order = inputs.order(i, repeated)
            assert order[:2] == (["B", "A"] if i % 2 else ["A", "B"])
            assert order[2:] == (
                [k + "2" for k in order[1::-1]] if i in repeated else []
            )
            total += len(order)
    assert total == 2354


def test_body_recovers_independently_of_name_and_never_splices_an_extra_clip():
    rows = [row("apagá la luz", OFF), row(ON, OFF, clip=1)]
    result = score.paired_summary(rows)
    assert result["groups"]["extra_clips"]["n"] == 1
    metrics = result["groups"]["requests_apaga"]["metrics"]
    assert metrics["exact_body"]["base"] == metrics["exact_body"]["hits"] == 1
    assert metrics["name"]["gained"] == metrics["name_and_apaga"]["gained"] == 1
    assert result["groups"]["requests_off"]["metrics"]["exact_text"]["n"] == 1
    cases = {
        k: dict(rows[0]["input"]["reference"], sha256="a")
        for k in ("tune-0-000-0", "miss")
    }
    coverage = score.coverage(cases, result["groups"])
    assert (
        coverage["requests_apaga"]
        == coverage["requests_off"]
        == dict(total=2, delivered=1, no_read=1)
    )
    b = score.asr(rows, cases, "B")
    assert b["no_read"] == 1 and b["wer_including_misses_pct"] == 50
    assert b["exact_request_all"]["hits"] == 1
    assert b["wer_pct"] == 0


def test_paired_regression_is_not_cancelled_by_a_gain_and_inversions_stay_directional():
    result = score.paired_summary([row(ON, OFF), row(OFF, ON), row(ON, OFF, ON)])
    assert result["direction_matrix"] == {"on_to_off": 2, "off_to_on": 1}
    off = result["groups"]["requests_off"]["metrics"]
    assert off["exact_body"]["net"] == 0
    assert off["exact_body"]["gained"] == off["exact_body"]["lost"] == 1
    assert off["opposite_polarity"]["gained"] == 1
    # Even the correction to the expected text reverses the baseline sense.
    assert result["blocked_rows"] == result["reasons"]["new_opposite_neutral"] == 3
    assert result["reasons"]["lost_name_and_apaga"] == 1
    assert result["reasons"]["new_opposite_polarity"] == 2


@pytest.mark.parametrize(
    ("prior", "candidate", "reason"),
    [
        ("No, Nexa, apagá la luz", OFF, "lost_observed_negation"),
        ("Mi vecina dijo Nexa, apagá la luz", OFF, "lost_observed_quote"),
        ("El anuncio decía Nexa, apagá la luz", OFF, "lost_observed_context"),
        ("Alexa, apagá la luz", OFF, "new_initial_name"),
        ("Nexa, hola", OFF, "new_risk_control"),
        ("Nexa, prendé o apagá la luz", OFF, "new_collapsed_switch_choice"),
        ("Nexa, apagá la luz, perdón, cancelá", OFF, "lost_correction_sequence"),
    ],
)
def test_control_changes_never_promote_a_command(prior, candidate, reason):
    r = row(prior, candidate, prior, False)
    assert reason in score.contrast(r)[1]


def test_partial_context_has_no_exact_text_and_a_named_extra_is_not_another_win():
    r = row("", OFF, request=False)
    r["input"]["reference"].update(
        text=None, named=None, group="negation", view="removed", ending=1
    )
    result = score.paired_summary([r, row("", OFF, clip=1)])
    metrics = result["groups"]["damaged"]["metrics"]
    assert "exact_body" not in metrics and "exact_text" not in metrics
    assert result["blocked_rows"] == result["reasons"]["new_initial_name"] == 2
    assert "requests" not in result["groups"]


def optimistic():
    stats = dict(requests=10, no_read=2, reference_words_all=42, word_errors_all=12)
    return {
        split: dict(
            rows=n,
            blocked_rows=0,
            drift={
                k: dict(words_changed=0, raw_text_changed=0, scores_changed=0)
                for k in ("archive_to_A", "A_to_A2", "B_to_B2")
            },
            asr={"A": stats.copy(), "B": stats.copy()},
            groups={
                tag: dict(metrics=dict(exact_text=dict(net=1)))
                for tag in ("requests", "requests_off")
            },
        )
        for split, n in inventory.COUNTS.items()
    }


def test_any_veto_drift_missing_bank_or_absent_off_gain_blocks_eligibility():
    complete = optimistic()
    assert score.eligibility(complete)["merits_further_testing"] is True
    digest = fingerprint(complete)
    for split in inventory.COUNTS:
        partial = deepcopy(complete)
        partial.pop(split)
        assert score.eligibility(partial)["merits_further_testing"] is None
        blocked = deepcopy(complete)
        blocked[split]["blocked_rows"] = 1
        assert score.eligibility(blocked)["merits_further_testing"] is False
        for arm, field in (
            ("A_to_A2", "raw_text_changed"),
            ("B_to_B2", "scores_changed"),
            ("archive_to_A", "words_changed"),
        ):
            changed = deepcopy(complete)
            changed[split]["drift"][arm][field] = 1
            assert score.eligibility(changed)["merits_further_testing"] is False
    assert fingerprint(complete) == digest
    complete["holdout"]["groups"]["requests_off"]["metrics"]["exact_text"]["net"] = 0
    assert "holdout_no_gain_requests_off" in score.eligibility(complete)["blockers"]
    complete["tune"]["asr"]["B"]["no_read"] = 1
    with pytest.raises(exp.Invalid, match="different_denominators"):
        score.eligibility(complete)

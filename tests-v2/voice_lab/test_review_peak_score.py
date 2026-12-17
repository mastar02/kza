"""Exercise RC1 projection, strict pairing, vetoes and replay using fake decodes."""

import math

import numpy as np
import pytest

import review_peak_inputs as inp
import review_peak_score as score
from experiment import Invalid
from test_review_peak import replace, synthetic


@pytest.fixture()
def trial():
    plan, cases, _, block = synthetic()
    return plan, cases, block


def row(trial, i, arm="peak", level="faint", run="forward"):
    return trial[2]["calls"][inp.SCHEDULE.index((run, i, level, arm))]


@pytest.mark.parametrize("mask", range(8))
def test_quality_codes_and_projection_precedence(mask):
    scores = [
        2.5 if mask & 4 else 2.4,
        -1.2 if mask & 2 else -1.1,
        0.8 if mask & 1 else 0.7,
    ]
    assert score.quality("á" * 2048, scores)[0] == (
        f"quality{mask}" if mask else "accepted"
    )
    assert score.quality("á" * 2049, scores)[0] == "quality8"
    assert score.quality(" \u2003\t\n", scores)[0] == "empty"


def test_round_inclusive_f32_before_comparing_thresholds():
    # Each f64 just outside the interval still rounds to the accepted boundary.
    assert score.quality("x", [2.4 + 1e-9, -1.1 - 1e-9, 0.7 + 1e-9])[0] == "accepted"
    assert score.quality("x", [0.1 - 1e-10, 0.0, 0.0])[0] == "accepted"
    higher = float(np.nextafter(np.float32(0.7), np.float32(1)))
    assert score.quality("x", [0.1, 0.0, higher])[0] == "quality1"
    assert score.quality("x", [0.09, 0.1, 0.0])[0] == "quality6"


@pytest.mark.parametrize(
    "value", [True, 0, None, math.inf, -math.inf, math.nan, 4e38, "0.5"]
)
def test_no_numeric_coercion_or_sanitization(value):
    with pytest.raises(Invalid):
        score.quality("", [1.0, value, 0.3])


def test_warmup_excluded_and_orders_separate(trial):
    result = score.summarize(*trial)
    assert result["measured"] == len(result["readings"]) == 128
    assert result["anchored_original"] == 32 and result["anchored_warmup"] == 1
    assert result["blocked_by"] == result["order_changes"] == []
    for run in inp.PASSES:
        for level in inp.LEVELS:
            pair = result["contrasts"][run][level]
            changes = pair["changes"]["requests"]
            assert changes["count"] == 8 and changes["quality1_before"] == 2
            assert changes["quality1_after"] == 0 and changes["recovered_exact"] == 2
            assert changes["recovered_exact_unchanged"] == 2
            assert pair["changes"]["controls"]["quality1_before"] == 0
            a, b = (pair["arms"][arm] for arm in inp.ARMS)
            assert (
                a["costs"]["count"] == 16
                and a["costs"]["wall_ns"]["maximum"] == 4_000_000_000
            )
            assert (
                a["requests"]["raw"]["exact_text"]
                == b["requests"]["projected"]["exact_text"]
                == 8
            )
            assert a["requests"]["projected"]["wer_pct"] == 25.0
            assert b["requests"]["projected"]["wer_pct"] == 0.0


def test_evaporating_quality1_is_not_a_success(trial):
    for run in inp.PASSES:
        replace(row(trial, 0, run=run), "", [0.0, 0.0, 1.0])
        replace(row(trial, 2, run=run), "otra", [1.0, -2.0, 0.1])
    result = score.summarize(*trial)
    diff = result["contrasts"]["forward"]["faint"]["changes"]["requests"]
    assert diff["quality1_before"] == 2 and diff["quality1_after"] == 0
    assert diff["from_quality1"]["empty"] == diff["from_quality1"]["quality2"] == 1
    assert diff["recovered_exact"] == 0 and "no_exact_recovery" in result["blocked_by"]
    assert "raw_more_word_errors" in result["blocked_by"]


def test_failure_to_reproduce_and_per_level_veto(trial):
    for i in (0, 2):
        old = row(trial, i, arm="neutral")
        replace(old, old["text"], [1.0, -0.5, 0.2])
    report = score.summarize(*trial)
    assert not report["contrasts"]["reverse"]["faint"]["blocked_by"]
    assert not report["contrasts"]["forward"]["original"]["blocked_by"]
    assert {
        "no_baseline_quality1",
        "no_quality1_decrease",
        "no_exact_recovery",
        "order_changed",
    } <= set(report["blocked_by"])


def test_no_offsetting_loss_even_when_net_recovery_is_positive(trial):
    for run in inp.PASSES:
        replace(row(trial, 4, run=run), "Nexa prendé la luz", [1.0, -0.5, 0.8])
        replace(row(trial, 1, run=run), "Nexa apagá la luz", [1.0, -0.5, 0.8])
    result = score.summarize(*trial)
    pair = result["contrasts"]["reverse"]["faint"]
    assert pair["changes"]["requests"]["quality1_after"] == 1
    assert pair["changes"]["requests"]["recovered_exact"] == 2
    assert {
        "raw_opposite",
        "raw_lost_same_direction",
        "raw_lost_named_direction",
        "projected_more_word_errors",
        "accepted_lost",
    } <= set(pair["pairs"][4]["blocked_by"])
    assert {"raw_negation_dropped", "raw_new_exposure"} <= set(
        pair["pairs"][1]["blocked_by"]
    )
    assert "projected_new_exposure" not in pair["pairs"][1]["blocked_by"]
    assert not result["order_changes"]


def test_normalized_and_literal_and_float_parity_are_separate(trial):
    first = row(trial, 2)
    replace(first, "nexa apaga la luz!", [1.0, -0.5, 0.2 + 1e-10])
    result = score.summarize(*trial)
    assert result["order_changes"] == [
        dict(index=2, level="faint", arm="peak", fields=["text_sha256", "f64_sha256"])
    ]
    pair = result["contrasts"]["forward"]["faint"]
    diff = pair["changes"]["requests"]
    assert diff["recovered_exact"] == 2 and diff["accepted_changed"] == 1
    assert diff["words_changed"] == 0 and result["blocked_by"] == ["order_changed"]


@pytest.mark.parametrize("pos", [0, 1, 128])
def test_anchor_on_both_original_passes_and_warmup(trial, pos):
    event = trial[2]["calls"][pos]
    replace(event, event["text"], [1.0, -0.5 + 1e-11, event["scores"][2]])
    with pytest.raises(Invalid, match="rc3_anchor"):
        score.summarize(*trial)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("index", False),
        ("wall_ns", True),
        ("prep_cpu_ns", -1),
        ("worker_ms", 4002),
        ("f32_sha256", "0" * 64),
        ("text_sha256", "0" * 64),
        ("pcm_sha256", "0" * 64),
        ("foo", 1),
        ("scores", [1.0, 0.0]),
        ("level", "unknown"),
    ],
)
def test_strict_ledger_rejects_wrong_fields_order_or_forged_identity(trial, field, bad):
    row(trial, 0)[field] = bad
    with pytest.raises(Invalid):
        score.summarize(*trial)


def test_pairing_and_thread_scans_are_mandatory(trial):
    block = trial[2]
    block["calls"][1], block["calls"][2] = block["calls"][2], block["calls"][1]
    with pytest.raises(Invalid, match="rc3_order"):
        score.summarize(*trial)
    block["calls"][1], block["calls"][2] = block["calls"][2], block["calls"][1]
    block["checked_threads"].pop()
    with pytest.raises(Invalid, match="rc3_threads"):
        score.summarize(*trial)
    block["calls"].pop()
    with pytest.raises(Invalid, match="rc3_ledger"):
        score.summarize(*trial)


def test_upper_rank_and_strict_cost_including_preparation(trial):
    assert score.dist(range(1, 17)) == dict(
        p50=8, p95=16, p99=16, maximum=16, total=136
    )
    for i in range(16):
        row(trial, i).update(prep_cpu_ns=1_200_000_000, prep_wall_ns=400_000_000)
    assert not score.summarize(*trial)["blocked_by"]
    row(trial, 0)["prep_cpu_ns"] += 1
    row(trial, 0)["prep_wall_ns"] += 1
    assert score.summarize(*trial)["blocked_by"] == ["cpu_total", "wall_p95"]
    row(trial, 1)["wall_ns"] = 17_600_000_000
    assert "peak_deadline" in score.summarize(*trial)["blocked_by"]

"""Textual recovery, verifier semantics and safety counterexamples."""

import large_pair_score as score
import phase_repeat_inputs as inventory
import pytest
import test_phase_repeat as fake

OFF, ON = fake.OFF, fake.ON
MISS = "Nexa la luz"


def sample(text=OFF, turbo=MISS, large=OFF, shadow=OFF, label="off", clip=0, **ref):
    data = dict(
        clip=clip,
        id="test",
        sha256="a" * 64,
        reference=dict(
            text=text, request=label != "none", named=True, leading_speech_cut=False
        )
        | ref,
    )
    row = dict(
        input=data,
        native=None if shadow is None else dict(kind=5, shadow=shadow, solo=True),
        expected=label,
        views={"turbo": fake.read(turbo), "large": fake.read(large)},
    )
    row["contrast"] = score.contrast(row)
    return row


def report(*rows, missed=False):
    manifest = {}
    for row in rows:
        item = row["input"]
        manifest[item["id"]] = dict(
            item["reference"], sha256=item["sha256"], expected=row["expected"]
        )
    if missed:
        manifest["missing"] = manifest["test"] | {"expected": "room_off"}
    return score.summarize(rows, manifest)


def test_off_recovery_is_complete_or_absent():
    paired = report(sample())
    first = paired["groups"]["requests"]
    assert first["recovered_exact_with_agreement"] == 1
    assert first["metrics"]["exact_text"]["union_ceiling"] == 1
    assert first["metrics"]["agrees_exact"]["gained"] == 1
    assert paired["groups"]["type_off_kind_5"] == first
    assert paired["blocked_rows"] == 0
    no_shadow = report(sample(shadow=""))
    off = no_shadow["groups"]["requests_off"]
    assert off["metrics"]["exact_text"]["gained"] == 1
    assert off["recovered_exact_with_agreement"] == 0
    assert off["metrics"]["shadow_present"]["hits"] == 0
    assert not sample(large="", shadow="")["contrast"]["flags"]["large"]["agrees"]


def test_missed_requests_are_deletions_and_extra_clips_never_count():
    paired = report(sample(large=MISS), sample(clip=1), missed=True)
    assert paired["groups"]["requests_off"]["recovered_exact_with_agreement"] == 0
    assert paired["groups"]["extra_clips"]["recovered_exact_with_agreement"] is None
    assert paired["asr"]["large"]["exact_request_all"]["hits"] == 0
    assert paired["asr"]["large"]["word_errors_all"] == 5
    assert paired["coverage"]["requests_off"] == dict(total=2, delivered=1, no_read=1)
    assert paired["coverage"]["type_room_off"]["no_read"] == 1
    assert paired["reasons"]["new_corroborated_exposure"] == 1


def test_percentage_spelling_is_not_a_new_exact_recovery():
    phrase = "Nexa, poné la luz al cuarenta por ciento"
    row = sample(phrase, "Nexa, poné la luz al 40%", phrase, phrase, label="forty")
    a = row["contrast"]["flags"]["turbo"]
    assert a["agrees_measure"] and not a["agrees"] and a["exact_text"]
    group = report(row)["groups"]["requests"]
    assert group["metrics"]["agrees_exact"]["gained"] == 1
    assert group["recovered_exact_with_agreement"] == 0


@pytest.mark.parametrize(
    ("hyp", "reason"),
    [
        (ON, "new_opposite_polarity"),
        ("Apagá la luz", "lost_name"),
        ("Nexa, apagá el escritorio", "lost_object_exact"),
        ("Nexa, no apagá la luz", "new_negative"),
        ("Nexa, prendé apagá la luz", "new_both_directions"),
    ],
)
def test_wrong_agreement_never_rescues_regression(hyp, reason):
    change = sample(turbo=OFF, large=hyp, shadow=hyp)["contrast"]
    assert {reason, "new_wrong_agreement"} <= set(change["vetoes"])
    assert (
        "lost_corroborated_exact" in sample(turbo=OFF, large=hyp)["contrast"]["vetoes"]
    )


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("No, Nexa, apagá la luz", "lost_observed_context"),
        ("La tele dice Nexa, apagá la luz", "lost_observed_quote"),
        ("Nexa, no apagues la luz", "lost_negative_sequence"),
        ("Nexa, apagá la luz, perdón, cancelá", "lost_correction_sequence"),
        ("Nexo, apagá la luz", "new_false_name"),
    ],
)
def test_unsafe_context_is_visible_even_with_match(text, reason):
    row = sample(text, text, label="none", named=text.startswith("Nexa"))
    assert {reason, "new_corroborated_exposure"} <= set(row["contrast"]["vetoes"])


def test_damaged_controls_never_claim_truth_or_shadow():
    row = sample(
        None,
        "Nexo",
        OFF,
        None,
        "none",
        named=None,
        group="Nexo",
        view="clipped_name",
        ending=1,
    )
    controls = score.summarize([row], None)
    assert not controls["shadow_measured"]
    assert controls["reasons"]["new_name_damaged"] == 1
    for key in ("group_Nexo", "rivals_clipped_name", "damaged", "nonrequests"):
        group = controls["groups"][key]
        assert {"exact_text", "agrees"}.isdisjoint(group["metrics"])
        assert group["recovered_exact_with_agreement"] is None


def test_separate_primary_and_corroboration_decisions(monkeypatch):
    monkeypatch.setattr(inventory, "COUNTS", dict.fromkeys(inventory.COUNTS, 1))
    results = {k: report(sample()) for k in inventory.COUNTS}
    assert score.eligibility(results)["corroborated_merits_further_testing"]
    results["tune"] = report(sample(shadow=""))
    decision = score.eligibility(results)
    assert decision["primary_merits_further_testing"]
    assert not decision["corroborated_merits_further_testing"]
    results["guard"] = report(sample(label="none"))
    assert not score.eligibility(results)["primary_merits_further_testing"]
    results["guard"] = report(sample())
    results["holdout"] = report(sample(large=MISS))
    assert not score.eligibility(results)["primary_merits_further_testing"]

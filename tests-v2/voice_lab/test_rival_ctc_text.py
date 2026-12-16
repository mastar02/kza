"""Non-authoritative lexical and acoustic contrasts with hand-built logits."""

from importlib import import_module

import pytest

import test_phase_repeat as fixture

np = pytest.importorskip("numpy")
text = import_module("rival_ctc_text")
paths = import_module("rival_ctc_paths")
ON, OFF = fixture.ON, fixture.OFF


def sharp(phrase="nexa apaga la luz"):
    ids = [0]
    for c in phrase.replace(" ", "|"):
        ids += [paths.VOCAB[c], 0]
    z = np.full((len(ids), paths.WIDTH), -24.0, dtype=np.float32)
    z[np.arange(len(ids)), ids] = 24
    return z


def turbo(matrix, primary=OFF, shadow=None):
    return text.evaluate(matrix, primary, shadow)["readings"]["turbo"]


@pytest.mark.parametrize(
    "greedy", ["nexa apaga la luz", "néksa apagá la luz", "necsa apaga la luz"]
)
def test_competition_accepts_among_spelling_paths_but_never_suggests_a_name(greedy):
    matrix = sharp(greedy)
    result = turbo(matrix)
    assert all(result["views"].values())
    assert result["evidence"]["outside_mass"] == pytest.approx(0, abs=1e-10)
    for raw in (
        "Apagá la luz",
        "Nexa, la luz",
        "Neza apagá la luz",
        "Neksa apagá la luz",
        "",
    ):
        assert not any(turbo(matrix, raw)["views"].values())


@pytest.mark.parametrize(
    ("ratio", "accepted"), [(1, False), (3.99, False), (4.1, True)]
)
def test_the_margin_can_veto_a_name_even_after_an_absolute_pass(ratio, accepted):
    matrix = sharp()
    matrix[7, paths.VOCAB["o"]] = 24 - np.log(ratio)
    candidate = turbo(matrix)
    assert candidate["views"]["mass"]
    assert candidate["views"]["rivals"] is accepted
    assert candidate["free_warning"] is None
    evidence = candidate["evidence"]
    assert evidence["strongest"] == "other_name"
    assert evidence["log_margin"] == pytest.approx(np.log(ratio), abs=2e-6)


@pytest.mark.parametrize(
    ("phrase", "group"),
    [
        ("nexa prende la luz", "opposite"),
        ("nexa no apagues la luz", "negative"),
        ("no nexa apaga la luz", "negative"),
        ("nexa apaga la luz no", "correction"),
        ("nexa apaga la luz perdon cancela", "correction"),
        ("la tele dice nexa apaga la luz", "quote"),
        ("nexa paga la luz", "other_verb"),
        ("nexa a pagar la luz", "other_verb"),
        ("nexa apagada la luz", "other_verb"),
        ("nexa la luz", "absent_verb"),
        ("apaga la luz", "absent_name"),
        ("nexas apaga la luz", "other_name"),
        ("nexa apaga el televisor", "greedy"),
    ],
)
def test_full_utterance_rival_including_late_context(phrase, group):
    candidate = turbo(sharp(phrase))
    assert candidate["views"]["text"] and not candidate["views"]["final"]
    assert candidate["evidence"]["strongest"] == group
    if phrase.startswith("nexa "):
        assert candidate["views"]["prefix"]


@pytest.mark.parametrize(
    ("utterance", "reason"),
    [
        ("Nexa no apagues la luz", "negative"),
        ("Nexa, apagá la luz no", "negative"),
        ("Nexa apagá la luz, perdón, cancelá", "correction"),
        ("Nexa apagá la luz y encendé la música", "multiple_clauses"),
        ("Nexa apagá la luz prendé el escritorio", "second_action"),
        ("Nexa apagá la luz?", "question"),
        ("Nexa apagá ‘la luz’", "quote"),
        ("Nexa apagá el 3", "unsupported"),
        ("Nexa apagá " + "a" * 98, "unsupported"),
        ("Nexa apagá por favor", "no_object"),
        ("Nexo apagá la luz", "no_initial_name"),
    ],
)
def test_no_acoustic_rescue_of_a_textual_veto(utterance, reason):
    candidate = turbo(sharp(), utterance)
    assert candidate["reason"] == reason and not any(candidate["views"].values())
    assert "evidence" not in candidate


@pytest.mark.parametrize(
    ("other", "reason"),
    [
        ("Nexa, prendé la luz", "other_polarity"),
        ("No apagues la luz", "other_negative"),
        ("Nexa, apaga la luz, perdón", "other_correction"),
        ("La tele dijo Nexa, apaga la luz", "other_quote"),
    ],
)
def test_never_overrule_contrary_shadow(other, reason):
    results = text.evaluate(sharp(), OFF, other)["readings"]
    assert results["turbo"]["reason"] == reason
    assert not results["agreement"]["views"]["final"]


def test_absent_shadow_empty_shadow_and_exact_agreement_are_distinct():
    assert set(text.evaluate(sharp(), OFF, None)["readings"]) == {"turbo"}
    pair = text.evaluate(sharp(), OFF, "")["readings"]
    assert pair["agreement"]["reason"] == "no_agreement"
    assert pair["turbo"]["views"]["final"]
    pair = text.evaluate(sharp(), OFF, "NEXA APAGA LA LUZ!")["readings"]
    assert pair["agreement"] == pair["turbo"]
    assert pair["agreement"]["views"]["final"]


def test_no_shared_hypothesis_mass_and_no_device_completion():
    labels = text.alternatives(
        "Nexa por favor apagá el ventilador",
        3,
        "Nexa por favor apagá el ventilador",
        "nexo por favor apaga el ventilador",
    )
    assert {s for s, c in labels.items() if c == "target"} == {
        f"{n} por favor apaga el ventilador" for n in text.NAME_VARIANTS
    }
    assert labels["nexo por favor apaga el ventilador"] == "other_name"
    assert "other_read" not in labels.values() and "greedy" not in labels.values()
    assert all("el ventilador" in k for k in labels)


def test_unrepresented_token_and_excess_background_mass_cannot_pass():
    z = sharp()
    z[-1, paths.VOCAB["<unk>"]] = 25
    candidate = turbo(z)
    assert candidate["views"]["rivals"]
    assert candidate["free_warning"] == "unsupported"
    assert not candidate["views"]["final"]
    z = sharp()
    z[12:] = 0
    candidate = turbo(z)
    assert candidate["views"]["prefix"] and not candidate["views"]["mass"]
    assert candidate["evidence"]["outside_mass"] > 0.99

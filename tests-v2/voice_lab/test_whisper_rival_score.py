"""Synthetic CTC paths, no household audio, inference weights or services."""

from dataclasses import replace
from importlib import import_module

import pytest

from experiment import Invalid
from hybrid_run import encode
from test_whisper_lateral_score import OFF, ON, PAY
import test_whisper_lateral_score as samples

np = pytest.importorskip("numpy")
sharp = import_module("test_rival_ctc_text").sharp
score = import_module("whisper_rival_score")
lateral_fixture = samples.fixture

READ = "Nexa, haga la luz"


def pick(first=READ, base=OFF, wla1=OFF, wla2=OFF, pcm=None):
    return score.choose(
        first, (base, True), (wla1, True), (wla2, True), sharp() if pcm is None else pcm
    )


def test_preserve_candidate_as_a_unit_and_report_every_stage():
    proposal = "¡NEXA, apagá la luz!"
    selected, stats = pick(wla2=proposal)
    assert selected == (proposal, proposal)
    assert stats["eligible"] == stats["anchored"] == 1
    assert all(stats["ctc_" + v] == 1 for v in score.rival.VIEWS)


def test_no_eligible_hypotheses_has_the_same_explicit_denominators():
    columns = {arm: {} for arm in score.ARMS}
    _, counts = score._project(None, {}, columns, [], True)
    expected = {"delivered", "finished", "eligible", "anchored"} | {
        "ctc_" + view for view in score.rival.VIEWS
    }
    for arm in score.ARMS:
        assert counts[arm] == dict.fromkeys(expected, 0)


@pytest.mark.parametrize("source", [0, 1, 2, 3])
@pytest.mark.parametrize(
    "bad",
    [
        "Nexa, no apagues la luz",
        "¿Nexa, apagá la luz?",
        "Nexa, apagá la luz, cancelá",
        'Dijo "Nexa, apagá la luz"',
        ON,
    ],
)
def test_neither_reader_may_drop_an_objection_or_flip_polarity(source, bad):
    inputs = [READ, OFF, OFF, OFF]
    inputs[source] = bad
    selected, stats = pick(*inputs)
    assert selected == (inputs[0], inputs[0])
    assert not stats["eligible"]


@pytest.mark.parametrize("i", range(3))
def test_incomplete_token_sequence_is_not_an_utterance(i):
    candidates = [(OFF, True)] * 3
    candidates[i] = (OFF, False)
    assert score.choose(READ, *candidates, sharp())[0] == (READ, READ)


@pytest.mark.parametrize(
    "word",
    [
        "nexa paga la luz",
        "nexa apaga la luz no",
        "alexa apaga la luz",
        "nexa prende la luz",
        "nexa apaga el escritorio",
        "apaga la luz",
    ],
)
def test_ctc_veto_for_acoustic_rivals_even_if_both_adapters_are_certain(word):
    selected, stats = pick(pcm=sharp(word))
    assert selected == (READ, READ)
    assert stats["eligible"] == 1 and not stats["ctc_final"]


@pytest.mark.parametrize(
    "first,base,wla1",
    [
        (PAY, OFF, OFF),
        (READ, PAY, OFF),
        ("Nexa, siga la luz", OFF, PAY),
        ("Alexa, haga la luz", OFF, OFF),
        ("Nexa, haga el escritorio", OFF, OFF),
        ("Nexa, haga la luz aquí", OFF, OFF),
        ("Haga la luz", OFF, OFF),
        ("Nexa, haga mi luz", OFF, OFF),
        ("Nexa, Nexa, la luz", OFF, OFF),
    ],
)
def test_anchor_keeps_payment_name_scope_and_object(first, base, wla1):
    selected, stats = pick(first, base, wla1)
    assert selected[1] == first
    assert not stats["anchored"]


def test_payment_only_possible_in_diagnostic_arm_and_always_vetoes_promotion():
    assert pick(first=PAY)[0] == (OFF, PAY)
    assert pick(first="")[0] == ("", "")


@pytest.fixture(scope="module")
def synthetic(lateral_fixture):
    bank, reads = lateral_fixture
    matrix = sharp()
    signal = np.zeros((len(matrix) - 1) * 320 + 400, dtype=np.float32)
    return (
        replace(bank, pcm=[signal] * len(bank.keys)),
        reads,
        [matrix] * len(bank.keys),
    )


def test_changes_on_controls_and_partial_intervals_are_counted_and_blocked(synthetic):
    bank, reads, matrices = synthetic
    before = encode(reads)
    report = score.summarize(bank, reads, bank.keys, matrices)
    assert encode(
        score.summarize(bank, reads, bank.keys, matrices, reverse=True)
    ) == encode(report)
    assert encode(reads) == before
    assert report["changes"]["contrast"]["observe"]["controls"]["changed"] == 1
    assert report["changes"]["anchor"]["observe"]["controls"]["changed"] == 0
    assert report["funnel"]["current"]["delivered"] == 7
    assert report["funnel"]["observe"]["delivered"] == 2
    assert "changed_control" in report["blocked_by"]["contrast"]
    assert "partial_changed" in report["blocked_by"]["contrast"]
    assert "changed_turbo_payment" in report["blocked_by"]["contrast"]
    assert "no_gain_complete_off_literal" in report["blocked_by"]["anchor"]


def test_malformed_slot_shape_or_logits_cannot_silently_skip_a_delivery(synthetic):
    bank, reads, matrices = synthetic
    for keys, values in (
        (bank.keys[::-1], matrices),
        (bank.keys, matrices[1:]),
        (bank.keys, [matrices[0][:-1], *matrices[1:]]),
        (bank.keys, [matrices[0].astype("float64"), *matrices[1:]]),
        (bank.keys, [np.full_like(matrices[0], np.nan), *matrices[1:]]),
    ):
        with pytest.raises(Invalid, match="wla5_score"):
            score.summarize(bank, reads, keys, values)

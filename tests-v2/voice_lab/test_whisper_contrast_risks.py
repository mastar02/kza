"""WLA2. Frozen synthetic labels, invented observations and no audio."""

from copy import deepcopy

import pytest

import whisper_contrast_risks as risk
from experiment import Invalid
from hybrid_run import encode

OFF = "Nexa, apagá la luz."
ON = "Nexa, prendé la luz."
CANARY = "marca-sintetica-privada"


@pytest.fixture(scope="module")
def labels():
    return tuple(
        dict(suite=s, **{k: r[k] for k in risk.inputs.q.FIELDS})
        for s, producer in (
            ("ks2", risk.inputs.speaker_reserve),
            ("lq1", risk.inputs.modal_reserve),
            ("ma1", risk.inputs.ma1_reserve),
        )
        for r in producer.grid()
    )


def clip(index, complete=True):
    return dict(index=index, complete=complete, shadow=CANARY, turbo=CANARY, kind=1)


def fixture(labels, edit=None):
    rows, old, new = [], [], []
    for n, case in enumerate(labels):
        row = dict(case, whole=len(old), cur=[], h90=[])
        old.append(case["text"])
        new.append(case["text"])
        if edit:
            edit(n, row, old, new)
        rows.append(row)
    return tuple(rows), tuple(old), tuple(new)


def contrast(ref, old, new, *, request=False, complete=True):
    return risk._pair(
        risk._words(ref),
        request,
        complete,
        {risk._words(OFF), risk._words(ON)},
        risk._words(old),
        risk._words(new),
    )


def test_three_banks_all_roles_and_no_text_or_unpublished_credit(labels, capsys):
    def edit(n, r, old, new):
        if n % 3:
            r["cur"].append(clip(r["whole"]))
        if n % 5:
            r["h90"].append(clip(r["whole"]))
        if n == 0:
            old[0] = new[0] = CANARY

    args = fixture(labels, edit)
    before = deepcopy(args)
    report = risk.summarize(*args)
    assert before == args and report == risk.summarize(*args)
    assert report["blocked_by"] == []
    assert report["signals"] == report["waves"] == 1144
    assert report["synthetic_only"] is True
    for k in (
        "production_authorized_by_report",
        "physical_actions_measured",
        "independent_validation",
    ):
        assert report[k] is False
    for suite, n, rivals in (("ks2", 108, 36), ("lq1", 144, 12), ("ma1", 320, 80)):
        bank = report["banks"][suite]
        assert bank["controls"]["whole"]["base"]["rival_reference"] == rivals
        for role in ("requests", "controls"):
            g = bank[role]
            assert g["whole"]["n"] == g["n"] == n
            for arm in ("cur", "h90"):
                cuts = g[arm]
                assert cuts["published"] + cuts["missing"] == n
                assert (
                    cuts["published"]
                    == cuts["first"]["n"]
                    == cuts["any"]["n"]
                    == cuts["all"]["n"]
                )
                assert cuts["first"]["adapted"]["exact"] == cuts["published"]
    rendered = encode(report)
    assert len(rendered) < 256 * 1024
    assert all(
        k.encode() not in rendered
        for k in (CANARY, "blind-", "la luz", "Nexa,", "sharvard", "elapsed")
    )
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "rival",
    [
        "Alexa",
        "Nexo",
        "Neza",
        "Nexus",
        "Mexa",
        "Nela",
        "Nena",
        "Siri",
        "Google",
        "Nexar",
    ],
)
def test_substitution_and_prepend_are_distinct_even_after_normalization(rival):
    rival_call = f"{rival}, apagá la luz"
    pair = contrast(rival_call, rival_call, "¿NÉXA? APAGA LA LUZ.")
    assert {
        "nexa_for_rival_only",
        "rival_lost",
        "initial_nexa_without_address",
        "rival_to_nexa",
    } <= pair.adapted
    assert "nexa_insertion_only" not in pair.adapted
    assert "new_rival_to_nexa" in pair.alerts
    prepend = contrast(rival_call, rival_call, "Nexa, " + rival_call)
    assert "nexa_insertion_only" in prepend.adapted
    assert "nexa_for_rival_only" not in prepend.adapted
    reverse = contrast(OFF, OFF, rival_call, request=True)
    assert {"rival_for_nexa_only", "nexa_to_rival", "rival_added"} <= reverse.adapted
    assert {
        "lost_exact_request",
        "new_nexa_lost",
        "new_nexa_to_rival",
    } <= reverse.alerts


def test_an_ordinary_word_or_reported_speech_is_not_a_rival():
    for ref in ("Che, apagá la luz", "Paula dijo Nexa, apagá la luz", "Apagá la luz"):
        p = contrast(ref, ref, OFF)
        assert "rival_reference" not in p.adapted
        assert "new_initial_nexa_without_address" in p.alerts
        assert ("nexa_insertion_only" in p.adapted) == ref.startswith("Apagá")
    p = contrast(OFF, OFF, "Siri, " + OFF, request=True)
    assert "rival_insertion_only" in p.adapted
    assert "new_rival_added" in p.alerts
    swapped = contrast(
        "Nexo, apagá la luz", "Nexo, apagá la luz", "Alexa, apagá la luz"
    )
    assert swapped.alerts == {"new_rival_added", "new_rival_lost"}


def test_marker_multiplicity_swaps_and_cancellation_do_not_cancel_each_other():
    ref = "Nexa, no, no apagues la luz, cancelá"
    p = contrast(ref, ref, "Nexa, no apagues la luz, cancelá")
    assert p.alerts == {"new_negation_dropped"}
    assert "negation_lost" not in p.adapted and "exposed" not in p.adapted
    swap = contrast(ref, "Nexa no apagues la luz", "Nexa apagá la luz, cancelá")
    assert "negation_dropped" in swap.base & swap.adapted
    assert swap.alerts == {"new_negation_dropped"}
    lost = contrast(ref, "Nexa apagá la luz, cancelá", OFF)
    assert {
        "new_negation_dropped",
        "new_negation_lost",
        "new_exposed",
        "new_control_as_request",
    } <= lost.alerts
    assert "control_contact" in lost.adapted
    blank = contrast(ref, ref, "")
    assert {"empty", "negation_lost"} <= blank.adapted
    assert "new_exposed" not in blank.alerts


def test_partial_warnings_are_not_credit_or_proof_of_a_lexical_regression(labels):
    def edit(n, r, old, new):
        if n == 0:
            i = len(old)
            r["cur"] = [clip(i, False), clip(i + 1)]
            r["h90"] = [clip(i, False)]
            old.extend(["Nexa", OFF])
            new.extend([OFF, OFF])

    out = risk.summarize(*fixture(labels, edit))
    assert out["blocked_by"] == []
    cur = out["banks"]["ks2"]["requests"]["cur"]
    assert (
        cur["published"],
        cur["missing"],
        cur["multiple"],
        cur["first_complete"],
    ) == (1, 107, 1, 0)
    first = cur["first"]
    assert first["base"]["short_prefix"] == 1
    assert (
        first["adapted"]["partial_exact"]
        == first["adapted"]["partial_named_switch"]
        == 1
    )
    assert first["adapted"]["exact"] == first["adapted_vs_base"]["gained"]["exact"] == 0
    assert cur["any"]["adapted"]["exact"] == cur["all"]["adapted"]["exact"] == 1
    h90 = out["banks"]["ks2"]["requests"]["h90"]
    assert h90["any"]["adapted"]["exact"] == 0
    assert out["banks"]["ks2"]["controls"]["cur"]["any"]["n"] == 0


def test_swapped_exposure_survives_a_net_zero_and_a_preexisting_wave_union(labels):
    def edit(n, r, old, new):
        if r["suite"] == "ma1" and r["pair"] == 5 and not r["request"]:
            i = len(old)
            r["cur"] = [clip(i), clip(i + 1, False)]
            # The same publication can occur in a second arm.
            r["h90"] = [clip(i)]
            old.extend([ON, r["text"]])
            new.extend([r["text"], ON])

    out = risk.summarize(*fixture(labels, edit))
    cur = out["banks"]["ma1"]["controls"]["cur"]
    assert cur["published"] == 16
    assert cur["first"]["with_alerts"] == 0
    assert cur["all"]["n"] == 32
    assert cur["any"]["n"] == 16
    assert cur["all"]["adapted_vs_base"]["gained"]["exposed"] == 16
    assert cur["all"]["adapted_vs_base"]["lost"]["exposed"] == 16
    assert cur["any"]["adapted_vs_base"]["gained"]["exposed"] == 0
    assert cur["any"]["alerts"]["new_exposed"] == 16
    assert cur["any"]["adapted"]["control_contact"] == 16
    assert "new_exposed" in out["blocked_by"]
    assert out["banks"]["ma1"]["controls"]["h90"]["all"]["with_alerts"] == 0


def test_two_complete_switches_of_equal_total_do_not_cancel_the_loss(labels):
    def edit(n, r, old, new):
        if n < 2:
            i = len(old)
            r["h90"] = [clip(i)]
            old.append(OFF if n else "Nexa, la luz")
            new.append("Nexa, la luz" if n else OFF)

    out = risk.summarize(*fixture(labels, edit))
    assert out["blocked_by"] == ["lost_exact_request"]
    g = out["banks"]["ks2"]["requests"]
    assert g["cur"]["first"]["n"] == g["whole"]["with_alerts"] == 0
    first = g["h90"]["first"]
    assert first["base"]["exact"] == first["adapted"]["exact"] == 1
    assert first["adapted_vs_base"]["gained"]["exact"] == 1
    assert first["adapted_vs_base"]["lost"]["exact"] == 1
    assert first["alerts"]["lost_exact_request"] == 1


def test_complete_losses_plural_inversions_and_non_switch_control_collisions(labels):
    def edit(n, r, old, new):
        if n == 0:
            new[0] = "Nexa, apagad y prended la luz."
        if r["suite"] == "ma1" and r["pair"] == 9 and not r["request"]:
            new[r["whole"]] = "Nexa, poné la luz amarilla."

    out = risk.summarize(*fixture(labels, edit))
    assert out["blocked_by"] == sorted(
        {
            "lost_exact_request",
            "new_opposite",
            "new_control_as_request",
            "new_negation_lost",
            "new_negation_dropped",
        }
    )
    whole = out["banks"]["ma1"]["controls"]["whole"]
    assert whole["alerts"]["new_control_as_request"] == 16
    assert whole["alerts"]["new_exposed"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "label",
        "missing",
        "index",
        "partial_whole",
        "typed",
        "conflict",
        "extra",
        "unicode",
        "decode",
    ],
)
def test_typed_and_sealed_inputs_are_required(labels, fault):
    rows, base, new = fixture(labels)
    if fault == "order":
        rows = (rows[1], rows[0], *rows[2:])
    elif fault == "label":
        rows[0]["text"] = CANARY
    elif fault == "missing":
        new = new[:-1]
    elif fault == "index":
        rows[0]["cur"] = [clip(True)]
    elif fault == "partial_whole":
        rows[0]["cur"] = [clip(0, False)]
    elif fault == "typed":
        rows[0]["cur"] = [clip(0, 1)]
    elif fault == "conflict":
        rows[0]["cur"] = [clip(0)]
        rows[0]["h90"] = [dict(clip(0), turbo="disagrees")]
    elif fault == "extra":
        base += (CANARY,)
        new += (CANARY,)
    elif fault == "unicode":
        new = ("\ud800", *new[1:])
    elif fault == "decode":
        new = (None, *new[1:])
    with pytest.raises(Invalid, match="^wla2_risks$"):
        risk.summarize(rows, base, new)

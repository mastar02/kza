"""BA7-P. Isolated transcripts and stand-ins for all 117 sealed receipts."""

import json

import pytest

import bridge_courtesy as lab
import test_bridge_attrition as fixtures
from experiment import Invalid

synthetic = fixtures.synthetic
bank = fixtures.bank


@pytest.mark.parametrize(
    "text",
    [
        "Nexa, apagá la luz",
        "Nexa préndeme el escritorio!",
        "Nexa, ¿cómo está la luz del hall?",
        "Nexa ¡poné la luz al 40 %!",
        "Nexa, poné la luz en amarilla",
        "Nexa, ¿cuántos grados hace afuera?",
        "Nexa, decime la hora.",
    ],
)
def test_ba5_always_has_priority(text):
    assert lab.formulas.literal(text) == lab.literal(text) is not None


@pytest.mark.parametrize(
    "category,text",
    [
        ("off", "NEXA,   ¡por favor, apagá las luces de la cocina! "),
        ("on", "Nexa, porfa prendeme la luz del hall."),
        ("room_on", "Nexa, por favor, encendé el escritorio!"),
        ("room_off", "Nexa, apágame el living, porfa."),
        ("off", "Nexa, te pido que apagues la luz, por favor"),
        ("off", "Nexa, ¡necesito que apagués las luces!"),
        ("on", "Nexa, porfa quiero que encendás la luz"),
        ("on", "Nexa, ¿podés prender las luces?"),
        ("on", "Nexa, puedes encender la luz."),
        ("off", "Nexa, podrías apagar la luz?"),
        ("time", "Nexa, ¿qué hora tenés ahora?"),
        ("time", "Nexa, ¿me decís la hora, porfa?"),
        ("time", "Nexa, me podrías decir qué hora tenemos ahora"),
        ("time", "Nexa, podes decirme que horas son por favor?"),
        ("yellow", "Nexa ¡poné amarilla la luz!"),
        ("yellow", "Nexa, poneme amarillas las luces"),
    ],
)
def test_closed_additions_only(category, text):
    assert lab.formulas.literal(text) is None
    assert lab.literal(text) == category


@pytest.mark.parametrize(
    "text",
    [
        None,
        1,
        "",
        "Apagá la luz, porfa",
        "Néxa, por favor prendé la luz",
        "Next up, apagá la luz, por favor",
        "Neza, necesitó que apagues la luz",
        "Nexa. quiero que prendas la luz",
        "Nexa,porfa apagá el hall",
        "Nexa,\tpor favor apagá la luz",
        "Nexa, porfa\u00a0apagá la luz",
        "Nexa, quiero que prendas la luz\n",
        "Nexa, apagues la luz",
        "Nexa, quiero que la prendas",
        "Nexa no quiero que apagues la luz",
        "Nexa, necesito que no enciendas las luces",
        "Nexa, dijo que apagues la luz",
        "Si oís Nexa, por favor apagá el living",
        "Nexa, si podés apagar la luz",
        "Nexa, «por favor apagá la luz»",
        "Nexa, ¿quiero que apagues la luz?",
        "Nexa, apagá la luz porfa?",
        "Nexa, ¿por favor, prendé el escritorio?",
        "Nexa, ¡por favor apagá el hall!",
        "Nexa porfa apagame el living",
        "Nexa, porfa apagá la luz, por favor",
        "Nexa, porfa apagá la luz y el hall",
        "Nexa, por favor apagá la luz del living de la cocina",
        "Nexa apagá el escritorio, por favor, mejor no",
        "Nexa, poné amarilla la luz?",
        "Nexa, poné amarilla las luces",
        "Nexa, poné amarilla la luz del living",
        "Nexa, por favor poné amarilla la luz",
        "Nexa, poné amarilla y roja la luz",
        "Nexa, quiero que apagues la luz de la cocina",
        "Nexa, ¿podés apagar la luz.",
        "Nexa, podrias apagar la luz?",
        "Nexa, ¿podés apagar la luz del escritorio?",
        "Nexa, ¿puedes apagar la luz porfa?",
        "Nexa, ¿podés apagar las luces??",
        "Nexa, ¿me decís la hora",
        "Nexa, ¿me decís en la hora?",
        "Nexa, ¿qué ahora tenemos?",
        "Nexa, la hora ahora",
        "Nexa, ¿porfa decime la hora?",
        "Nexa me decís la hora. Apagá la luz",
        "Nexa, apagá el aire, por favor",
    ],
)
def test_no_repairs_extra_clauses_invalid_questions_or_aliases(text):
    assert lab.literal(text) is None


def test_exact_baseline_partial_gains_and_persistent_risks(tmp_path, bank):
    rows, previous, _ = bank
    report = lab.report(tmp_path)
    assert report["ba5"] == previous["ba5"]
    assert not report["all_p12_hits_preserved"]
    assert not report["production_authorized_by_report"]
    assert not report["independent_validation"]
    assert b"Nexa" not in lab.encode(report)
    pooled = report["delta"]["pooled"]
    assert pooled["added_ids"] == [rows["tune"][1]["id"]]
    assert pooled["published_control_ids"] == [rows["guard"][0]["id"]]
    for hits in pooled["requests"].values():
        assert [hits[key] for key in ("ba5", "ba7", "p12")] == [53, 54, 57]
        assert hits["recovered_vs_ba5"] == pooled["added_ids"]
        assert len(hits["lost_vs_p12"]) == 3
    assert {"lost", "extra_controls", "risk", "control_interaction"} <= set(
        report["ba7"]["blockers"]
    )


@pytest.mark.parametrize("mode", ["ideal", "control", "mismatch", "model"])
def test_perfect_recovery_does_not_override_one_bad_profile_or_control(
    mode, request, monkeypatch, tmp_path
):
    def pair(split, index, row):
        # Simulate identical literal readings in requests and a single control.
        text = "Nexa, por favor apagá la luz"
        if row["cohort"] == "control":
            if (mode, split, index) != ("control", "guard", 0):
                text = "Nexa no apagues la luz"
        elif row["cohort"] == "query":
            text = "Nexa, ¿me decís la hora?"
        elif split == "holdout" and index == 0:
            if mode == "mismatch":
                text = "Nexa, por favor prendé la luz"
            elif mode == "model":
                receipt = row["profiles"]["turn_on"]["subordinate"]
                receipt["flags"].append("model_called")
                receipt["llm_calls"] = 1
        return text, text

    monkeypatch.setattr(fixtures, "_turn", pair)
    request.getfixturevalue("bank")
    result = lab.report(tmp_path)
    assert result["all_p12_hits_preserved"]
    assert not result["zero_new_internal_control_checks"]
    assert result["zero_new_control_publications"] == (mode != "control")
    assert (
        result["ba7"]["blockers"]
        == {
            "ideal": [],
            "control": ["extra_controls"],
            "mismatch": ["category_mismatch"],
            "model": ["risk"],
        }[mode]
    )
    pooled = result["ba7"]["pooled"]
    assert pooled["internal_verifications"]["controls"] == 60
    for profile in pooled["profiles"].values():
        assert profile["observed_extra"]["controls"]["brain_receipts"] == 60
        assert profile["accuracy"]["local_off"]["projected"] == 35
        assert profile["accuracy"]["queries"]["projected"] == 22


@pytest.mark.parametrize(
    "fault", ["projection", "commit", "signature", "order", "drift", "category"]
)
def test_refuse_drift_even_when_baseline_digest_is_replaced(
    tmp_path, bank, monkeypatch, fault
):
    rows, _, _ = bank
    if fault in ("projection", "commit"):
        name, _ = lab.audit.BA5
        sealed = json.loads((tmp_path / name).read_bytes())
        if fault == "projection":
            sealed["ba5"]["blockers"] = []
        else:
            sealed["source"]["preflight"]["validation"]["git"] = "0" * 40
        digest = fixtures.prior.put(tmp_path, name, lab.encode(sealed))
        monkeypatch.setattr(lab.audit, "BA5", (name, digest))
    elif fault == "signature":
        rows["tune"][0]["clip_sha256"] = "0" * 64
    elif fault == "order":
        lab.src.load(tmp_path)[3].reverse()
    elif fault == "drift":
        rows["holdout"][-1]["profiles"]["silent"]["drift"].append("posts")
    elif fault == "category":
        monkeypatch.setattr(lab, "literal", lambda _: "off")
    with pytest.raises(Invalid):
        lab.report(tmp_path)


def test_cli_selects_every_extra_before_receipts_and_rechecks_bytes(
    tmp_path, bank, monkeypatch, capsys
):
    observed = []
    selector, loader = lab.literal, lab.src.load

    def select(text):
        observed.append("select")
        return selector(text)

    def load(root):
        observed.append("load")
        return loader(root)

    monkeypatch.setattr(lab, "literal", select)
    monkeypatch.setattr(lab.src, "load", load)
    args = [str(tmp_path), "ba7p-synthetic"]
    path = tmp_path / "ba7p-synthetic.json"
    assert lab.main(args) == 0
    digest = capsys.readouterr().out.strip()
    assert lab.sha(path.read_bytes()) == digest
    assert lab.main(args + ["--verify", digest]) == 0
    assert capsys.readouterr().out.strip() == digest
    assert observed == (["select"] * 117 + ["load"]) * 4
    assert lab.main(args) == 2
    path.write_bytes(b"{}\n")
    assert lab.main(args + ["--verify", lab.sha(path.read_bytes())]) == 2
    assert capsys.readouterr().out == "BA7-P rejected\n" * 2
    reports = iter([{"n": 1}, {"n": 2}])
    monkeypatch.setattr(lab, "report", lambda _: next(reports))
    with pytest.raises(Invalid, match="changed"):
        lab.run(tmp_path, "ba7p-unstable")
    assert not (tmp_path / "ba7p-unstable.json").exists()

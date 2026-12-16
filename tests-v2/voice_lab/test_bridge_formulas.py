"""BA5-P. Artificial transcripts and receipts only. No bank or model access."""

import json

import pytest

import bridge_formulas as lab
import test_bridge_preflight as previous
from experiment import Invalid

synthetic = previous.synthetic


@pytest.mark.parametrize("room", ["el escritorio", "el hall", "el living", "la cocina"])
def test_groups_reuse_only_ba4_switch_verbs(room):
    for direction, verbs in {
        "on": "prende prendé prendeme préndeme encende encendé enciende encendeme encéndeme",
        "off": "apaga apagá apagame apágame",
    }.items():
        for verb in verbs.split():
            assert lab.prior.literal(f"Nexa {verb} la luz") == direction
            text = f" NEXA,   ¡{verb}  {room}! "
            assert lab.prior.literal(text) is None
            assert lab.literal(text) == "room_" + direction


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Nexa prende el escritorio.", "room_on"),
        ("Nexa, apagá el living!", "room_off"),
        ("Nexa poné la luz amarilla", "yellow"),
        ("Nexa, pone la luz en amarilla.", "yellow"),
        ("Nexa poné la luz al 40 por ciento!", "forty"),
        ("Nexa, ¡poné la luz al cuarenta por ciento!", "forty"),
        (" NEXA PONE la luz al 40  % ", "forty"),
    ],
)
def test_only_added_categories(text, expected):
    assert lab.prior.literal(text) is None
    assert lab.literal(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Nexa, prendé la luz del escritorio",
        "Nexa, ¡apágame las luces de la cocina!",
        "Nexa, ¿cómo están las luces del living?",
        "Nexa dime la hora.",
        "Nexa, ¿cuántos grados hace afuera?",
    ],
)
def test_prior_categories_unchanged(text):
    original = lab.prior.literal(text)
    assert original and lab.literal(text) == original


@pytest.mark.parametrize(
    "text",
    [
        None,
        4,
        "",
        "prendé el escritorio",
        "Nexá apaga el escritorio",
        "Next up, apagá el escritorio",
        "Nexa,apagá el escritorio",
        "Nexa, no prendé el escritorio",
        "Nexa no apagues la cocina",
        "Nexa, ¿apagá el escritorio?",
        "Nexa, encendé el living?",
        "Nexa. encendé el living",
        "Nexa ¡apagá la cocina",
        "Nexa prende el hall!!",
        "Nexa, prendé el escritorio o el hall",
        "Nexa apaga el escritorio y la luz",
        "Nexa apagá el hall, mejor no",
        "Nexa, si podés apagá el living",
        "Nexa dijo apagá el escritorio",
        "«Nexa, apagá el escritorio»",
        "Nexa, apagá el escritorio\n",
        "Nexa, apagá\tel escritorio",
        "Nexa enciéndeme el living",
        "Nexa, activá el escritorio",
        "Nexa, apagá la sala",
        "Nexa apaga la escritorio",
        "Nexa apaga el cocina",
        "Nexa apaga escritorio",
        "Nexa apaga el hall del living",
        "Nexa poné el hall en amarillo",
        "Nexa poné las luces amarillas",
        "Nexa poné la luz amarilla de la cocina",
        "Nexa, pone la luz en amarillo",
        "Nexa pone la luz amarilla o verde",
        "Nexa poné la luz amarilla?",
        "Nexa poné la luz en 40 por ciento",
        "Nexa poné la luz al 40%",
        "Nexa poné la luz al cuarenta %",
        "Nexa poné la luz al 40 porciento",
        "Nexa poné la luz al 0040 %",
        "Nexa poné la luz al 40.0 %",
        "Nexa poné la luz al 40 % del hall",
        "Nexa poné la luz al ٤٠ %",
        "Nexa poné la luz al 40\u00a0%",
        "Nexa poné la luz al 4 %",
        "Nexa poné la luz al 41 por ciento",
        "Nexa, poné la luz al 40 % y apagá la luz",
    ],
)
def test_refuse_unknown_ambiguous_or_nonliteral(text):
    assert lab.literal(text) is None


# Use the ideal BA4 fixture with four artificial actions that the earlier
# screen must reject. No ordinary transcript may reach the new selector.
ADDED = {
    "tune-0": ("room_on", "Nexa prende el escritorio."),
    "tune-1": ("room_off", "Nexa apagá la cocina."),
    "tune-2": ("yellow", "Nexa poné la luz amarilla"),
    "tune-3": ("forty", "Nexa pone la luz al 40 %"),
}


@pytest.fixture
def bank(synthetic, tmp_path, monkeypatch):
    rows, evidence, keys, _ = synthetic
    pins = {}
    for split, group in rows.items():
        ordinary, other = [], []
        for row in group:
            key = row["id"]
            clips = [dict(shadow="ordinary")] if row["origin"] == "ordinary" else []
            ordinary.append(dict(id=key, clips=clips))
            if row["origin"] == "new":
                text = {
                    "action": "Nexa apaga la luz",
                    "query": "Nexa dime la hora",
                    "control": "Nexa, no apagues la luz",
                }[row["cohort"]]
                if key in ADDED:
                    row["expected"], text = ADDED[key]
                    row["local_off"] = False
                clip = dict(shadow=text, tag=key, shadow_ms=19)
                row["clip_sha256"] = lab.proof.signature(clip)
                clips = [clip]
            other.append(dict(id=key, clips=clips))
        for tag, events in (("rc25pre2-cur", ordinary), ("rc26br2", other)):
            name = f"{tag}-{split}/capture.jsonl"
            pins[name] = previous.put(tmp_path, name, b"".join(map(lab.encode, events)))
    pin = previous.put(tmp_path, "rc34ba1/summary.json", lab.encode(dict(inputs=pins)))
    monkeypatch.setattr(lab.front, "SUMMARY", pin)
    return rows, evidence, keys


def test_identical_population_and_paired_gains(bank, tmp_path):
    before, after = lab.screen(tmp_path)
    assert list(before) == list(after) == bank[2]
    assert [k for k in before if before[k] != after[k]] == list(ADDED)
    result = lab.compare(*bank, before, after)
    assert result["ba4"] == lab.score.report(*bank, before)
    assert result["ba4"]["blockers"] == ["lost"]
    candidate = result["ba5"]
    assert candidate["rule"] == "literal_v2"
    assert not candidate["blockers"]
    assert candidate["zero_new_control_publications"]
    assert not candidate["zero_new_internal_control_checks"]
    assert not result["production_authorized_by_report"]
    assert candidate["pooled"]["internal_verifications"]["controls"] == 60
    delta = result["delta"]
    assert delta["pooled"]["added_publications"] == dict(
        n=4, action=4, query=0, control=0
    )
    assert delta["by_bank"]["guard"]["added_publications"]["n"] == 0
    for p in lab.ba.PROFILES:
        assert delta["pooled"]["requests"][p] == dict(
            n=57,
            ordinary=0,
            p12=57,
            ba4=53,
            ba5=57,
            recovered_vs_ba4=list(ADDED),
            lost_vs_p12=[],
        )
    assert b"Nexa" not in lab.encode(result)


def test_gains_do_not_hide_vetoes_in_any_profile(bank, tmp_path):
    before, after = lab.screen(tmp_path)
    rows = bank[0]
    after["guard-0"]["literal"] = "forty"
    guard = rows["guard"][0]["profiles"]["turn_on"]["subordinate"]
    guard["flags"].append("control_interaction")
    rows["tune"][0]["profiles"]["turn_off"]["subordinate"]["flags"].append(
        "model_called"
    )
    after["tune-1"]["literal"] = "room_on"
    for key in after:
        if key.startswith("holdout-"):
            before[key]["literal"] = after[key]["literal"] = None
    candidate = lab.compare(*bank, before, after)["ba5"]
    assert set(candidate["blockers"]) == {
        "lost",
        "no_gain",
        "control_interaction",
        "extra_controls",
        "category_mismatch",
        "risk",
    }
    assert candidate["category_mismatch"] == ["tune-1"]
    assert candidate["comparison"]["tune"]["turn_off"]["risk"] == {
        "tune-0": ["model_called"]
    }
    assert not candidate["zero_new_control_publications"]


@pytest.mark.parametrize(
    "fault", ["remove", "replace", "other", "clip", "order", "drop", "receipt", "proof"]
)
def test_refuse_drift_or_extra_categories(bank, tmp_path, fault):
    before, after = lab.screen(tmp_path)
    if fault == "remove":
        after["tune-4"]["literal"] = None
    if fault == "replace":
        after["tune-4"]["literal"] = "room_off"
    if fault == "other":
        after["tune-0"]["literal"] = "off"
    if fault == "clip":
        after["tune-0"]["clip_sha256"] = "a" * 64
    if fault == "order":
        after["tune-0"] = after.pop("tune-0")
    if fault == "drop":
        del after["tune-1"]
    if fault == "receipt":
        bank[0]["tune"][0]["profiles"]["silent"]["subordinate"]["flags"].clear()
    if fault == "proof":
        del bank[1]["tune"]["tune-0"]
    with pytest.raises(Invalid):
        lab.compare(*bank, before, after)


def test_freeze_before_scoring_recompute_and_verify(
    bank, tmp_path, monkeypatch, capsys
):
    seen = []
    select = lab.literal

    def choose(shadow):
        assert type(shadow) is str and shadow != "ordinary"
        seen.append(shadow)
        return select(shadow)

    def load(_):
        assert len(seen) == 117
        seen.clear()
        return None, *bank[:2], [lab.src.Sample(k, b"") for k in bank[2]]

    monkeypatch.setattr(lab, "literal", choose)
    monkeypatch.setattr(lab.src, "load", load)
    monkeypatch.setattr(lab.prior, "provenance", lambda: {})
    args = [str(tmp_path), "ba5p-test"]
    path = tmp_path / "ba5p-test.json"
    assert lab.main(args) == 0
    digest = capsys.readouterr().out.strip()
    assert digest == lab.sha(path.read_bytes())
    assert lab.main(args + ["--verify", digest]) == 0
    assert capsys.readouterr().out.strip() == digest
    assert lab.main(args) == 2
    obj = json.loads(path.read_bytes())
    assert obj["source"]["frozen"] == lab.FROZEN
    obj["ba5"]["blockers"].append("lost")
    path.write_bytes(lab.encode(obj))
    for pin in (digest, lab.sha(path.read_bytes())):
        assert lab.main(args + ["--verify", pin]) == 2
    assert capsys.readouterr().out == "BA5-P rejected\n" * 3


@pytest.mark.parametrize("fault", ["capture", "order", "source", "output"])
def test_refuse_mutation_before_publish(bank, tmp_path, monkeypatch, fault):
    path = tmp_path / "ba5p-new.json"
    selections = lab.screen(tmp_path)
    changed = tuple(dict(reversed(d.items())) for d in selections)
    monkeypatch.setattr(lab.prior, "provenance", lambda: {})
    monkeypatch.setattr(
        lab.src,
        "load",
        lambda _: (None, *bank[:2], [lab.src.Sample(k, b"") for k in bank[2]]),
    )
    if fault == "capture":
        (tmp_path / "rc26br2-tune/capture.jsonl").write_bytes(b"")
    if fault == "order":
        passes = iter([selections, changed])
        monkeypatch.setattr(lab, "screen", lambda _: next(passes))
    if fault == "source":
        monkeypatch.setitem(lab.FROZEN, "BRIDGE_FORMULAS.md", "0" * 64)
    if fault == "output":
        path.symlink_to(tmp_path / "no-target")
    with pytest.raises(Invalid):
        lab.run(tmp_path, "ba5p-new")
    assert not path.exists()


@pytest.mark.parametrize("fault", ["missing", "extra", "ordinary", "subordinate"])
def test_check_frozen_occupancy_before_opening_receipts(
    bank, tmp_path, monkeypatch, fault
):
    index = "rc34ba1/summary.json"
    pins = json.loads((tmp_path / index).read_bytes())["inputs"]
    for tag in ("rc25pre2-cur", "rc26br2"):
        name = f"{tag}-tune/capture.jsonl"
        events = list(lab.src.mapping((tmp_path / name).read_bytes()).values())
        if fault == "missing":
            events.pop()
        if fault == "extra":
            events.append(dict(id="extra", clips=[]))
        if fault == "ordinary":
            next(
                e
                for e in events
                if e["clips"] and e["clips"][0]["shadow"] == "ordinary"
            )["clips"] = []
        if fault == "subordinate":
            events[0]["clips"] = []
        pins[name] = previous.put(tmp_path, name, b"".join(map(lab.encode, events)))
    digest = previous.put(tmp_path, index, lab.encode(dict(inputs=pins)))
    monkeypatch.setattr(lab.front, "SUMMARY", digest)
    with pytest.raises(Invalid):
        lab.screen(tmp_path)

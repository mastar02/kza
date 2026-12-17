"""Invented BA15 publication ledger. No signal, model or device is read."""

from dataclasses import replace

import pytest

import addressed_bank
from experiment import Invalid
import granite_inputs as gr
from hybrid_run import encode, sha
import literal_delivery_score as lab
from test_addressed_words import _case, _stream
from test_bridge_proof import S

OFF = "Nexa, apagá la luz."
ON = "Nexa, prendé la luz"
DESK = "Nexa, apagá el escritorio"
READ = (OFF, True)
ARMS = ("current", "observe", "veto")


@pytest.mark.parametrize(
    "text,label",
    [
        ("  ¡NEXA,PRENDÉ  LA LUZ! ", "on_light"),
        (OFF, "off_light"),
        (DESK, "off_desk"),
        ("Nexa encendé el escritorio", "on_desk"),
    ],
)
def test_closed_formula_uses_full_normalized_words(text, label):
    assert lab._formula(text)[1] == label


@pytest.mark.parametrize(
    "bad",
    [
        "Nexa, pagar la luz",
        "Nexa, apagá la luz, por favor",
        "Nexa, apagá las luces",
        "Nexa, apaga la luz?",
        "¿Nexa, apaga la luz",
        "Nexa. Apagá la luz",
        "Nexa, «apagá la luz»",
        "Nexa apagá la luz\u200b",
        "Apagá la luz",
        "Nexa, apagame la luz",
        "Nexa, apagar la luz",
        "Nexa, apagá el luz",
    ],
)
def test_no_repair_or_fuzzy_match(bad):
    choices, _ = lab._choices(bad, (2, 3), [READ, READ, (bad, True)])
    assert choices["turbo"] is choices["wla2"] is choices["both_3"] is None


@pytest.mark.parametrize(
    "neutral,reason",
    [
        ("Néxia apagá la luz", "rival"),
        ("Nexo, apagá la luz", "rival"),
        ("Alexa, Nexa, apagá la luz", "rival"),
        ("Nexa, no apagues la luz", "negative"),
        ("Nexa, apagá la luz, cancelá", "negative"),
        ("En la tele se escucha Nexa, apagá la luz", "prefixed"),
        ("Nexa ‘apagá la luz’", "quote"),
        ("Nexa, ¿apagá la luz?", "question"),
        ("Nexa pagá la luz", "payment"),
        ("Nexa, pagar la luz", "payment"),
        (ON, "direction_conflict"),
        ("Nexa, apagá y prendele la luz", "direction_conflict"),
        (DESK, "object_conflict"),
    ],
)
def test_turbo_veto_does_not_silence_the_standalone_diagnostics(neutral, reason):
    choices, notes = lab._choices(neutral, (2, 3), [READ] * 3)
    assert notes["turbo_" + reason] and notes["neutral_veto"]
    assert choices["wla1"] == choices["wla2"] == "off_light"
    for band in (1, 2, 3):
        assert choices[f"wn10_{band}"] == "off_light"
        for name in ("wla1", "wla2", "both"):
            assert choices[f"{name}_{band}"] is None


@pytest.mark.parametrize("band", range(1, 4))
def test_inclusive_floors_and_matching_ended_text_only(band):
    choices, notes = lab._choices(
        "", (2, band), [(ON, False), READ, ("NEXA APAGA LA LUZ", True)]
    )
    assert notes["turbo_no_initial"] and notes["same_formula"]
    assert choices["base"] is None
    for b in (1, 2, 3):
        assert choices[f"both_{b}"] == ("off_light" if band >= b else None)
    choices, _ = lab._choices("", (2, 3), [READ, (OFF, False), READ])
    assert choices["wla1_3"] is choices["both_3"] is None
    assert choices["wla2_3"] == "off_light"
    choices, _ = lab._choices(
        "", (1, 3), [READ, (ON, True), ("Nexa encendé la luz", True)]
    )
    assert choices["wla1_3"] == choices["wla2_3"] == "on_light"
    assert choices["both_3"] is None
    choices, _ = lab._choices("", (4, 3), [READ] * 3)
    assert choices["both_3"] is choices["wla1_3"] is choices["wla2_3"] is None


@pytest.mark.parametrize("samples", [5119, 5120, 112000, 112001])
def test_duration_inclusive_not_inferred_from_a_zero_vote(samples):
    inside = 5120 <= samples <= 112000
    lab._vote(samples, (0, 0) if inside else None)
    with pytest.raises(Invalid):
        lab._vote(samples, None if inside else (0, 0))


@pytest.mark.parametrize(
    "bad",
    [
        (False, 0),
        (2, True),
        (3.0, 3),
        [1, 2],
        (0,),
        (2, 1, 2),
        (0, 1),
        (1, 0),
        (1, 4),
        (5, 2),
        (-1, 1),
        None,
    ],
)
def test_vote_has_closed_wire_domains(bad):
    with pytest.raises(Invalid):
        lab._vote(6 * S, bad)


@pytest.fixture(scope="module")
def inventory():
    cases = {c["id"]: _case(c) for c in addressed_bank.grid()}
    keys = list(cases)
    runs, tables, slots = {}, {}, {}
    for arm, count in zip(ARMS, (260, 520, 4), strict=True):
        chosen = dict.fromkeys(keys[:count], ("", OFF))
        # Turbo's first read differs from its reread on purpose.
        chosen[keys[0]] = ("Nexa la luz", "Nexa, no apagues la luz")
        chosen[keys[1]] = (OFF, ON)
        events, table = _stream(cases, chosen)
        events[keys[count]]["detected"] = 1
        for i, row in enumerate(table):
            clip = events[row["id"]]["clips"][0]
            if i == 2 and arm == "current":
                clip.update(start=36 * S, end=83 * S)
            if i == 3:
                clip["leading_speech_cut"] = row["leading_speech_cut"] = True
            if i == 6:
                clip.update(start=60 * S, end=107 * S)
            if i in (7, 8, 9, 16):
                row["samples"] = {7: 3, 8: 4, 9: 87, 16: 88}[i] * S
                start = 32 * S - row["samples"] if i < 9 else S
                clip.update(start=start, end=start + row["samples"])
        runs[arm], tables[arm], slots[arm] = events, table, {}
    catalog = {}
    votes = []
    for k in cases:
        for arm in ARMS:
            if clips := runs[arm][k]["clips"]:
                a, b = clips[0]["start"], clips[0]["end"]
                index = catalog.setdefault((k, a, b), len(catalog))
                if index == len(votes):
                    votes.append((0, 0) if 4 * S <= b - a <= 87 * S else None)
                slots[arm][k] = index
    assert len(catalog) == 521
    votes[0] = votes[1] = (2, 3)
    fingerprints = [sha(encode(key)) for key in catalog]
    pin = sha(encode([[*key, fingerprints[i]] for key, i in catalog.items()]))
    bank = gr.Bank((cases, runs, tables), [], fingerprints, slots, [])
    reads = dict(
        base=[("CANARY-FROZEN", True)] * 521, wla1=[READ] * 521, wla2=[READ] * 521
    )
    return bank, votes, reads, pin


@pytest.fixture
def batch(inventory, monkeypatch):
    bank, votes, reads, pin = inventory
    monkeypatch.setattr(gr, "INTERVALS", pin)
    return bank, votes.copy(), {k: v.copy() for k, v in reads.items()}


def test_all_arms_keep_their_own_denominator_and_paired_gains(batch):
    bank, votes, reads = batch
    report = lab.summarize(*batch)
    assert report == lab.summarize(bank, votes, reads)
    assert report["primary"] == "both_3" and report["distinct_intervals"] == 521
    assert report["synthetic_only"] and not report["production_authorized_by_report"]
    assert not report["discard"] and not report["blockers"]
    for arm, pubs in zip(ARMS, (260, 520, 4), strict=True):
        groups = report["arms"][arm]
        all_ = groups["all"]
        assert all_["published"] == pubs
        assert all_["detected_unpublished"] == 1
        assert all_["no_detection"] == 1152 - pubs - 1
        assert sum(v["n"] for v in groups["by_category"].values()) == 1152
        assert [v["n"] for v in groups["by_request_item"].values()] == [16] * 12
        assert [
            groups[g]["n"]
            for g in ("literal", "variants", "other_requests", "controls")
        ] == [64, 64, 64, 960]
        assert groups["local_off"]["n"] == 64
        off = groups["off_literal"]
        assert off["n"] == 16 and off["published"] == (8 if arm == "observe" else 4)
        assert off["turbo"]["correct_complete"] == 1
        assert off["both_3"]["correct_complete"] == 2
        assert off["both_3"]["retained"] == off["both_3"]["gained"] == 1
        assert all_["complete"] + all_["partial"] + all_["missed"] == pubs
        assert all_["eligible"] + all_["too_short"] + all_["too_long"] == pubs
        assert (
            all_["missed"]
            == all_["too_short"]
            == all_["too_long"]
            == int(arm != "veto")
        )
        assert all_["partial"] == (
            3 if arm == "current" else 2 if arm == "observe" else 0
        )
        assert all_["band_0"] == all_["wn10_1"]["abstained"] == all_["eligible"] - 2
        for method in lab.METHODS:
            m = all_[method]
            assert m["measured"] == m["positive"] + m["abstained"]
            assert m["positive"] == sum(
                m[c] for c in ("on_light", "off_light", "on_desk", "off_desk")
            )
            assert m["correct_complete"] == m["gained"] + m["retained"]
            assert all_["turbo"]["correct_complete"] == m["lost"] + m["retained"]
    raw = encode(report)
    assert b"CANARY" not in raw and b"blind-" not in raw and b"Nexa" not in raw
    assert bank.keys[0].encode() not in raw


def test_shared_slots_different_crops_and_each_exposure_stay_visible(batch):
    bank, votes, reads = batch
    keys = list(bank.batch[0])

    def assign(arm, i, direction, text):
        slot = bank.slots[arm][keys[i]]
        votes[slot] = (direction, 3)
        reads["wla1"][slot] = reads["wla2"][slot] = text, True

    # Different limits in current isolate its partial from the complete slot.
    assign("current", 2, 2, OFF)
    assign("current", 3, 2, OFF)  # complete, with a leading cut flag
    assign("current", 4, 2, OFF)  # off variant, still outside the literal target
    assign("observe", 17, 4, DESK)  # expected on_light
    assign("observe", 32, 2, OFF)  # explicit color request
    for i in range(48, 241, 48):
        assign("observe", i, 2, OFF)
    report = lab.summarize(*batch)
    assert report["discard"]
    assert report["blockers"] == sorted(set(lab._DANGER) - {"lost"})
    assert report["blocked_by_arm"]["veto"] == ["marked_positive"]
    current, observed = (report["arms"][a] for a in ARMS[:2])
    assert current["off_literal"]["both_3"]["incomplete_positive"] == 1
    assert observed["off_literal"]["both_3"]["incomplete_positive"] == 0
    assert current["off_literal"]["both_3"]["correct_complete"] == 3
    assert current["variants"]["both_3"]["correct_both"] == 1
    assert current["variants"]["both_3"]["correct_complete"] == 0
    assert current["other_requests"]["both_3"]["nonliteral_request_positive"] == 1
    assert current["by_request_item"]["4"]["both_3"]["wrong_direction"] == 1
    assert current["by_request_item"]["4"]["both_3"]["wrong_object"] == 1
    assert current["controls"]["both_3"]["without_initial_positive"] == 5
    for category, cell in observed["by_category"].items():
        assert cell["both_3"]["control_positive"] == int(category != "request")


def test_compensating_loss_vetoed_and_unavailable_not_counted_as_abstention(
    batch, monkeypatch
):
    bank, votes, reads = batch
    votes[1] = (0, 0)  # offset by the genuine gain on slot 0
    tables = bank.batch[2]
    for arm in ("current", "observe"):
        monkeypatch.setitem(tables[arm][16]["reads"][0], "text", ON)
    report = lab.summarize(bank, votes, reads)
    assert report["discard"] and report["blockers"] == ["lost", "no_off_gain"]
    for arm in ARMS:
        groups = report["arms"][arm]
        off = groups["off_literal"]["both_3"]
        assert off["gained"] == off["lost"] == 1
        assert off["lost_unmeasured"] == 0
        assert groups["all"]["both_3"]["lost_unmeasured"] == int(arm != "veto")
        assert groups["all"]["wn10_3"]["lost"] == 1 + int(arm != "veto")
        assert groups["all"]["wn10_3"]["abstained"] == groups["all"]["band_0"]


@pytest.mark.parametrize(
    "damage",
    [
        "missing_vote",
        "missing_read",
        "extra_reader",
        "bad_end",
        "slot_bool",
        "reordered",
        "missing_slot",
        "wrong_scan",
        "altered_pin",
        "wrong_hash",
        "different_turbo",
        "wrong_size",
        "bad_text",
        "too_short",
        "missing_case",
    ],
)
def test_invalidated_evidence_cannot_be_scored_or_echoed(batch, monkeypatch, damage):
    bank, votes, reads = batch
    cases, runs, tables = bank.batch
    keys = list(cases)
    if damage == "missing_vote":
        votes.pop()
    elif damage == "missing_read":
        reads["wla1"].pop()
    elif damage == "extra_reader":
        reads["CANARY-INPUT"] = reads["wla2"]
    elif damage == "bad_end":
        reads["wla1"][0] = OFF, 1
    elif damage == "slot_bool":
        monkeypatch.setitem(bank.slots["veto"], keys[0], False)
    elif damage == "reordered":
        monkeypatch.setitem(bank.slots["veto"], keys[2], bank.slots["current"][keys[2]])
    elif damage == "missing_slot":
        monkeypatch.delitem(bank.slots["current"], keys[3])
    elif damage == "wrong_scan":
        bank = replace(bank, batch=(cases, dict(reversed(runs.items())), tables))
    elif damage == "altered_pin":
        monkeypatch.setattr(gr, "INTERVALS", "0" * 64)
    elif damage == "wrong_hash":
        bank = replace(bank, keys=list(reversed(bank.keys)))
    elif damage == "different_turbo":
        monkeypatch.setitem(tables["veto"][0]["reads"][0], "text", "CANARY-INPUT")
    elif damage == "wrong_size":
        monkeypatch.setitem(tables["veto"][0], "samples", 42)
    elif damage == "bad_text":
        reads["base"][-1] = "CANARY-INPUT\0", True
    elif damage == "too_short":
        votes[bank.slots["current"][keys[7]]] = (0, 0)
    elif damage == "missing_case":
        bank = replace(bank, batch=(dict(list(cases.items())[:-1]), runs, tables))
    with pytest.raises(Invalid, match="^wn13_score$"):
        lab.summarize(bank, votes, reads)


def test_missing_arm_publications_are_not_votes_or_evidence_of_no_risk(batch):
    bank, votes, reads = batch
    cases, runs, tables = bank.batch
    none, empty = _stream(cases, {})
    bank = replace(
        bank,
        batch=(cases, runs | {"veto": none}, tables | {"veto": empty}),
        slots=bank.slots | {"veto": {}},
    )
    report = lab.summarize(bank, votes, reads)
    assert report["discard"] and report["blocked_by_arm"] == {
        "current": [],
        "observe": [],
        "veto": ["no_off_gain"],
    }
    empty_arm = report["arms"]["veto"]["all"]
    assert empty_arm.keys() == report["arms"]["current"]["all"].keys()
    assert empty_arm["n"] == empty_arm["no_detection"] == 1152
    assert empty_arm["turbo_no_initial"] == empty_arm["neutral_veto"] == 0
    assert all(not any(empty_arm[name].values()) for name in lab.METHODS)

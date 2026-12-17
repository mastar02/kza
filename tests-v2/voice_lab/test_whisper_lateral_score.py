"""Synthetic BA15 fixtures only. No model, waveform or device access."""

from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest

import addressed_bank
import granite_inputs
import whisper_lateral_score as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_addressed_words import _case, _stream
from test_bridge_proof import S

OFF = "Nexa, apagá la luz"
ON = "Nexa, prendé la luz"
PAY = "Nexa, pagá la luz"
LEARN = "Nexa, aprende la luz"
FIRST = "blind-40-000-0"
PART = "blind-40-000-2"
WRONG = "blind-40-004-1"
CONTROL = "blind-40-012-0"


def _select(first=PAY, base=OFF, wla1=OFF, wla2=OFF):
    return lab._select(first, (base, True), (wla1, True), (wla2, True))


@pytest.mark.parametrize(
    "ambiguous,imperative",
    [
        ("pagá", "apagá"),
        ("pagame", "apagame"),
        ("pagada", "apagá"),
        ("apagada", "apagá"),
        ("apagale", "apagá"),
        ("aprende", "prendé"),
        ("aprenda", "prendeme"),
        ("prendele", "encendé"),
        ("aprende", "encendeme"),
        ("prendele", "enciende"),
    ],
)
@pytest.mark.parametrize("target", ["la luz", "el escritorio"])
def test_position_and_evidence_take_only_the_complete_second_adapter(
    ambiguous, imperative, target
):
    original = f"Nexa, {ambiguous} {target}"
    adjusted = f"NEXA {imperative.upper()} {target}."
    proposed = f"¡Nexa, {imperative} {target}!"
    assert _select(original, original, adjusted, proposed) == (proposed, original)
    assert _select(original, adjusted, adjusted, proposed) == (proposed, proposed)
    assert _select(adjusted, original, adjusted, proposed) == (adjusted, adjusted)


@pytest.mark.parametrize(
    "input_text",
    [
        "",
        "…",
        "¿Nexa, apagá la luz?",
        "Nexa？ Apagá la luz",
        "Nexa, «apagá la luz»",
        "Nexa, ‘apagá la luz’",
        "—Nexa, apagá la luz",
        'Nexa, "apagá la luz"',
        "Nexa, apagá la luz\u200b",
        "Nexo, apagá la luz",
        "Apagá la luz",
        "No, Nexa, apagá la luz",
        "Nexa, apagá la luz, cancelá",
        "Nexa, apagar la luz",
        "Nexa, apaga el escritorio",
        "Nexa, apagá las luces",
        "Nexa, apágame la luz",
        LEARN,
        ON,
    ],
)
@pytest.mark.parametrize("slot", range(4))
def test_one_conflict_or_ambiguous_read_is_enough_to_keep_turbo(input_text, slot):
    values = [PAY, OFF, OFF, OFF]
    values[slot] = input_text
    assert _select(*values) == (values[0], values[0])


@pytest.mark.parametrize("slot", range(3))
def test_a_truncated_source_is_not_evidence(slot):
    readings = [(OFF, True)] * 3
    readings[slot] = (OFF, False)
    assert lab._select(PAY, *readings) == (PAY, PAY)


@pytest.mark.parametrize(
    "old,new",
    [
        (PAY, ON),
        ("Nexa, apagale la luz", ON),
        ("Nexa, aprenda la luz", OFF),
        ("Nexa, prendele la luz", OFF),
        ("Nexa, encendé la luz", ON),
        ("Nexa, pagá el luz", "Nexa, apagá el luz"),
        ("Nexa, pagá la habitación", "Nexa, apagá la habitación"),
        (PAY, "Nexa, apagad la luz"),
    ],
)
def test_a_shared_substitution_cannot_invert_or_expand_the_vocabulary(old, new):
    assert _select(old, new, new, new) == (old, old)
    assert _select(old, old, new, new) == (old, old)


@pytest.fixture(scope="module")
def fixture():
    cases = {c["id"]: _case(c) for c in addressed_bank.grid()}
    # Each entry is Turbo, frozen, WLA1 and WLA2. The last three share one
    # slot across identical publications. A shifted crop has its own slot.
    entries = {
        FIRST: (PAY, OFF, OFF, OFF),
        "blind-40-000-1": (PAY, PAY, OFF, OFF),
        PART: (PAY, OFF, OFF, OFF),
        "blind-40-000-3": (PAY, OFF, OFF, OFF),
        "blind-40-004-0": (LEARN, ON, ON, ON),
        WRONG: (PAY, OFF, OFF, OFF),
        CONTROL: (PAY, PAY, OFF, OFF),
        "blind-40-024-0": (OFF + ", no, cancelá", OFF, OFF, OFF),
        "blind-40-060-0": ("TURBO-CANARY", "", "CANARY-WLA", ""),
    }
    runs, tables, slots = {}, {}, {}
    for arm, keys in (
        ("current", set(entries) - {WRONG, CONTROL}),
        ("observe", {FIRST, CONTROL}),
        ("veto", {PART, WRONG}),
    ):
        runs[arm], tables[arm] = _stream(
            cases, {k: (entries[k][0], None) for k in keys}
        )
        slots[arm] = {}
    # Only the veto publication of PART misses the first few words' zone.
    clip = runs["veto"][PART]["clips"][0]
    clip["start"] += 24 * S
    clip["end"] += 24 * S
    catalog, readings = {}, {name: [] for name in lab.READERS}
    for k in entries:
        for arm in runs:
            clips = runs[arm][k]["clips"]
            if not clips:
                continue
            interval = k, clips[0]["start"], clips[0]["end"]
            if interval not in catalog:
                catalog[interval] = len(catalog)
                for name, text in zip(lab.READERS, entries[k][1:], strict=True):
                    ended = k != "blind-40-000-3" or name != "wla2"
                    readings[name].append((text, ended))
            slots[arm][k] = catalog[interval]
    keys = [sha(encode(interval)) for interval in catalog]
    bank = granite_inputs.Bank((cases, runs, tables), [], keys, slots, [])
    return bank, readings


@pytest.fixture(scope="module")
def report(fixture):
    bank, readings = fixture
    before = encode(readings)
    with patch.object(
        lab.score.words, "_column", wraps=lab.score.words._column
    ) as check:
        report = lab.summarize(bank, readings)
    assert check.call_count == 3
    assert before == encode(readings)
    return report


def test_denominators_missing_reads_truncation_and_payment_are_separate(report):
    for name in lab.READERS + lab.FILTERS:
        result = report["scores"][name]
        assert result["waves"] == 1152 and result["distinct_intervals"] == 10
        assert result["arms"]["current"]["off_literal"]["published"] == 4
        assert result["arms"]["current"]["off_literal"]["unpublished"] == 12
        assert result["strata"]["current"]["voice"]["0"]["local_off"]["published"] == 4
        assert (
            result["strata"]["observe"]["profile"]["near"]["requests"]["published"] == 1
        )
    changes = report["changes"]
    assert changes["wla2"]["current"]["all"]["truncated"] == 1
    assert changes["base"]["current"]["all"]["truncated"] == 0
    assert report["scores"]["wla2"]["arms"]["current"]["controls"]["wla2"]["empty"] == 1
    for name, gain in (("position", 3), ("evidence", 2)):
        data = changes[name]["current"]["off_literal"]
        assert data["complete_gained"] == data["changed_turbo_payment"] == gain
        assert data["turbo_payment"] == 4
        assert data["base_payment"] == 1 and data["changed_base_payment"] == gain - 2
        assert data["truncated"] == 0
        result = report["scores"][name]["arms"]["current"]["off_literal"]
        assert result["paired"]["all"]["exact"]["neither"] == 16 - gain
        assert result[name]["delivered"]["word_errors"] == 4 - gain
        assert result[name]["all"]["word_errors"] == 48 + 4 - gain
        assert result["lexical_direction"][name]["same"] == gain
        assert report["blocked_by_arm"][name]["current"] == []


def test_unseen_control_labels_do_not_drive_selection_but_veto_the_arm(report):
    for name, gain in (("position", 1), ("evidence", 0)):
        changes = report["changes"][name]["observe"]["controls"]
        assert changes["changed"] == changes["control_as_request_gained"] == gain
        group = report["scores"][name]["strata"]["observe"]["category"]["negated"]
        assert group["paired"]["delivered"]["lexical_risk"]["gained"] == gain
        assert report["changes"][name]["current"]["controls"]["lost_marker"] == 0
    assert report["changes"]["wla2"]["current"]["controls"]["lost_marker"] == 1
    assert report["blocked_by_arm"]["position"]["observe"] == [
        "changed_control",
        "new_control_exposure",
    ]
    assert report["blocked_by_arm"]["evidence"]["observe"] == []


def test_partial_exact_does_not_mask_no_gain_or_wrong_direction_in_another_arm(report):
    for name in lab.FILTERS:
        changes = report["changes"][name]["veto"]["off_literal"]
        assert (
            changes["partial"]
            == changes["partial_changed"]
            == changes["partial_exact"]
            == 1
        )
        assert changes["complete_gained"] == 0
        reasons = report["blocked_by_arm"][name]
        assert reasons["veto"] == [
            "new_wrong_direction",
            "no_gain_complete_off_literal",
            "no_gain_complete_requests",
        ]
        assert report["blocked_by"][name] == sorted(set().union(*reasons.values()))
    assert report["synthetic_only"] and not report["production_authorized_by_report"]
    assert (
        not report["independent_validation"] and not report["physical_actions_measured"]
    )
    payload = encode(report)
    for canary in (b"CANARY", b"blind-", b"Nexa", b"apag"):
        assert canary not in payload


def test_a_broken_filter_cannot_hide_losses_under_net_improvements(
    fixture, monkeypatch
):
    bank, readings = fixture
    readings = deepcopy(readings)
    # A faulty filter that always takes WLA2 would newly discard a cancellation,
    # select a truncated output and reverse an exact on while gaining three
    # net exact requests. Check the independent vetoes on this arm in isolation.
    i = bank.slots["current"]["blind-40-004-0"]
    readings["wla2"][i] = ("Apagá el escritorio", True)
    tables = deepcopy(bank.batch[2])
    row = next(r for r in tables["current"] if r["id"] == "blind-40-004-0")
    row["reads"][0]["text"] = ON
    bank = replace(bank, batch=(*bank.batch[:2], tables))
    monkeypatch.setattr(
        lab, "_select", lambda first, base, left, right: (right[0], first)
    )
    out = lab.summarize(bank, readings)
    requests = out["scores"]["position"]["arms"]["current"]["requests"]
    assert requests["paired"]["delivered"]["exact"]["gained"] == 4
    assert requests["paired"]["delivered"]["exact"]["lost"] == 1
    assert {
        "lost_exact",
        "truncated",
        "lost_marker",
        "changed_direction",
        "changed_address",
        "changed_target",
        "new_control_exposure",
        "changed_control",
        "new_wrong_direction",
    } <= set(out["blocked_by_arm"]["position"]["current"])


def test_no_publications_and_missed_zones_do_not_create_positive_evidence(fixture):
    cases = fixture[0].batch[0]
    runs, tables = {}, {}
    for arm in lab.score.live.ARMS:
        runs[arm], tables[arm] = _stream(
            cases, {} if arm == "current" else {FIRST: (PAY, OFF)}
        )
    for arm in ("observe", "veto"):
        runs[arm][FIRST]["clips"][0].update(start=51 * S, end=98 * S)
    bank = granite_inputs.Bank(
        (cases, runs, tables),
        [],
        ["a" * 64],
        {"current": {}, "observe": {FIRST: 0}, "veto": {FIRST: 0}},
        [],
    )
    out = lab.summarize(bank, {r: ((OFF, True),) for r in lab.READERS})
    for name in lab.FILTERS:
        changes = out["changes"][name]
        assert not any(changes["current"]["all"].values())
        assert changes["observe"]["requests"]["missed_exact"] == 1
        assert changes["observe"]["requests"]["complete_gained"] == 0
        reasons = out["blocked_by_arm"][name]
        assert reasons["current"] == [
            "no_gain_complete_off_literal",
            "no_gain_complete_requests",
            "no_gain_delivered_off_literal",
            "no_gain_delivered_requests",
        ]
        assert reasons["observe"] == reasons["veto"] == reasons["current"][:2]


def test_slot_and_reader_substitutions_fail_closed_without_echo(fixture):
    bank, readings = fixture
    # Reuse the independently checked acquisition across deliberately corrupt
    # decoder tables. No per-reading check is mocked.
    validated = lab.score._prepare(*bank.batch)
    with patch.object(lab.score, "_prepare", return_value=validated):

        def rejects(subject, columns):
            with pytest.raises(Invalid, match="^wla3_score$"):
                lab.summarize(subject, columns)

        for series in (
            readings["wla2"][1:],
            readings["wla2"] * 2,
            *(
                [pair, *readings["wla2"][1:]]
                for pair in (
                    ("CANARY", 1),
                    ("x", None),
                    (b"CANARY", True),
                    ("x", True, False),
                    ("x" * 4097, True),
                    ("CANARY\0", True),
                )
            ),
        ):
            rejects(bank, readings | {"wla2": series})
        rejects(bank, readings | {"extra": readings["base"]})
        rejects(bank, {k: readings[k] for k in ("base", "wla1")})
        rejects(replace(bank, keys=bank.keys + ["b" * 64]), readings)
        rejects(replace(bank, keys=[bank.keys[1], *bank.keys[1:]]), readings)
        for arm, key, wrong in (
            ("current", FIRST, False),
            ("current", FIRST, 1),
            ("observe", FIRST, len(bank.keys)),
            ("veto", PART, bank.slots["current"][PART]),
        ):
            slots = deepcopy(bank.slots)
            slots[arm][key] = wrong
            rejects(replace(bank, slots=slots), readings)
        slots = deepcopy(bank.slots)
        del slots["current"][FIRST]
        rejects(replace(bank, slots=slots), readings)

"""BA14. Independent expectations for the Python side of the differential."""

import hashlib
import json
from collections import Counter

import pytest

import bridge_formulas
import bridge_preflight
import live_parity as parity


@pytest.fixture(scope="module")
def exchange():
    return parity.rows()


def test_unique_bounded_reproducible_exchange(exchange):
    assert type(exchange) is list and len(exchange) == 56_011
    assert all(type(row) is list and len(row) == 2 for row in exchange)
    texts = [text for text, _ in exchange]
    assert all(type(text) is str and len(text.encode()) <= 1024 for text in texts)
    assert texts == sorted(set(texts))
    assert Counter(label for _, label in exchange) == {
        "off": 4285,
        "on": 9864,
        "room_off": 816,
        "room_on": 1892,
        "time": 15_750,
        "state": 360,
        "temperature": 72,
        "yellow": 108,
        "forty": 54,
        None: 22_810,
    }
    raw = json.dumps(exchange, ensure_ascii=False, separators=(",", ":")).encode()
    assert len(raw) == 3_021_426 < 32 * 1024**2
    assert hashlib.sha256(raw).hexdigest() == (
        "8420aea5dc4ed61a070cf3b395ea23f585a7ca727d8bf639e1be9ab5210f8559"
    )
    other = parity.rows()
    assert other == exchange
    other[0][1] = "changed"
    assert exchange[0] == ["", None]


def test_distinct_bodies_and_expected_decisions_by_historical_domain(exchange):
    # Counts from products in BA4/5/7, independent of the regexes under test.
    bodies = {
        ("ba4.switch", "off"): 40,
        ("ba4.switch", "on"): 90,
        ("ba4.query", "state"): 40,
        ("ba4.query", "temperature"): 8,
        ("ba4.query", "time"): 8,
        ("ba5.group", "room_off"): 16,
        ("ba5.group", "room_on"): 36,
        ("ba5.setting", "yellow"): 4,
        ("ba5.setting", "forty"): 6,
        ("ba7.switch", "off"): 320,
        ("ba7.switch", "on"): 720,
        ("ba7.group", "room_off"): 96,
        ("ba7.group", "room_on"): 224,
        ("ba7.wish", "off"): 108,
        ("ba7.wish", "on"): 270,
        ("ba7.modal", "off"): 8,
        ("ba7.modal", "on"): 16,
        ("ba7.clock", "time"): 1742,
        ("ba7.color", "yellow"): 8,
    }
    forms = list(parity._forms())
    assert Counter((d, label) for d, label, _ in forms) == bodies
    assert len({body for _, _, body in forms}) == len(forms) == 3760
    actual = dict(exchange)
    checked = set()
    for domain, label, body in forms:
        variants = list(parity._surfaces(domain, body))
        # Two extra exclamation pairs are vetoed only on courteous groups.
        assert len(variants) == 14
        assert sum(valid for _, valid in variants) == (
            7 if domain == "ba7.group" else 9
        )
        for text, valid in variants:
            assert text not in checked
            checked.add(text)
            expected = label if valid else None
            assert actual[text] == expected
            assert bridge_preflight.literal(text) == (
                expected if domain.startswith("ba4.") else None
            )
            assert bridge_formulas.literal(text) == (
                None if domain.startswith("ba7.") else expected
            )

    attacks = set(parity._attacks())
    assert len(attacks - checked) == 3369
    assert all(actual[text] is None for text in attacks)
    # Only the two transport boundary cases remain.
    edge = set(actual) - checked - attacks
    assert len(edge) == 2 and all(len(text.encode()) == 1024 for text in edge)
    assert {("\t" in text, actual[text]) for text in edge} == {
        (False, "off"),
        (True, None),
    }


def test_paired_witnesses_for_exception_rules_and_negative_controls(exchange):
    actual = dict(exchange)
    for accepted, label, rejected in (
        ("porfa, apagame la luz", "off", "porfa, apagame el hall"),
        ("apagame el hall, porfa", "room_off", "¡apagame el hall, porfa!"),
        ("¡apagame el hall!", "room_off", "apagame el hall?"),
        ("por favor, prendé el hall", "room_on", "prendé la hall"),
        ("quiero que apagués la luz", "off", "quiero que no apagues la luz"),
        ("podrías apagar la luz", "off", "podrias apagar la luz"),
        ("podés prender la luz", "on", "podés no prender la luz"),
        ("podrias decirme la hora", "time", "por favor decime la hora"),
        ("¿qué hora es?", "time", "¿qué hora es"),
        ("qué hora es?", "time", "qué hora es??"),
        ("poné la luz al 40 %", "forty", "poné la luz al 40%"),
        ("poné la luz al 40 %", "forty", "poné la luz al 40\u00a0%"),
        ("poneme amarillas las luces", "yellow", "poneme la luz amarilla"),
        ("cómo están las luces del living", "state", "cómo está la luz, por favor"),
        ("cuántos grados hace afuera", "temperature", "porfa qué temperatura hace"),
        ("apagá la luz del hall", "off", "apaga\u0301 la luz del hall"),
        ("apagá el escritorio", "room_off", "apagá el escritorio y qué hora es"),
        ("porfa, apagá la luz", "off", "porfa, apagá la luz, no"),
        ("encendé las luces, por favor", "on", "«encendé las luces, por favor»"),
    ):
        assert actual["Nexa, " + accepted] == label
        assert actual["Nexa, " + rejected] is None
    for text in (
        "Ne\u0445a, qué hora es",
        "Nexa,\nqué hora es",
        "Nexa, qué hora es\x00",
        "Nexa, qué hora es. Nexa, apagá el escritorio",
        "Dijo Nexa, apagá el escritorio.",
        "Nexa, si apagá el escritorio",
    ):
        assert actual[text] is None

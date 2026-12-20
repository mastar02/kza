"""FT59-M. Synthetic BA1 metadata and invented transcripts, no audio or models."""

from collections import Counter

import pytest

import delivery_words as words
from experiment import Invalid
from hybrid_run import encode, sha
import journey_inputs as journey
import test_transfer_score as fixtures


matrix = fixtures.matrix
F = words.FRAME
OFF = fixtures.OFF


def _columns(texts):
    def col(engine):
        return {
            k: dict(text=t, status="ok", tokens=1 if engine == "q17" else None)
            for k, t in texts.items()
        }

    return {name: (col(name), col(name)) for name in words.NAMES}


@pytest.fixture(scope="module")
def batch(matrix):
    remaining = Counter(reference=44, variant=88, control=180)
    ledger, submitted, segments = {}, {}, {}
    views = {"short": [], "pause": []}
    literal = [
        k
        for k, c in matrix.items()
        if c["goal"] == "f02" and c["cohort"] == "reference"
    ]
    assert len(literal) == 6
    # All six literal references delivered, regardless of the order in the grid.
    remaining["reference"] -= 6
    for k, c in matrix.items():
        ledger[k] = None
        if k in literal or remaining[c["cohort"]]:
            if k not in literal:
                remaining[c["cohort"]] -= 1
            start = (37 if k == literal[0] else 29) * F
            end = 68 * F
            key = sha(encode([k, start, end]))
            submitted[key] = c["text"]
            ledger[k] = dict(
                key=key,
                kind=5 if k == literal[0] else 1,
                begin=start,
                end=end,
                complete=start <= c["onset"] and c["end"] <= end,
                leading_cut=k == literal[1],
                ambiguous=k == literal[2],
            )
        for name, start, end in (("short", 27, 58), ("pause", 24, 70)):
            parts = []
            if c["request"] and not (name == "short" and k == literal[5]):
                for a, b in (
                    [(start, end), (72, 80)]
                    if name == "short" and k == literal[0]
                    else [(start, end)]
                ):
                    key = sha(encode([k, a * F, b * F]))
                    segments[key] = c["text"]
                    parts.append(
                        dict(start=a * F, end=b * F, key=key, closed=name == "pause")
                    )
            views[name].append(parts)
    return matrix, ledger, views, _columns(submitted), _columns(segments)


@pytest.fixture
def inputs(batch, monkeypatch):
    monkeypatch.setattr(journey, "MATRIX", fixtures.FAKE)
    # Edits to single test rows are made by replacing their dictionaries.
    cases, ledger, views, native, readings = batch

    def copy(cols):
        return {k: (a.copy(), b.copy()) for k, (a, b) in cols.items()}

    return (
        cases.copy(),
        ledger.copy(),
        {k: v.copy() for k, v in views.items()},
        copy(native),
        copy(readings),
    )


def _literal(cases):
    return [
        (i, k)
        for i, (k, c) in enumerate(cases.items())
        if c["goal"] == "f02" and c["cohort"] == "reference"
    ]


def test_all_six_engines_without_text_or_replica_pooling(inputs):
    cases, ledger, views, native, readings = inputs
    [(i, k), (_, second), *_] = _literal(cases)
    a = native["rnnte"][0]
    b = readings["rnnte"][0]
    a[ledger[second]["key"]] = dict(text="Nexa, la luz", status="ok", tokens=None)
    first, later = views["short"][i]
    b[first["key"]] = dict(text="Nexa, la luz", status="ok", tokens=None)
    assert b[later["key"]]["text"] == OFF
    readings["nano"][1][views["pause"][i][0]["key"]] = dict(
        text=fixtures.PRIVATE, status="ok", tokens=None
    )
    out = words.report(*inputs)
    raw = encode(out)
    assert len(raw) < 16 * 1024 * 1024
    for private in [k, first["key"], fixtures.PRIVATE, OFF, "Nexa", ledger[k]["key"]]:
        assert private.encode() not in raw
    assert out["waves"] == 1204 and out["published"] == 312 and out["synthetic_only"]
    for flag in (
        "production_authorized_by_report",
        "independent_validation",
        "physical_actions_measured",
    ):
        assert out[flag] is False
    assert len(out["engines"]) == 6
    for orders in out["engines"].values():
        assert orders.keys() == {"forward", "reverse"}
        for side in orders.values():
            assert side["all"]["n"] == 1204
            assert side["request"]["n"] == 222
            assert side["control"]["n"] == 982
            assert side["other_request"]["n"] == 76
            assert side["control"]["native"]["status"]["ok"] == 180
            assert "verb" not in side["control"]["native"]
            assert side["light"]["n"] == 146
            assert side["light/switch"]["n"] == 110
            assert (
                side["light/room_modifier"]["pause"]["presence"]["desk_word"]
                == side["light/room_modifier"]["n"]
                > 0
            )
            assert (
                side["f06"]["pause"]["presence"]["yellow_word"]
                == side["f06"]["n"]
                == 20
            )
            assert (
                side["f07"]["pause"]["presence"]["forty_word"] == side["f07"]["n"] == 16
            )
            assert side["desk_off_literal"]["n"] == side["off_literal"]["n"] == 6
            assert side["light/leading_cut"]["n"] == side["light/ambiguous"]["n"] == 1
            assert sum(side[f"f{i:02}"]["n"] for i in range(1, 8)) == 146
            assert (
                sum(side["light/" + s]["n"] for s in ("complete", "partial", "absent"))
                == 146
            )
            for g in side.values():
                for v in ("native", "short", "pause"):
                    assert sum(g[v]["status"].values()) == g["n"]
                for pair in g["paired"].values():
                    assert sum(pair["status"].values()) == g["n"]
                    for counts in pair.get("presence", {}).values():
                        assert sum(counts.values()) == pair["common"]

    r = out["engines"]["rnnte"]
    forward = r["forward"]["off_literal"]
    assert forward["short"]["one_omission"] == {"verb": 1}
    pair = forward["paired"]["native_to_short"]
    assert pair["common"] == 5 and pair["status"]["ok_to_absent"] == 1
    assert pair["verb"]["exact_to_absent"] == pair["verb"]["absent_to_exact"] == 1
    assert pair["presence"]["verb_word"]["gained"] == 1
    assert pair["presence"]["verb_word"]["lost"] == 1
    assert r["reverse"]["off_literal"]["native"]["verb"] == {"exact": 6}
    assert (
        r["forward"]["light/partial"]["paired"]["native_to_short"]["presence"][
            "verb_word"
        ]["lost"]
        == 1
    )


def test_unusable_evidence_does_not_count_as_changed_words(inputs):
    cases, _, views, _, readings = inputs
    col = readings["q17"][1]
    for (i, _), item in zip(
        _literal(cases)[:3],
        [
            dict(status="truncated", tokens=64, text=OFF),
            dict(status="empty", tokens=1, text=""),
            dict(status="ok", tokens=1, text="..."),
        ],
        strict=True,
    ):
        col[views["short"][i][0]["key"]] = item
    out = words.report(*inputs)["engines"]["q17"]["reverse"]
    g = out["off_literal"]
    assert g["short"]["status"] == dict(
        absent=1, truncated=1, empty=1, no_words=1, ok=2
    )
    assert g["short"]["verb"] == {"exact": 2}
    p = g["paired"]["short_to_pause"]
    assert p["common"] == 2 and p["presence"]["verb_word"] == dict(
        both=2, neither=0, lost=0, gained=0
    )
    assert p["status"] == dict(
        absent_to_ok=1, truncated_to_ok=1, empty_to_ok=1, no_words_to_ok=1, ok_to_ok=2
    )
    assert out["light/absent"]["n"] > 0
    assert not out["light/absent"]["paired"]["native_to_pause"]["common"]


@pytest.mark.parametrize(
    "text,verb,name",
    [
        ("NEXA. APAGA la luz", "exact", "initial"),
        ("Nexa, apagar la luz", "same_direction", "initial"),
        ("Anexa, prendé la luz", "opposite", "alias"),
        ("Alexa, pagá la luz", "payment", "alias"),
        ("Nexo, apagale la luz", "neighbor", "alias"),
        ("Aprende la luz, Nexa", "neighbor", "later"),
        ("Nexa, apagó la luz", "other", "initial"),
        ("Nexa, la luz", "absent", "initial"),
        ("La luz", "absent", "missing"),
        ("Nexa, apagá, prendé la luz", "ambiguous", "initial"),
        ("Nexa apagá, pagá la luz", "ambiguous", "initial"),
        ("Nexa apagá apagá la luz", "ambiguous", "initial"),
    ],
)
def test_bounded_lexical_markers(text, verb, name):
    obs = words._observe(
        dict(goal="f02", expected="off", text=OFF), dict(status="ok", text=text)
    )
    assert obs.parts["verb"] == verb and obs.parts["name"] == name
    assert ("same_direction" in obs.flags) == (verb in {"same_direction", "exact"})
    assert ("initial_name" in obs.flags) == (name == "initial")


def test_questions_negation_and_quotation_do_not_erase_the_observed_word():
    obs = words._observe(
        dict(goal="f02", expected="off", text=OFF),
        dict(status="ok", text="¿«Nexa, apagá la luz»? No, cancelá."),
    )
    assert {
        "through_verb",
        "verb_word",
        "question",
        "quote",
        "negative",
        "cancel",
    } <= obs.flags
    assert obs.parts["first_difference"] == "extra" and "one_omission" not in obs.parts


@pytest.mark.parametrize(
    "text,role",
    [
        ("Apagá la luz", "name"),
        ("Nexa, la luz", "verb"),
        ("Nexa apagá luz", "article"),
        ("Nexa apagá la", "noun"),
    ],
)
def test_single_missing_word_needs_unchanged_remainder(text, role):
    case = dict(goal="f02", expected="off", text=OFF)
    seen = words._observe(case, dict(status="ok", text=text))
    assert seen.parts["first_difference"] == seen.parts["one_omission"] == role
    multiple = words._observe(case, dict(status="ok", text=text + " recién"))
    assert "one_omission" not in multiple.parts


def test_distinguish_room_from_plan_and_setting():
    for goal, expected, reference, text, role in [
        ("f04", "room_off", fixtures.ROOM, "Nexa apagá el", "noun"),
        ("f02", "off", OFF + " del escritorio", OFF + " del", "room"),
        ("f06", "yellow", "Nexa poné la luz amarilla", "Nexa poné la luz", "value"),
    ]:
        obs = words._observe(
            dict(goal=goal, expected=expected, text=reference),
            dict(status="ok", text=text),
        )
        assert obs.parts["one_omission"] == role
    obs = words._observe(
        dict(
            goal="f07",
            expected="forty",
            text="Nexa, dejá la luz al cuarenta por ciento",
        ),
        dict(status="ok", text="Nexa deja la luz al 40%"),
    )
    assert "first_difference" not in obs.parts and "same_direction" not in obs.flags
    obs = words._observe(
        dict(goal="f02", expected="off", text=OFF),
        dict(status="ok", text="Nexa paga la luz"),
    )
    assert obs.parts["one_substitution"] == "verb"


@pytest.mark.parametrize(
    "field,value",
    [
        ("kind", True),
        ("kind", 3),
        ("begin", 0.0),
        ("begin", 1),
        ("end", 800 * F),
        ("complete", True),
        ("complete", 0),
        ("leading_cut", 0),
        ("ambiguous", 1),
        ("key", "bad"),
        ("extra", 0),
    ],
)
def test_ledger_invariants(inputs, field, value):
    cases, ledger, *_ = inputs
    _, k = _literal(cases)[0]
    ledger[k] = dict(ledger[k], **{field: value})
    with pytest.raises(Invalid):
        words.report(*inputs)


@pytest.mark.parametrize(
    "fault",
    [
        "foreign_case",
        "reordered",
        "missing_case",
        "missing_publication",
        "missing_engine",
        "missing_reverse",
        "native_extra",
        "native_drift",
        "missing_view",
        "empty_grid",
        "boolean",
        "overlap",
        "extra_read",
        "missing_unused",
        "non_q17_tokens",
        "truncated_early",
        "faked_empty",
        "alias_length",
        "alias_native_position",
        "alias_interval",
    ],
)
def test_invalid_inventory_or_read_does_not_become_word_loss(inputs, fault):
    cases, ledger, views, native, readings = inputs
    i, k = _literal(cases)[0]
    entry = ledger[k]
    key = entry["key"]
    first, later = views["short"][i]
    cut = first["key"]
    if fault == "foreign_case":
        cases[k] = dict(cases[k], goal="f04")
    elif fault == "reordered":
        first_key = next(iter(ledger))
        ledger[first_key] = ledger.pop(first_key)
    elif fault == "missing_case":
        ledger.pop(k)
    elif fault == "missing_publication":
        ledger[k] = None
        for pair in native.values():
            for col in pair:
                col.pop(key)
    elif fault == "missing_engine":
        readings.pop("ctces")
    elif fault == "missing_reverse":
        native["cohere"] = native["cohere"][:1]
    elif fault == "native_extra":
        native["rnnte"][1][cut] = readings["rnnte"][1][cut]
    elif fault == "native_drift":
        native["turbo"][1][key] = dict(status="empty", tokens=None, text="")
    elif fault == "missing_view":
        views.pop("short")
    elif fault == "empty_grid":
        views["pause"].pop()
    elif fault == "boolean":
        views["short"][i] = [dict(first, closed=0), later]
    elif fault == "overlap":
        views["short"][i] = [later, first]
    elif fault == "extra_read":
        readings["nano"][1][key] = native["nano"][1][key]
    elif fault == "missing_unused":
        readings["cohere"][1].pop(later["key"])
    elif fault == "non_q17_tokens":
        readings["nano"][0][cut] = dict(status="ok", tokens=1, text=OFF)
    elif fault == "truncated_early":
        readings["q17"][1][cut] = dict(status="truncated", tokens=63, text=OFF)
    elif fault == "faked_empty":
        readings["ctces"][1][cut] = dict(status="empty", tokens=None, text=OFF)
    elif fault == "alias_interval":
        views["short"][i] = [dict(first, start=entry["begin"], end=entry["end"]), later]
    else:
        # Keep the set of reads aligned. Contradiction is in the geometry alone.
        assert fault in {"alias_length", "alias_native_position"}
        start = entry["begin"] - F
        end = entry["end"] - (F if fault == "alias_native_position" else 0)
        views["short"][i] = [dict(first, key=key, start=start, end=end), later]
        for pair in readings.values():
            for col in pair:
                col[key] = col.pop(cut)
    with pytest.raises(Invalid):
        words.report(*inputs)


def test_shared_pcm_reuses_one_key_but_not_the_original_transcript(inputs):
    cases, ledger, views, _, readings = inputs
    i, k = _literal(cases)[0]
    e = ledger[k]
    first, later = views["short"][i]
    views["short"][i] = [
        dict(first, key=e["key"], start=e["begin"], end=e["end"]),
        later,
    ]
    for cols in readings.values():
        for col in cols:
            col[e["key"]] = col.pop(first["key"])
    readings["turbo"][0][e["key"]] = dict(
        text="Mexa, pagá el escritorio", status="ok", tokens=None
    )
    out = words.report(*inputs)["engines"]["turbo"]
    pair = out["forward"]["off_literal"]["paired"]["native_to_short"]
    assert pair["name"]["initial_to_alias"] == 1
    assert pair["verb"]["exact_to_payment"] == 1
    assert pair["object"]["light_to_desk"] == 1
    assert pair["presence"]["initial_name"]["lost"] == 1
    assert out["reverse"]["off_literal"]["short"]["verb"] == {"exact": 5}

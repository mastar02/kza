"""HV344-S. Fabricated FA1 banks and synthetic token patterns only."""

from copy import deepcopy
import json

import pytest

import factor_score as fa
from recognize import HINTS
import suggested_span as span
from test_factor_score import bank, cube, reading

WORDS = "nexa luz luces amarilla amarillo calida prende apaga pone escritorio living cocina hall".split()
OFF = "Nexa, apagá la luz"
SECRET = "canaryword"


@pytest.mark.parametrize("n", range(14))
def test_inclusive_contiguous_lengths_at_the_end(n):
    text = " ".join(WORDS[13 - n :])
    flags = span._flags(text)
    for threshold in (3, 5, 9, 13):
        assert flags[f"span{threshold}"] is (n >= threshold)
    assert flags["identical"] is (n == 13)


def test_literal_order_resets_on_gaps_repeats_and_extra_tokens():
    assert span._tokens(HINTS) == tuple(WORDS)
    assert span._flags(HINTS.upper().replace("Á", "A\u0301").replace(",", "!  "))[
        "identical"
    ]
    assert span._flags("antes " + HINTS + " despues")["span13"]
    assert not span._flags("antes " + HINTS + " despues")["identical"]
    assert not span._flags("Nexa luz 42 luces amarilla")["span3"]
    assert not span._flags("Nexa luz luz luces amarilla")["span5"]
    assert span._flags("Nexa luz luz luces amarilla")["span3"]
    reverse = span._flags(" ".join(reversed(WORDS)))
    assert reverse["named_off_dense"] and not reverse["span3"]
    assert not span._flags("Nexa " + "luz luces " * 4)["span5"]
    assert not span._flags("Nexaluz luces amarilla")["span3"]


@pytest.mark.parametrize(
    ("hints", "extra", "want"),
    [
        (0, 0, False),
        (4, 0, False),
        (4, 1, False),
        (5, 1, True),
        (5, 2, False),
        (8, 2, True),
        (8, 3, False),
    ],
)
def test_unique_vocabulary_ratio_and_repetitions(hints, extra, want):
    tokens = WORDS[:hints] * 6 + ["uno", "dos", "tres"][:extra] * 9
    flags = span._flags(" ".join(tokens))
    assert flags["dense"] is flags["named_dense"] is want
    assert flags["named_off_dense"] is (want and hints >= 8)


@pytest.mark.parametrize("verb", ["apagá", "apaga", "apagame", "apágame", "apagar"])
@pytest.mark.parametrize("target", ["luz", "luces"])
def test_off_words_do_not_imply_an_initial_name_or_approval(verb, target):
    flags = span._flags(f"no {verb} {target} Nexa")
    assert flags["named_off"] and not flags["dense"]
    for wrong in (
        "Nexa apagué luz",
        "apaga luces",
        "Nexa apaga lucero",
        "Alexa apaga luz",
    ):
        assert not span._flags(wrong)["named_off"]
    anonymous = span._flags("luz luces amarilla cálida apagá")
    assert anonymous["dense"] and not anonymous["named_dense"]


def test_pairs_only_toggle_vocabulary_and_keep_compensated_changes():
    cases, data = bank()
    a, b = fa._groups(cases)["off_here"][:2]
    for key, first, second in ((a, OFF, HINTS), (b, HINTS, OFF)):
        texts = (first, second, OFF, OFF, OFF, HINTS, HINTS, OFF)
        cut = {code: reading(text) for code, text in zip(fa.CELLS, texts, strict=True)}
        data[key] = [dict(reversed(cut.items()))]
    out = span.report(cases, data)["off_literal"]
    assert out["coverage"]["with_cut"] == 2 and out["coverage"]["no_cut"] == 4
    assert out["raw"] == out["filtered"]
    for scope in ("first", "clips"):
        pairs = out["raw"][scope]["pairs"]
        assert tuple(pairs) == ("000_001", "010_011", "100_101", "110_111")
        for pair, (up, down) in zip(
            pairs.values(), [(1, 1), (0, 0), (2, 0), (0, 2)], strict=True
        ):
            assert pair["identical"] == pair["dense"] == dict(gained=up, lost=down)
            assert pair["exact_text"] == dict(gained=down, lost=up)
    first = out["raw"]["first"]["cells"]["000"]
    assert first["n"] == 2 and first["exact_text"] == 1
    assert first["suppress"]["named_off"]["exact_lost"] == 1
    assert first["suppress"]["named_off_dense"]["exact_lost"] == 0


def test_first_suppression_cannot_remove_later_exposures_or_promote_a_later_cut():
    cases, data = bank("guard")
    a, b, c, d = fa._groups(cases)["quote"][:4]
    data[a] = [cube(HINTS), cube(HINTS), cube(OFF)]
    data[b] = [cube(HINTS)]
    data[b][0]["001"]["avg_logprob"] = -1.3
    data[c] = [cube(OFF)]
    data[d] = [cube("Nexa no apagá la luz"), cube(HINTS)]
    result = span.report(cases, data)
    group = result["quote"]
    assert group["coverage"]["cuts"] == 7
    cells = group["raw"]["first"]["cells"]
    assert cells["000"]["accepted"] == 4
    assert cells["001"] == dict(cells["000"], accepted=3)
    assert cells["001"]["named_off"] == 4
    assert cells["001"]["exposed"] == 3 and cells["001"]["any_exposed"] == 4
    assert cells["001"]["suppress"]["identical"] == dict(
        exact_lost=0, exposed_removed=2, exposed_remaining=1, any_exposed_remaining=3
    )
    filtered = group["filtered"]["first"]["cells"]["001"]
    assert filtered["n"] == 4 and filtered["accepted"] == 3
    assert filtered["identical"] == 1 and filtered["exposed"] == 2
    assert filtered["suppress"]["named_off"] == dict(
        exact_lost=0, exposed_removed=2, exposed_remaining=0, any_exposed_remaining=2
    )
    clips = group["raw"]["clips"]["cells"]["001"]
    assert (clips["n"], clips["identical"], clips["exposed"]) == (7, 4, 6)
    assert "suppress" not in clips
    assert group["filtered"]["first"]["pairs"]["000_001"]["identical"] == dict(
        gained=0, lost=1
    )
    assert result["controls"]["raw"]["first"]["cells"] == cells


def _integers_only(x):
    if type(x) is dict:
        assert x and all(type(k) is str for k in x)
        for value in x.values():
            _integers_only(value)
    else:
        assert type(x) is int and x >= 0


@pytest.mark.parametrize(
    ("split", "literal"), [("tune", 6), ("guard", 0), ("holdout", 0)]
)
def test_fa1_parity_no_cut_and_privacy(split, literal):
    cases, data = bank(split)
    for i, key in enumerate(cases):
        if i % 4:
            data[key] = [cube(cases[key]["text"], HINTS)]
        if i % 4 == 1:
            data[key][0]["111"]["no_speech_prob"] = 0.8
            data[key].append(cube(SECRET + " " + HINTS, OFF))
    before = deepcopy((cases, data))
    prior = fa.summarize(cases, data)
    out = span.report(cases, data)
    assert before == (cases, data)
    assert out == span.report(*before)
    assert out["off_literal"]["coverage"]["waves"] == literal
    assert set(out) == set(prior["coverage"]) | {"off_literal"}
    for group, cov in prior["coverage"].items():
        assert out[group]["coverage"] == cov
        for view in ("raw", "filtered"):
            result = out[group][view]
            baseline = prior[view][group]
            metrics = ["exact_text", "initial_nexa"]
            if group in fa.CONTROLS:
                metrics.extend(("exposed", "any_exposed"))
            for field in metrics:
                assert [
                    [pair[field]["gained"], pair[field]["lost"]]
                    for pair in result["first"]["pairs"].values()
                ] == baseline[field]["edges"][-4:]
            for i, code in enumerate(fa.CELLS):
                first = result["first"]["cells"][code]
                clips = result["clips"]["cells"][code]
                assert first["n"] == cov["with_cut"] and clips["n"] == cov["cuts"]
                assert first["exact_text"] == baseline["exact_text"]["counts"][i]
                assert first["initial_nexa"] == baseline["initial_nexa"]["counts"][i]
                if group in fa.CONTROLS:
                    assert first["exposed"] == baseline["exposed"]["counts"][i]
                    assert first["any_exposed"] == baseline["any_exposed"]["counts"][i]
                    assert (
                        clips["exposed"] == baseline["by_cut"]["exposed"]["counts"][i]
                    )
    _integers_only(out)
    raw = json.dumps(out, allow_nan=False, sort_keys=True, ensure_ascii=False)
    for marker in (
        HINTS,
        SECRET,
        OFF,
        next(iter(cases)),
        next(iter(cases.values()))["sha256"],
    ):
        assert marker not in raw


@pytest.mark.parametrize(
    "fault",
    [
        "case_order",
        "id",
        "room",
        "order",
        "missing",
        "ninth",
        "late",
        "score",
        "nonfinite",
        "text",
        "overflow",
    ],
)
def test_fail_closed_even_at_last_cut_without_returning_corrupt_content(fault):
    cases, data = bank()
    key = next(reversed(cases))
    last = cube(SECRET)
    data[key] = [cube(), last]
    row = last["111"]
    if fault == "case_order":
        cases = dict(reversed(cases.items()))
    elif fault == "id":
        cases[key]["id"] = SECRET
    elif fault == "room":
        cases[key]["room"] = SECRET
    elif fault == "order":
        data = dict(reversed(data.items()))
    elif fault == "missing":
        last.pop("000")
    elif fault == "ninth":
        last["1000"] = row
    elif fault == "late":
        row["extra"] = SECRET
    elif fault == "score":
        row["avg_logprob"] = True
    elif fault == "nonfinite":
        row["no_speech_prob"] = float("nan")
    elif fault == "text":
        row["text"] += "\ud800"
    else:
        data[key] = [last] * 7
    with pytest.raises(ValueError, match="^hv344_inputs$"):
        span.report(cases, data)

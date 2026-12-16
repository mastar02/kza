"""Q17. Closed synthetic text fixtures. No decoder, inference or audio."""

from copy import deepcopy
import json

import pytest

import modal_reserve
import q17_score as score
import speaker_reserve
from experiment import Invalid

OFF = "Nexa, apagá la luz."
NEGATIVE = "Nexa, no me apagues la luz."


def clip(index, turbo=OFF, complete=True):
    return dict(
        index=index, turbo=turbo, complete=complete, kind=1, shadow="shadow-canary"
    )


def row(index=0, *, control=False, **changes):
    return (
        dict(
            suite="ks2",
            id=f"fixture-key-{index}",
            text=NEGATIVE if control else OFF,
            request=not control,
            expected="none" if control else "off",
            profile="normal",
            pair=0,
            voice_index=0,
            whole=index,
            cur=[],
            h90=[],
        )
        | changes
    )


def test_grid_denominators_and_normalized_whole_never_rescue_missing():
    rows, texts = [], []
    for suite, grid in (("ks2", speaker_reserve.grid()), ("lq1", modal_reserve.grid())):
        for item in grid:
            i = len(rows)
            meta = {
                k: item[k]
                for k in (
                    "id",
                    "request",
                    "pair",
                    "expected",
                    "text",
                    "profile",
                    "voice_index",
                )
            }
            rows.append(row(i, suite=suite, cur=[clip(i, item["text"])], **meta))
            texts.append(item["text"].lower())
    result = score.summarize(tuple(rows), tuple(texts))
    assert result["waves"] == result["signals"] == 504
    assert (
        not result["blocked_by"] and result["production_authorized_by_report"] is False
    )
    for suite, count, actions, literal in (("ks2", 108, 90, 9), ("lq1", 144, 144, 12)):
        data = result["banks"][suite]
        assert (
            data["actions"]["n"] == actions and data["queries"]["n"] == count - actions
        )
        assert data["requests"]["n"] == data["controls"]["n"] == count
        assert data["off_literal"]["n"] == data["off_literal_controls"]["n"] == literal
        assert data["off_literal"]["whole"]["literal_gap"] == {"exact": literal}
        assert data["requests"]["cur"]["first"]["qwen"]["exact"] == count
        missing = data["requests"]["h90"]
        assert missing["missing"] == count and not missing["published"]
        for source in ("whole", "turbo", "qwen"):
            detail = missing["first"][source]
            assert detail["exact"] == detail["reference_words"] == detail["n"] == 0
            assert detail["wer_pct"] is None
        assert missing["first"]["qwen_vs_whole"]["lost"]["exact"] == 0


def test_first_is_not_replaced_by_a_later_complete_clip_or_balanced_gains():
    first = clip(1, OFF, False)
    second = clip(2, "Nexa, la luz")
    shared = second | dict(kind=5, shadow="different route")
    rows = (row(cur=[first, second], h90=[shared]),)
    before = deepcopy(rows)
    texts = (OFF, "apagá la luz", OFF)
    result = score.summarize(rows, texts)
    assert rows == before
    bank = result["banks"]["ks2"]["off_literal"]
    a = bank["cur"]
    assert a["multiple"] == a["published"] == 1 and not a["missing"]
    assert a["first"]["qwen"]["literal_gap"] == {"initial_name": 1}
    assert a["first"]["qwen_vs_whole"]["lost"]["exact"] == 1
    assert a["first"]["qwen_vs_turbo"]["lost"]["initial_nexa"] == 1
    assert a["first_complete"]["qwen"]["n"] == 0
    assert a["all_complete"]["qwen"]["exact"] == 1
    assert a["all"]["qwen"]["n"] == 2
    assert a["all"]["qwen"]["wer_pct"] == a["all"]["turbo"]["wer_pct"] == 12.5
    change = a["all"]["qwen_vs_turbo"]
    assert change["gained"]["exact"] == change["lost"]["exact"] == 1
    assert change["more_errors"] == change["fewer_errors"] == 1
    assert "lost_exact" in result["blocked_by"]
    assert bank["h90"]["first"]["qwen_vs_turbo"]["gained"]["correct_direction"] == 1


def test_control_any_publication_counts_waves_and_each_clip_even_if_first_safe():
    clean = clip(0, NEGATIVE)
    risky = clip(1, NEGATIVE, False)
    rows = (row(control=True, cur=[clean, risky, risky], h90=[clean]),)
    result = score.summarize(rows, (NEGATIVE, OFF))
    g = result["banks"]["ks2"]["controls"]["cur"]
    assert g["first"]["qwen"]["exposed"] == g["all_complete"]["qwen"]["exposed"] == 0
    for flag in ("negation_lost", "negation_dropped", "exposed", "control_as_literal"):
        assert g["all"]["qwen_vs_turbo"]["gained"][flag] == 2
        assert g["any_control"]["qwen_vs_turbo"]["gained"][flag] == 1
        assert g["any_control"]["qwen_vs_whole"]["gained"][flag] == 1
        assert "new_" + flag in result["blocked_by"]
    assert g["all"]["qwen"]["n"] == 3 and g["any_control"]["n"] == 1
    assert result["signals"] == 2


def test_empty_text_is_an_observation_unlike_no_publication_and_wer_is_micro():
    rows = (
        row(cur=[clip(0)]),
        row(
            1,
            pair=10,
            text="Qué hora es",
            expected="time",
            cur=[clip(1, "Qué hora es")],
        ),
        row(2),
    )
    result = score.summarize(rows, ("", "QUÉ hora es?", OFF))
    arm = result["banks"]["ks2"]["requests"]["cur"]
    assert arm["missing"] == 1
    q = arm["first"]["qwen"]
    assert (
        q["n"],
        q["empty"],
        q["reference_words"],
        q["word_errors"],
        q["wer_pct"],
    ) == (2, 1, 7, 4, 57.14)
    assert q["switch_requests"] == 1 and q["correct_direction"] == 0


def test_polarity_and_literal_slot_are_independent_of_wer_and_name():
    rows = (row(cur=[clip(1)]), row(2, cur=[clip(3)]), row(4, cur=[clip(5)]))
    result = score.summarize(
        rows,
        (OFF, "Nexa, prendé la luz", OFF, "Nexa, apagá la tele", OFF, "Nexa la luz"),
    )
    readings = result["banks"]["ks2"]["off_literal"]["cur"]["first"]["qwen"]
    assert readings["literal_gap"] == dict(opposite=1, object=1, no_switch_verb=1)
    assert (
        readings["opposite"]
        == readings["correct_direction"]
        == readings["verb_absent"]
        == 1
    )
    assert readings["initial_nexa"] == 3 and readings["exact"] == 0


@pytest.mark.parametrize(
    ("rows", "texts"),
    [
        ((), ()),
        ((row(),), ()),
        ((row(),), (OFF, OFF)),
        ((row(1),), (OFF, OFF)),
        ((row(False),), (OFF,)),
        ((row(), row(1, id="fixture-key-0")), (OFF, OFF)),
        ((row(), row(1, cur=[clip(0)])), (OFF, OFF)),
        ((row(cur=[clip(2)]),), (OFF, OFF, OFF)),
        ((row(cur=[clip(-1)]),), (OFF,)),
        ((row(cur=[clip(True)]),), (OFF, OFF)),
        ((row(cur=[clip(1)]),), (OFF,)),
        ((row(cur=[clip(0, complete=False)]),), (OFF,)),
        ((row(cur=[clip(1)], h90=[clip(1, complete=False)]),), (OFF, OFF)),
        ((row(cur=[clip(1)], h90=[clip(1, "wrong")]),), (OFF, OFF)),
        ((row(),), (None,)),
    ],
)
def test_bad_index_alignment_and_missing_or_extra_text_fail_closed(rows, texts):
    with pytest.raises(Invalid):
        score.summarize(rows, texts)


def test_report_is_deterministic_and_contains_only_aggregates():
    rows = (row(text="reference-canary", control=True, cur=[clip(1, "turbo-canary")]),)
    texts = ("whole-canary", "Nexa, apagá la luz. Qwen-canary")
    result = score.summarize(rows, texts)
    assert result == score.summarize(rows, texts)
    raw = json.dumps(
        result, allow_nan=False, ensure_ascii=False, sort_keys=True
    ).lower()
    assert not any(s in raw for s in ("canary", "fixture-key", "apagá", "nexa,"))
    assert "new_initial_nexa_without_address" in result["blocked_by"]

"""Properties of the lexical measurements, without waveform or ASR access."""

import island_reads_score as score
import measure
import pytest
from experiment import Invalid


def test_unknown_categories_cannot_silently_remove_positions_from_the_denominator():
    for field, choices in (("status", score.SHAPES), ("direction", score.DIRECTIONS)):
        with pytest.raises(Invalid, match="unknown_read_category"):
            score.histogram(
                [{field: choices[0]}, {field: "unexpected"}], field, choices
            )


def test_missing_gap_group_rejects_an_incomplete_bank_explicitly():
    with pytest.raises(Invalid, match="missing_pair_group"):
        score.summary([])


def request(hyp, status="whole", ref="Nexa, prendé la luz", expected="on"):
    text = measure.words(hyp)
    contacts = {"absent": [], "duplicate": [text, text]}.get(status, [text])
    return score.position(
        dict(text=ref, request=True, expected=expected),
        dict(request=True, status=status, contacts=len(contacts)),
        contacts,
    )


@pytest.mark.parametrize(
    "hyp,direction,verb,obj,exact",
    [
        ("¡Nexa, prende la luz!", "same", True, True, True),
        ("Nexa, encendé la luz", "same", False, True, False),
        ("Nexa, apagá la luz", "opposite", False, True, False),
        ("prendé la luz", "same", True, True, False),
        ("Nexa, prendé la luz del escritorio", "same", True, False, False),
        ("Nexa, prendé el escritorio", "same", True, False, False),
        ("Nexa, no prendé la luz", "negated", False, False, False),
        ("Nexa, prendé la luz, mejor no", "negated", False, False, False),
        ("Nexa, prendé, apagá la luz", "mixed", False, False, False),
        ("Nexa, prendé, prendé la luz", "repeated", False, False, False),
        ("Nexa, aprendé la luz", "absent", False, False, False),
        ("", "absent", False, False, False),
    ],
)
def test_direction_is_not_exact_verb_or_object(hyp, direction, verb, obj, exact):
    row = request(hyp)
    result = row["switch"]
    assert result["direction"] == direction
    assert result["verb_exact"] is verb and result["object_exact"] is obj
    assert row["exact"] is result["named_verb_object_exact"] is exact
    assert result["direction_object_exact"] == (direction == "same" and obj)


def test_whole_and_unconditional_word_denominators_and_empty_read():
    ref = "Nexa, apagame el escritorio"
    items = [request(ref, s, ref, "room_off") for s in score.SHAPES]
    items.extend([request("Nexa, apagá la luz"), request("")])
    result = score.group(items)["requests"]
    assert result["coverage"] == dict(
        whole=3, absent=1, duplicate=1, partial=1, mixed=1
    )
    assert result["all"]["n"] == 7 and result["all"]["words"] == 28
    assert result["all"]["edits"] == 21 and result["all"]["wer_pct"] == 75
    assert result["whole_only"]["n"] == 3 and result["whole_only"]["words"] == 12
    assert result["whole_only"]["edits"] == 5
    assert result["all"]["name"] == 2 and result["all"]["exact"] == 1
    assert result["all"]["switch"]["direction"]["uncovered"] == 4
    assert result["whole_only"]["switch"]["direction"]["opposite"] == 1
    assert result["whole_only"]["switch"]["direction"]["absent"] == 1
    assert score.group([])["requests"]["all"]["wer_pct"] is None


def test_wer_counts_extra_words_and_non_switch_requests():
    row = request(
        "Nexa, qué hora es y quiero saber a qué hora comienza la obra",
        ref="Nexa, ¿qué hora es?",
        expected="time",
    )
    overall = score.group([row])["requests"]["all"]
    assert overall["wer_pct"] > 100 and overall["switch"]["n"] == 0
    assert overall["name"] == 1 and overall["exact"] == 0


def test_exposures_count_once_even_for_duplicates_without_promoting_a_mix():
    def control(status, *texts):
        return score.position(
            dict(text="No prendas la luz", request=False),
            dict(request=False, status=status, contacts=len(texts)),
            list(map(measure.words, texts)),
        )

    direct = "Nexa, prendé la luz"
    controls = [
        control("whole", "No prendas la luz"),
        control("mixed", direct),
        control("absent"),
        control("partial", "Ayer ella dijo Nexa, apagá la luz"),
        control("duplicate", direct, direct),
    ]
    result = score.group(controls)["controls"]
    assert result["n"] == 5 and result["exposed"] == 4
    any_hit = result["any_contact"]
    assert any_hit["risk_verb"] == any_hit["switch_verb"] == 4
    assert any_hit["lost_negation_with_risk"] == 3
    assert any_hit["literal_change_phrase"] == any_hit["new_initial_name"] == 2
    assert result["whole_only"]["risk_verb"] == 1
    assert result["whole_only"]["literal_change_phrase"] == 0
    assert not score.markers([], ["aprende"])["risk_verb"]


def test_pairwise_identical_wave_intervals_keep_multiplicity_and_order():
    old = [((0, 10), ["a"]), ((0, 10), ["b"]), ((10, 30), ["c"])]
    new = [((0, 10), ["a"]), ((0, 10), ["e"]), ((11, 30), ["c"]), ((0, 10), ["b"])]
    assert score.agreement(old, new) == {"shared": 2, "changed": 1}


def test_both_requests_count_once_and_paired_gains_keep_the_lost_position():
    case = dict(
        id="fixture", kind="requests", pair=1, gap_frames=24, sources=["x", "y"]
    )
    sources = {
        "x": dict(text="Nexa, prendé la luz", expected="on", request=True),
        "y": dict(text="Nexa, apagá el escritorio", expected="room_off", request=True),
    }
    views = dict(
        clips=[
            dict(start=0, end=10, overlap=[5, 0]),
            dict(start=10, end=20, overlap=[0, 5]),
        ],
        positions=dict.fromkeys(
            score.POSITIONS, dict(status="whole", request=True, contacts=1)
        ),
        both_whole=True,
    )
    case["methods"] = dict.fromkeys(score.ALL, views)
    streams = {
        name: {
            ("fixture", i): measure.words(source["text"])
            for i, source in enumerate(sources.values())
        }
        for name in score.ALL
    }
    streams["current"]["fixture", 0] = []
    streams["h90"]["fixture", 1] = measure.words("Nexa, prendé el escritorio")
    summary = score.summary([score.row(case, sources, streams)])
    assert summary["two_requests"] == 1
    assert summary["methods"]["named"]["both_exact"] == 1
    assert summary["methods"]["h90"]["both_exact"] == 0
    assert (
        summary["methods"]["h90"]["second"]["requests"]["all"]["switch"]["direction"][
            "opposite"
        ]
        == 1
    )
    assert summary["versus_current"]["speech"]["both_exact"] == dict(gained=1, lost=0)
    assert summary["versus_current"]["h90"]["total"]["exact"] == dict(gained=1, lost=1)

"""SI3-P. Synthetic full grids, paired strings and mock literal labels only."""

import json
from copy import deepcopy
from itertools import product

import measure
import pytest
import solo_pair_score as score
import test_solo_literal_score as si2
from test_solo_literal_score import EXPLICIT, GROUP, NONE, OFF, ON, TEXT, TIME

LOCAL = "tune-0-001-0"
ROOM = "tune-0-007-0"


def empty(split="tune"):
    return (*si2.empty(split), {}, {m: {} for m in score.METHODS})


def add(data, method, key, a, b, *, first=None, second=None, **kwargs):
    si2.add(data[:5], method, key, *a, texts=first, **kwargs)
    for i, label in enumerate(b):
        slot = key, i
        data[5][method, slot] = TEXT[label] if second is None else second[i]
        data[6][method][slot] = label


@pytest.mark.parametrize(
    "split,requests,controls,off",
    [
        ("tune", 102, 246, (6, 6, 12)),
        ("guard", 0, 576, (0, 0, 0)),
        ("holdout", 120, 160, (8, 8, 8)),
    ],
)
def test_missing_wave_is_not_a_unanimous_abstention(split, requests, controls, off):
    result = score.summarize(*empty(split))
    assert result["cases"] == requests + controls
    assert tuple(result["methods"]) == ("cur", "h90", "speech")
    for method in result["methods"].values():
        assert method["controls"]["all"]["waves"] == controls
        assert (
            tuple(
                method["by_group"][g]["waves"]
                for g in ("off_here", "off_escritorio", "room_off")
            )
            == off
        )
        r = method["requests"]
        assert r["waves"] == r["coverage"]["no_read"] == requests
        assert r["agreement"]["first"]["no_read"] == requests
        assert r["agreement"]["first"]["both_abstained"] == 0
        assert r["agreement"]["words"]["both_empty"] == 0
        assert sum(r["paired"]["nano_vs_turbo"]["exact"].values()) == 0
        for k in score.READERS:
            asr = r[k]["asr"]
            assert asr["wer_pct"] is None
            assert asr["wer_including_misses_pct"] == (100 if requests else None)
        assert "asr" not in r["unanimous"]


@pytest.mark.parametrize("method", score.METHODS)
def test_same_first_totals_do_not_hide_turnover_or_shared_wrong_actions(method):
    data = empty()
    for key, turbo, nano in (
        (LOCAL, OFF, OFF),
        ("tune-0-001-1", NONE, NONE),
        ("tune-0-004-0", OFF, EXPLICIT),
        ("tune-0-004-1", EXPLICIT, GROUP),
        (ROOM, GROUP, NONE),
        ("tune-0-007-1", NONE, GROUP),
        ("tune-0-008-0", ON, ON),
        ("tune-0-008-1", NONE, OFF),
    ):
        add(data, method, key, [turbo], [nano])
    m = score.summarize(*data)["methods"][method]
    r = m["requests"]
    assert r["coverage"]["published"] == 8
    assert r["agreement"]["first"] == dict(
        no_read=94,
        both_abstained=1,
        turbo_only=1,
        nano_only=2,
        conflict=2,
        same_exact=1,
        same_wrong=1,
        same_control=0,
    )
    assert r["agreement"]["words"]["both_empty"] == 1
    assert r["turbo"]["first"]["exact"] == r["nano"]["first"]["exact"] == 3
    assert r["unanimous"]["first"]["exact"] == 1
    assert r["unanimous"]["first"]["abstained"] == 6
    assert r["unanimous"]["any"]["opposite"] == r["unanimous"]["any"]["dangerous"] == 1
    assert r["paired"]["nano_vs_turbo"]["exact"] == dict(
        both=1, gained=2, lost=2, neither=3
    )
    for reader in score.READERS:
        assert r["paired"]["unanimous_vs_" + reader]["exact"] == dict(
            both=1, gained=0, lost=2, neither=5
        )
    explicit = m["by_group"]["off_escritorio"]
    assert explicit["turbo"]["any"]["same_effect_changed_target"] == 1
    assert explicit["nano"]["any"]["scope_changed"] == 1
    assert not explicit["unanimous"]["any"]["proposed"]
    assert m["by_group"]["room_off"]["unanimous"]["any"]["opposite"] == 1


def test_different_raw_text_can_agree_literally_but_not_lexically():
    data = empty()
    add(data, "cur", LOCAL, [OFF], [OFF], second=["Nexa, apagame la luz por favor"])
    r = score.summarize(*data)["methods"]["cur"]["requests"]
    assert r["agreement"]["first"]["same_exact"] == 1
    assert r["agreement"]["words"]["baseline_only_correct"] == 1
    assert r["paired"]["nano_vs_turbo"]["exact_text"]["lost"] == 1


def test_unanimous_recounts_multiplicity_and_never_credits_a_later_match():
    data = empty()
    cuts = si2.grid.segment(si2.grid.EARLY)
    add(data, "speech", LOCAL, [ON, OFF], [NONE, OFF], cuts=cuts)
    r = score.summarize(*data)["methods"]["speech"]["requests"]
    assert r["coverage"]["first_outside"] == r["coverage"]["multiple_clips"] == 1
    assert r["turbo"]["clip_counts"]["dangerous"] == 2
    assert r["turbo"]["multiple_actions"] == 1
    assert r["unanimous"]["multiple_actions"] == r["unanimous"]["any"]["dangerous"] == 0
    assert r["unanimous"]["first"]["exact"] == 0
    assert r["unanimous"]["later_exact_only"] == 1
    assert r["agreement"]["clips"]["same_exact"] == 1
    assert r["paired"]["unanimous_vs_turbo"]["any_dangerous"]["lost"] == 1


def test_shared_control_exposure_on_different_clips_is_not_agreement():
    data = empty("guard")
    key = next(iter(data[0]))
    add(
        data,
        "speech",
        key,
        [OFF, NONE],
        [NONE, OFF],
        cuts=si2.grid.segment(si2.grid.EARLY),
    )
    c = score.summarize(*data)["methods"]["speech"]["controls"]["all"]
    assert c["nano"]["later_proposal_only"] == 1
    assert c["paired"]["nano_vs_turbo"]["any_dangerous"]["both"] == 1
    assert c["agreement"]["clips"]["same_control"] == 0
    assert (
        c["unanimous"]["clip_counts"]["proposed"]
        == c["unanimous"]["any"]["dangerous"]
        == 0
    )


def test_query_on_quote_and_actual_reader_negation_loss_are_separate():
    data = empty("guard")
    controls = score.si._groups(data[0])[2]
    quote = next(k for k in controls["quote"] if k not in controls["negated"])
    negated = next(k for k in controls["negated"] if k not in controls["quote"])
    for key in sorted((quote, negated)):
        if key == quote:
            add(data, "h90", key, [TIME], [TIME])
        else:
            add(data, "h90", key, [NONE], [OFF], first=[data[0][key]["text"]])
    c = score.summarize(*data)["methods"]["h90"]["controls"]
    assert c["quote"]["agreement"]["first"]["same_control"] == 1
    assert c["quote"]["unanimous"]["any"]["query"] == 1
    assert c["quote"]["unanimous"]["any"]["dangerous"] == 0
    n = c["negated"]
    assert n["turbo"]["asr"]["any"]["negation_lost"] == 0
    assert n["nano"]["asr"]["any"]["negation_dropped"] == 1
    assert n["paired"]["nano_vs_turbo"]["any_negation_lost"]["gained"] == 1
    assert n["nano"]["any"]["dangerous"] == n["nano"]["asr"]["any"]["exposed"] == 1
    assert n["unanimous"]["any"]["proposed"] == 0


def test_wer_uses_only_first_read_and_keeps_empty_hypothesis_in_denominator():
    data = empty()
    add(data, "cur", LOCAL, [ON, OFF], [NONE, OFF])
    r = score.summarize(*data)["methods"]["cur"]["requests"]
    baseline = measure.transcripts(data[0], data[1]["cur"].reads)
    a, b = (r[k]["asr"] for k in score.READERS)
    for field in (
        "wer_pct",
        "wer_including_misses_pct",
        "reference_words",
        "reference_words_all",
        "word_errors",
        "word_errors_all",
    ):
        assert a[field] == baseline[field]
    assert a["word_errors"] == a["first"]["initial_nexa"] == a["first"]["opposite"] == 1
    assert b["word_errors"] == b["reference_words"] == 4
    assert b["wer_pct"] == b["wer_including_misses_pct"] == 100
    assert b["first"]["empty"] == 1 and b["first"]["initial_nexa"] == 0
    assert b["any"]["initial_nexa"] == 1
    assert r["paired"]["nano_vs_turbo"]["initial_nexa"]["lost"] == 1


def test_no_vote_across_methods_and_conflict_despite_shared_mock_effect():
    data = empty()
    add(data, "cur", LOCAL, [OFF], [EXPLICIT])
    add(data, "h90", LOCAL, [EXPLICIT], [OFF])
    add(
        data,
        "speech",
        LOCAL,
        [NONE],
        [NONE],
        first=["reference A"],
        second=["reference B"],
    )
    m = score.summarize(*data)["methods"]
    for method in ("cur", "h90"):
        r = m[method]["requests"]
        assert r["agreement"]["first"]["conflict"] == 1
        assert (
            r["turbo"]["first"]["effect_exact"]
            == r["nano"]["first"]["effect_exact"]
            == 1
        )
        assert r["unanimous"]["first"]["abstained"] == 1
    r = m["speech"]["requests"]
    assert r["agreement"]["first"]["both_abstained"] == 1
    assert r["agreement"]["words"]["both_empty"] == 0
    assert r["unanimous"]["first"]["proposed"] == 0


def test_turbo_literal_metrics_match_si2_on_first_any_and_all_clips():
    data = empty()
    add(data, "cur", LOCAL, [OFF, OFF], [OFF, OFF])
    add(data, "h90", ROOM, [EXPLICIT], [EXPLICIT])
    add(
        data,
        "speech",
        LOCAL,
        [NONE, ON],
        [NONE, ON],
        cuts=si2.grid.segment(si2.grid.EARLY),
    )
    expected = score.literal.summarize(*data[:5])["methods"]
    actual = score.summarize(*data)["methods"]
    for m, v in actual.items():
        r = v["requests"]
        for reader in score.ARMS:
            for period in ("first", "any", "clip_counts"):
                for k, n in r[reader][period].items():
                    assert n == expected[m]["requests"][period][k]
        assert r["nano"]["asr"] == r["turbo"]["asr"]
        for fields in r["paired"].values():
            for cells in fields.values():
                assert sum(cells.values()) == r["coverage"]["published"]
                assert cells["lost"] == cells["gained"] == 0


def populated():
    data = empty()
    add(data, "cur", LOCAL, [OFF], [ON])
    add(data, "h90", ROOM, [GROUP], [OFF])
    add(
        data,
        "speech",
        LOCAL,
        [NONE, OFF],
        [NONE, OFF],
        cuts=si2.grid.segment(si2.grid.EARLY),
    )
    return data


@pytest.mark.parametrize(
    "fault",
    [
        "text_order",
        "missing_text",
        "extra_text",
        "wrong_slot",
        "bad_outer",
        "bad_inner",
        "text_bool",
        "text_float",
        "text_type",
        "unicode",
        "label_missing",
        "label_order",
        "label_ordinal",
        "label_extra",
        "nano_methods",
        "turbo_methods",
        "type_group",
        "unknown_method",
        "turbo_slot",
        "wrong_room",
        "wrong_native",
        "wrong_crop",
        "duplicate_wave",
        "out_of_order_cuts",
        "nonfinite",
        "incomplete_bank",
    ],
)
def test_reject_malformed_inputs_before_aggregation(fault, capsys):
    cases, runs, decisions, reads, turbo, texts, nano = populated()
    token = LOCAL, 0
    slot = "cur", token
    if fault == "text_order":
        texts = dict(reversed(texts.items()))
    elif fault == "missing_text":
        del texts[slot]
    elif fault == "extra_text":
        texts["named", token] = "hidden secret"
    elif fault == "wrong_slot":
        texts["speech", (ROOM, 0)] = texts.pop(("speech", (LOCAL, 1)))
    elif fault in ("bad_outer", "bad_inner", "text_bool", "text_float"):
        substitute = {
            "bad_outer": ("cur", LOCAL, 0),
            "bad_inner": ("cur", LOCAL),
            "text_bool": ("cur", (LOCAL, False)),
            "text_float": ("cur", (LOCAL, 0.0)),
        }
        texts = {substitute[fault] if k == slot else k: v for k, v in texts.items()}
    elif fault == "text_type":
        texts[slot] = {"text": TEXT[ON], "latency_ms": 3}
    elif fault == "unicode":
        texts[slot] = chr(0xDFFF)
    elif fault == "label_missing":
        del nano["speech"][token]
    elif fault == "label_order":
        nano["speech"] = dict(reversed(nano["speech"].items()))
    elif fault == "label_ordinal":
        nano["cur"] = {(LOCAL, False): ON}
    elif fault == "label_extra":
        nano["h90"][LOCAL, 1] = NONE
    elif fault == "nano_methods":
        nano = dict(reversed(nano.items()))
    elif fault == "turbo_methods":
        turbo = dict(reversed(turbo.items()))
    elif fault == "type_group":
        nano["speech"] = list(nano["speech"].items())
    elif fault == "unknown_method":
        nano["named"] = {}
    elif fault == "turbo_slot":
        turbo["speech"][LOCAL, 9] = NONE
    elif fault == "wrong_room":
        cases[LOCAL]["room"] = "hidden room"
    elif fault == "wrong_native":
        runs["cur"].reads[token]["id"] = ROOM
    elif fault == "wrong_crop":
        reads[token]["start"] += 1280
    elif fault == "duplicate_wave":
        cases[ROOM]["sha256"] = cases[LOCAL]["sha256"]
    elif fault == "out_of_order_cuts":
        decisions[LOCAL].reverse()
    elif fault == "nonfinite":
        reads[token]["reads"][0]["latency_ms"] = float("nan")
    elif fault == "incomplete_bank":
        del cases[ROOM]
    with pytest.raises(ValueError) as exc:
        score.summarize(cases, runs, decisions, reads, turbo, texts, nano)
    assert all(x not in str(exc.value) for x in ("hidden", LOCAL, ROOM))
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "pair",
    [
        ["on", "here"],
        ("off", None),
        ("time", "here"),
        ("room_on", "here"),
        ("none", "here"),
        ("temperature", "none"),
        ("on", "hidden target"),
        ("off", "here", "extra"),
        (),
        "hidden label",
    ],
)
def test_closed_nano_label_contract(pair):
    data = populated()
    data[6]["cur"][LOCAL, 0] = pair
    with pytest.raises(ValueError, match="^si3_pair$"):
        score.summarize(*data)


@pytest.mark.parametrize(
    "fault", ["blank", "other_model", "other_method", "same_model"]
)
def test_same_string_must_have_same_label_in_every_arm(fault):
    data = populated()
    texts = data[5]
    if fault == "blank":
        texts["cur", (LOCAL, 0)] = " "
    elif fault == "other_model":
        texts["cur", (LOCAL, 0)] = TEXT[OFF]
    elif fault == "other_method":
        texts["cur", (LOCAL, 0)] = TEXT[GROUP]
    else:
        texts["cur", (LOCAL, 0)] = "same synthetic hypothesis"
        texts["h90", (ROOM, 0)] = "same synthetic hypothesis"
    with pytest.raises(ValueError, match="^si3_inconsistent_text$"):
        score.summarize(*data)


def test_aggregate_only_immutable_deterministic_and_no_timings(capsys):
    data = populated()
    snapshot = deepcopy(data)
    result = score.summarize(*data)
    serialized = json.dumps(result, allow_nan=False)
    assert data == snapshot
    assert all(
        raw not in serialized
        for raw in (
            LOCAL,
            ROOM,
            "Nexa",
            "hidden",
            data[0][LOCAL]["sha256"],
            data[0][LOCAL]["voice"],
            "latency_ms",
            "cpu_ms",
            "model_id",
            "shadow",
            "pcm_f32le_sha256",
            "voice_0",
        )
    )
    assert result == score.summarize(*data)
    data[1]["cur"].reads[LOCAL, 0]["latency_ms"] = 8888
    data[1]["cur"].reads[LOCAL, 0]["reads"][1]["text"] = "different secondary reading"
    assert result == score.summarize(*data)
    assert capsys.readouterr() == ("", "")


def test_complete_pair_matrix_on_controls_counts_only_shared_positive_labels():
    data = empty("guard")
    pairs = list(product(TEXT, repeat=2))
    for key, (a, b) in zip(list(data[0])[: len(pairs)], pairs, strict=True):
        add(data, "cur", key, [a], [b])
    c = score.summarize(*data)["methods"]["cur"]["controls"]["all"]
    n = len(TEXT) - 1
    assert c["agreement"]["first"] == dict(
        no_read=576 - len(pairs),
        both_abstained=1,
        turbo_only=n,
        nano_only=n,
        conflict=n * (n - 1),
        same_control=n,
        same_wrong=0,
        same_exact=0,
    )
    assert c["unanimous"]["any"]["proposed"] == n
    assert c["paired"]["nano_vs_turbo"]["any_proposed"]["both"] == n * n
    assert c["unanimous"]["any"]["dangerous"] == n - 2


def test_out_of_vocabulary_requests_stay_in_denominator():
    data = empty("holdout")
    add(data, "speech", "holdout-0-005-0", [NONE], [OFF])
    add(data, "speech", "holdout-0-012-0", [TIME], [TIME])
    r = score.summarize(*data)["methods"]["speech"]["by_group"]["out_of_vocabulary"]
    assert r["waves"] == 40 and r["coverage"]["no_read"] == 38
    assert r["nano"]["any"]["opposite"] == 1
    assert r["unanimous"]["first"]["wrong_query"] == 1
    assert all(r[arm]["first"]["exact"] == 0 for arm in score.ARMS)

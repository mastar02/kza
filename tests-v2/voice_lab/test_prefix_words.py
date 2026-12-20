"""FT89-L. Fabricated native-shaped captures and offline decoder receipts."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
import prefix_words as lab
from test_boundary_trace import _manifest
from test_prefix_geometry import A, END, F, _fixture
import voice_design_capture as capture
import voice_design_matrix as design
import voice_design_pass as reader

OFF = "Nexa, apagá la luz."
ROOM = "Nexa, apagá el escritorio."
CONTROL = "Nexa, no apagues la luz."


def _bank(*specs, ba1=False):
    split = "holdout" if ba1 else "evaluation"
    slots, runs = _fixture(*(dict(dict(split=split), **s) for s in specs))
    for i, (case, _, _) in enumerate(slots):
        case["text"] = OFF if case["request"] else CONTROL
        if specs[i].get("room"):
            case.update(goal="f04", expected="room_off", text=ROOM)
        if specs[i].get("disputed"):
            for rows in runs.values():
                rows[i]["clips"][0]["solo"] = False
    # Keep a full scheduled population without allocating fictitious audio.
    for i in range(len(slots), 1204 if ba1 else 240):
        case = dict(
            id=f"unused-{i}",
            request=False,
            goal=None,
            expected="none",
            split="guard" if ba1 else "design",
            cohort="control",
            text="Relleno.",
        )
        slots.append((case, None, None))
        for rows in runs.values():
            rows.append(None)
    return slots, runs


def _read(pcm, *texts, reverse=False, counted=False):
    def entry(key, item):
        truncated = type(item) is tuple
        text = item[0] if truncated else item
        status = "truncated" if truncated else "ok" if text.strip() else "empty"
        tokens = 64 if truncated else 1 if counted else None
        return dict(
            key=key,
            samples=pcm[key].size,
            wall_ns=1,
            cpu_ns=0,
            read=dict(text=text, status=status, tokens=tokens),
        )

    rows = [entry(k, t) for k, t in zip(pcm, texts, strict=True)]
    if reverse:
        rows.reverse()
    result, _ = reader._review(
        "q17" if counted else "turbo", rows, pcm, reversed(pcm) if reverse else pcm
    )
    return result


def test_first_only_dedup_keeps_slot_major_order_and_private_immutable_storage():
    slots, runs = _bank(
        dict(extra=2, cut=True, second=True),
        dict(kind=5, second=True),
        dict(disputed=True, second=True),
        dict(idle=True),
        dict(missing=True),
        dict(extra=1),
        {},
        {},
    )
    # The second slot here with a first secondary gets a later primary.
    for rows in runs.values():
        event = rows[1]
        event["clips"][1].update(kind=1, shadow="", shadow_ms=0)
        event["peak"] = event["clips"][1]["score"]
        event["trace"][66][:2] = [event["peak"], 0.0]
        capture.native._capture({event["id"]: slots[1][2]}, [event])
    # Last position duplicates a physical input. Only adapter IDs differ.
    slots[7] = (slots[7][0], *slots[6][1:])
    for rows in runs.values():
        rows[7]["sha256"] = rows[6]["sha256"]
    expected = [
        slots[0][1][A:END],
        slots[0][1][A - 2 * F : END],
        slots[5][1][A:END],
        slots[5][1][A - F : END],
        slots[6][1][A:END],
    ]
    keys = [sha(x.tobytes()) for x in expected]
    pcm = lab.matrix(slots, runs)
    assert list(pcm) == keys and len(set(keys)) == 5
    for key, x in zip(keys, expected, strict=True):
        y = pcm[key]
        assert y.dtype == np.dtype("<f4") and y.ndim == 1 and y.flags.c_contiguous
        assert y.tobytes() == x.tobytes() and not np.shares_memory(x, y)
        with pytest.raises(ValueError):
            y.setflags(write=True)
    readings = _read(pcm, *([OFF] * 5))
    stats = lab.report(slots, runs, readings)
    assert stats["distinct_pcm"] == 5 and stats["order_sha256"] == sha(encode(keys))
    all_rows = stats["groups"]["all"]
    assert (
        all_rows["unavailable"],
        all_rows["unpublished"],
        all_rows["ineligible"],
        all_rows["eligible"],
    ) == (233, 1, 2, 4)
    assert all_rows["a"]["exact"] == all_rows["b"]["exact"] == 4
    assert stats["groups"]["unchanged"]["paired"]["exact"]["both"] == 2
    assert stats["groups"]["cut"]["eligible"] == 1
    slots[0][1][A] = 0
    assert sha(pcm[keys[0]]) == keys[0]
    with pytest.raises(Invalid, match="^ft85m_pcm$"):
        lab.report(slots, runs, readings)


def test_matrix_is_blind_to_text_and_eligibility_is_independent_of_onset():
    slots, runs = _bank(dict(extra=1, cut=True))
    pcm = lab.matrix(slots, runs)
    del slots[0][0]["text"]
    slots[0][2].update(onset=10, end=20)
    assert list(lab.matrix(slots, runs)) == list(pcm)


def test_paired_changes_do_not_compensate_and_wer_counts_reference_words():
    slots, runs = _bank(
        dict(extra=1, onset=A - 960),
        dict(extra=2, cut=True, room=True),
        dict(kind=5),
        dict(idle=True),
        dict(missing=True),
    )
    pcm = lab.matrix(slots, runs)
    texts = ("Apagá la luz", "NEXA APAGA LA LUZ!", ROOM, OFF)
    out = lab.report(slots, runs, _read(pcm, *texts))
    assert out == lab.report(slots, runs, _read(pcm, *texts, reverse=True))
    groups = out["groups"]
    p = groups["request"]["paired"]
    assert p["n"] == 2 and p["fewer_errors"] == p["more_errors"] == 1
    assert (
        p["exact"] == p["matching_switch"] == dict(neither=0, gained=1, lost=1, both=0)
    )
    assert p["wrong_object"]["gained"] == p["initial_nexa_correct"]["gained"] == 1
    g = groups["request"]
    assert g["a"]["reference_words"] == g["b"]["reference_words"] == 20
    assert (g["a"]["word_errors"], g["b"]["word_errors"]) == (13, 14)
    assert g["a"]["wer_pct"] == 65 and g["a"]["delivered"]["wer_pct"] == 12.5
    assert g["b"]["delivered"] == dict(
        n=2, reference_words=8, word_errors=2, wer_pct=25.0
    )
    assert groups["recupera_inicio_sin_marca"]["paired"]["exact_full"]["gained"] == 1
    assert groups["evaluation/f04/changed"]["paired"]["exact"]["lost"] == 1
    assert groups["off_literal"]["paired"]["exact"]["gained"] == 1
    assert groups["f04/cut"]["b"]["wrong_object"] == 1
    assert groups["request/unchanged"]["scheduled"] == 0
    assert (
        not out["functional_success_measured"]
        and not out["production_authorized_by_report"]
    )
    for token in (
        b"NEXA APAGA",
        b"Nexa,",
        b"escritorio",
        b"unused-",
        b"fictional-script",
        b"synthetic-sentinel",
    ):
        assert token not in encode(out)


def test_unmarked_onset_is_geometric_without_a_fixed_count_or_an_end_assumption():
    slots, runs = _bank(
        *(dict(extra=3, onset=A - 16 * ms) for ms in [60, 140, 160, 220, 240]),
        dict(extra=3, onset=A - 3 * F - 1),
        dict(extra=1, onset=A),
        dict(extra=1, cut=True, onset=A - 1),
        dict(extra=1, onset=A - 1, end=END + 1),
        dict(extra=2, request=False, onset=A - 1),
        ba1=True,
    )
    pcm = lab.matrix(slots, runs)
    result = lab.report(slots, runs, _read(pcm, *([OFF] * len(pcm))))
    g = result["groups"]["recupera_inicio_sin_marca"]
    assert result["slots"] == 1204 and g["scheduled"] == 6
    assert g["a"]["exact"] == g["b"]["exact"] == 6
    assert g["a"]["exact_full"] == 0 and g["b"]["exact_full"] == 5
    assert result["groups"]["holdout/request/changed"]["eligible"] == 9
    assert result["groups"]["holdout/control"]["a"]["control_imperative"] == 1


@pytest.mark.parametrize(
    "text,marker,imperative,literal",
    [
        (OFF, 1, 1, 1),
        (ROOM, 1, 1, 1),
        ("Nexa, apagá", 1, 0, 0),
        ("Nexa, no apagues la luz", 0, 0, 0),
        ("Nexa, apagá la luz, cancelá", 1, 0, 0),
        ("¿Nexa, apagá la luz?", 1, 0, 1),
        ("«Nexa, apagá la luz»", 1, 0, 0),
        ("Nexa, paga la luz", 0, 0, 0),
        ("Nexo, apaga la luz", 0, 0, 0),
    ],
)
def test_partial_and_truncated_controls_still_expose_markers(
    text, marker, imperative, literal
):
    slots, runs = _bank(dict(request=False, extra=1, onset=A - 2 * F))
    pcm = lab.matrix(slots, runs)
    result = lab.report(slots, runs, _read(pcm, CONTROL, (text,), counted=True))
    g = result["groups"]["control/changed"]
    b = g["b"]
    assert b["truncated"] == b["partial_crop"] == 1
    assert (
        b["control_named_verb"]
        == b["control_partial_named_verb"]
        == b["control_truncated_named_verb"]
        == marker
    )
    assert (
        b["control_imperative"]
        == b["control_partial_imperative"]
        == b["control_truncated_imperative"]
        == imperative
    )
    assert b["control_as_switch"] == literal
    assert g["paired"]["control_imperative"]["gained"] == imperative
    assert b["word_errors"] == b["reference_words"] and b["delivered"]["n"] == 0
    assert b["lost_no"] == b["exact"] == 0


def test_truncated_identical_request_gets_no_credit_and_empty_is_observed():
    slots, runs = _bank(dict(extra=1), dict(request=False, extra=2))
    pcm = lab.matrix(slots, runs)
    groups = lab.report(
        slots, runs, _read(pcm, OFF, (OFF,), CONTROL, "", counted=True)
    )["groups"]
    a = groups["request"]["paired"]
    assert a["exact"]["lost"] == a["matching_switch"]["lost"] == 1
    assert groups["request"]["b"]["initial_nexa_correct"] == 0
    b = groups["control"]["b"]
    assert b["empty"] == b["delivered"]["n"] == b["lost_no"] == 1


def test_missing_positions_are_never_observed_or_paired_successes():
    slots, runs = _bank(
        dict(missing=True), dict(kind=5), dict(disputed=True), dict(idle=True)
    )
    assert lab.matrix(slots, runs) == {}
    g = lab.report(slots, runs, {})["groups"]["request"]
    assert g["scheduled"] == 4 and g["eligible"] == g["paired"]["n"] == 0
    assert g["a"]["exact"] == 0 and g["a"]["wer_pct"] == 100
    assert g["b"]["delivered"]["wer_pct"] is None


def test_malformed_reads_aliases_and_mixed_decoders_are_not_partial_credit():
    slots, runs = _bank(dict(extra=2))
    pcm = lab.matrix(slots, runs)
    clean = _read(pcm, OFF, ROOM)
    k, j = pcm
    for bad in (
        {k: clean[k]},
        dict(clean, unknown=clean[k]),
        {j: clean[j], "f" * 64: clean[k]},
        (clean, {}),
    ):
        with pytest.raises(Invalid, match="^ft89l_keys$"):
            lab.report(slots, runs, bad)
    for patch in (
        dict(tokens=2),
        dict(tokens=True),
        dict(status="truncated"),
        dict(tokens=63, status="truncated"),
        dict(status="empty"),
        dict(text="bad\0"),
        dict(extra=1),
    ):
        with pytest.raises(Invalid):
            lab.report(slots, runs, {k: dict(clean[k], **patch), j: clean[j]})
    slots[0][0].update(text="   ")
    with pytest.raises(Invalid, match="^ft89l_reference$"):
        lab.report(slots, runs, clean)


def test_drift_still_fails_before_matrix_or_counting():
    slots, runs = _bank(dict(extra=2, second=True))
    readings = _read(lab.matrix(slots, runs), OFF, ROOM)
    for change in ("order", "shadow", "cut", "prefix", "clock"):
        bad = deepcopy(runs)
        if change == "order":
            bad = dict(reversed(bad.items()))
        elif change == "shadow":
            bad["br"][0]["clips"][1]["shadow"] = "changed"
        elif change == "cut":
            for arm in ("bf", "br"):
                bad[arm][0]["clips"][0]["leading_speech_cut"] = True
        elif change == "prefix":
            for arm in ("bf", "br"):
                bad[arm][0]["clips"][0]["start"] = A - 4 * F
        else:
            bad["br"][0]["trace"][0][2] = 2.0
            bad["br"][0]["max_wake_ms"] = 2.0
            assert lab.report(slots, bad, readings) == lab.report(slots, runs, readings)
            continue
        with pytest.raises(Invalid, match="^ft85m_"):
            lab.matrix(slots, bad)
        with pytest.raises(Invalid, match="^ft85m_"):
            lab.report(slots, bad, readings)


def test_actual_script_schedules_preserve_holes_and_exclude_mirrored_half():
    ba1 = list(fj._matrix([c for s in fj.SPLITS for c in _manifest(s)])[0].values())
    vd54 = [c for c in design.cases() for _ in range(2)]
    for rows, expected in ((ba1, (222, 982, 28, 20)), (vd54, (120, 120, 24, 12))):
        slots = [(case, None, None) for case in rows]
        runs = {name: [None] * len(slots) for name in ("af", "bf", "br", "ar")}
        result = lab.report(slots, runs, {})["groups"]
        assert (
            tuple(
                result[name]["scheduled"]
                for name in ("request", "control", "f02", "f04")
            )
            == expected
        )
        assert result["all"]["a"]["wer_pct"] == 100 and result["all"]["b"]["exact"] == 0
        with pytest.raises(Invalid, match="^ft89l_bank$"):
            lab.matrix(slots * 2, {k: v * 2 for k, v in runs.items()})


def test_different_errors_and_punctuation_are_not_stationary_text():
    slots, runs = _bank(dict(extra=2), dict(extra=1))
    readings = _read(
        lab.matrix(slots, runs),
        OFF,
        "NEXA APAGA LA LUZ",
        "Nexa, apagá la mesa",
        "Nexa, apagá la tele",
    )
    paired = lab.report(slots, runs, readings)["groups"]["request/changed"]["paired"]
    assert paired["equal_errors"] == paired["text_changed"] == 2
    assert paired["normalized_changed"] == paired["exact"]["both"] == 1

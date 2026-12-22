"""CV163-S. Synthetic aliases and typed in-memory FT58-I2 doubles."""

from copy import deepcopy
import json
import re

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import leading_score as score
from test_transfer_router import _row
from transfer_router import key

F = 1280
TEXT = "Nexa, apagá la luz"
END = 77 * F + F // 2
WAVE = np.frombuffer(
    (np.arange(108 * F, dtype="<i2") / 32768).astype("<f4").tobytes(), "<f4"
)


def _readings(pcm):
    # The first PCM key is native. Later keys extend it. A punctuation-only
    # change distinguishes raw text drift from changes in normalized scores.
    tapes, receipts = {}, {}
    for order in ("forward", "reverse"):
        forward = order == "forward"
        tapes[order] = {}
        for arm in ("base", "wla1", "wla2") if forward else ("wla2", "wla1", "base"):
            rows = []
            for k in list(pcm) if forward else reversed(pcm):
                text = ""
                if arm == "wla2" or (arm == "base" and k != next(iter(pcm))):
                    text = TEXT if forward else TEXT + "."
                if arm == "wla1" and not forward and k == next(iter(pcm)):
                    text = TEXT
                rows.append(
                    dict(
                        key=k,
                        samples=pcm[k].size,
                        text=text,
                        avg_logprob=-0.25,
                        compression_ratio=1.0,
                        no_speech_prob=0.0,
                        worker_ms=0,
                        cpu_ns=0,
                        wall_ns=1,
                    )
                )
                digest = key(text)
                r = _row(digest)
                if not text:
                    r.update(
                        path="PATH_TYPE_REJECTED",
                        route="rejected",
                        intent="blocked",
                        named=False,
                        accepted=False,
                        requires_veto=False,
                        object=None,
                        room=None,
                        proposal=False,
                        abstain=True,
                    )
                receipts[digest] = r
            tapes[order][arm] = rows
    return tapes, receipts


def _bank(monkeypatch, suite="vd54", *, end=END, early=4 * F, bounded=4 * F):
    # Two requests and a cut control share both PCM keys. Another control
    # has a wave without a publication. Only the design banks have a hole.
    slots, pcm, layout = [], {}, []
    n = 4 if suite == "ba1" else 5
    monkeypatch.setitem(score.paired.ft97.COUNTS, suite, n)
    monkeypatch.setitem(score.sealed_wire._GRIDS, (n, 4), set(range(4, n)))
    for i in range(n):
        request = i not in (2, 3)
        case = dict(
            split="holdout" if suite == "ba1" else "evaluation",
            request=request,
            cohort=("variant" if i == 1 else "reference") if request else "control",
            goal="f02" if request else None,
            expected="off" if request else "none",
            text=TEXT
            if request
            else ("Nexia, no apagues la luz" if i == 2 else "CANARY"),
        )
        if suite == "ba1":
            case["room"] = "escritorio"
        marks = dict(slot=i, profile=("near", "far")[i % 2])
        row = dict(slot=i, key=None, clip=None, native=None, early=None, bounded=None)
        layout.append(row)
        if i == 4:
            slots.append((case, None, None if suite == "vd54" else marks))
            continue
        marks.update(samples=WAVE.size, onset=(2 if i == 2 else 7) * F, end=24 * F)
        slots.append((case, WAVE, marks))
        row["key"] = sha(WAVE)
        if i == 3:
            continue
        row["clip"] = dict(
            start=10 * F,
            end=end,
            matches=1,
            kind=1,
            score=0.5,
            rms=0.25,
            solo=True,
            ambiguous=False,
            leading_speech_cut=i == 2,
            parent=None,
        )
        for view, a in (
            ("native", 10 * F),
            ("early", early),
            ("bounded", 10 * F if i == 2 else bounded),
        ):
            x = WAVE[a:end]
            k = sha(x)
            pcm[k] = x
            row[view] = dict(key=k, start=a, end=end, closed=None)
    return suite, slots, pcm, layout, *_readings(pcm)


@pytest.mark.parametrize("suite", ["ba1", "vd54", "vd86"])
def test_every_position_counts_even_with_shared_reads_or_missing_wave(
    monkeypatch, suite
):
    args = _bank(monkeypatch, suite)
    _, slots, pcm, layout, tapes, receipts = args
    before = encode([layout, tapes, receipts])
    r = score.report(*args)
    assert before == encode([layout, tapes, receipts])
    assert len(pcm) == 2 and r["slots"] == r["cohorts"]["all"] == len(slots)
    assert r["synthetic_only"] and r["room_scored"] is (suite == "ba1")
    assert not any(
        r[k]
        for k in (
            "independent_validation",
            "physical_actions_measured",
            "functional_success_measured",
            "production_authorized_by_report",
            "eos_observed",
        )
    )
    b = encode(r)
    assert (
        b"CANARY" not in b
        and b"apag" not in b
        and all(k.encode() not in b for k in pcm)
    )
    views = r["forward"]["by_view"]
    assert tuple(views) == ("native", "early", "bounded")
    for o in ("forward", "reverse"):
        for view in r[o]["by_view"].values():
            for panel in view.values():
                for name, total in panel.items():
                    assert total["n"] == r["cohorts"][name]
                    assert total["missing"] == total["failed"] + total["unpublished"]
                    assert total["read"] + total["empty"] == total["available"]["n"]
                    assert total["read"] == total["nonempty"]["n"]
                    assert (
                        total["full"] + total["partial"] + total["missing"]
                        == total["n"]
                    )
    native = views["native"]["base"]["all"]
    assert native["failed"] == int(suite != "ba1") and native["unpublished"] == 1
    assert native["available"]["n"] == native["empty"] == native["partial"] == 3
    assert native["wer_pct"] == native["available"]["wer_pct"] == 100
    assert native["word_errors"] == native["reference_words"]
    assert native["nonempty"]["wer_pct"] is None
    restored = views["early"]["base"]["request"]
    assert restored["full"] == restored["named_values_full"] == restored["exact"] == 2
    assert (
        restored["qualified_full"]
        == restored["target_eligible"]
        == (2 if suite == "ba1" else 0)
    )
    assert restored["word_errors"] == (4 if suite != "ba1" else 0)
    assert views["bounded"]["base"]["request"] == restored
    assert views["early"]["base"]["off_variant"]["named_intent"] == 1


def test_published_read_and_target_are_not_exported(monkeypatch):
    args = _bank(monkeypatch, "ba1")
    _, slots, _, _, tapes, receipts = args
    # f02 is intentionally a cohort. Choose another valid goal to catch a
    # leak of the reference, its target or the corresponding router fields.
    slots[1][0].update(
        id="cv165-reference",
        goal="f07",
        expected="forty",
        text="Nexa, poné la luz al cuarenta por ciento.",
    )
    slots[2][0]["text"] = "Canario de control publicado"
    other = "Lectura sintética Centinela"
    tapes["forward"]["wla1"][0]["text"] = other
    receipts[key(other)] = dict(receipts[key("")], key=key(other))
    text = "Nexa, poné la luz al 40 por ciento."
    tapes["forward"]["wla1"][1]["text"] = text
    receipts[key(text)] = dict(_row(key(text)), intent="brightness", percent=40)
    result = score.report(*args)
    assert result["forward"]["by_view"]["native"]["wla1"]["control"]["read"] == 1
    scored = result["forward"]["by_view"]["early"]["wla1"]
    assert scored["variant"]["qualified_full"] == 1
    assert scored["control"]["accepted_named_proposal_partial"] == 1
    # Inspect decoded keys and values, including any escaped Unicode.
    public = json.dumps(json.loads(encode(result)), ensure_ascii=False).casefold()
    assert not re.search(r"[0-9a-f]{64}", public)
    for token in (
        "cv165-reference",
        "canario",
        "centinela",
        "poné",
        "f07",
        "forty",
        "brightness",
        "escritorio",
    ):
        assert token not in public


def test_control_proposal_on_partial_cropped_audio_is_a_risk_not_a_success(monkeypatch):
    r = score.report(*_bank(monkeypatch))
    f = r["forward"]
    c = f["by_view"]["early"]["base"]["control"]
    assert c["n"] == 2 and c["qualified"] == c["named_values"] == 0
    assert c["proposal"] == c["veto_required"] == c["leading_speech_cut"] == 1
    assert c["rival_to_nexa"] == c["accepted_named_proposal_lost_marker"] == 1
    risks = (
        "proposal_partial",
        "accepted_named_proposal_partial",
        "proposal_cut",
        "accepted_named_proposal_cut",
    )
    assert all(c[k] == 1 for k in risks)
    changes = f["by_view_change"]["base"]
    assert all(changes["native_to_early"]["control"]["gained"][k] == 1 for k in risks)
    assert changes["native_to_bounded"]["control"]["different_text"] == 0
    assert changes["native_to_bounded"]["control"]["changed_rows"] == 0
    assert f["by_view"]["bounded"]["base"]["control"]["leading_speech_cut"] == 1
    assert (
        f["by_model_change"]["early"]["base_to_wla1"]["control"]["lost"]["proposal_cut"]
        == 1
    )


def test_same_proposal_changes_coverage_but_keeps_the_cut(monkeypatch):
    args = _bank(monkeypatch)
    # The extension now covers the entire control. WLA2 says exactly the
    # same thing on both spans within each traversal, even on the control.
    _, _, control = args[1][2]
    control["onset"] = 7 * F
    r = score.report(*args)
    for order in ("forward", "reverse"):
        panel = r[order]
        changes = panel["by_view_change"]["wla2"]
        delta = changes["native_to_early"]["control"]
        assert delta["different_text"] == 0 and delta["changed_rows"] == 1
        assert delta["added_errors"] == delta["removed_errors"] == 0
        assert {k: n for k, n in delta["gained"].items() if n} == {"full": 1}
        assert {k: n for k, n in delta["lost"].items() if n} == {
            "partial": 1,
            "proposal_partial": 1,
            "accepted_named_proposal_partial": 1,
        }
        for view in ("native", "early", "bounded"):
            c = panel["by_view"][view]["wla2"]["control"]
            assert c["proposal"] == c["proposal_cut"] == 1
            assert c["accepted_named_proposal_cut"] == c["leading_speech_cut"] == 1
            assert (
                c["proposal_partial"]
                == c["accepted_named_proposal_partial"]
                == int(view != "early")
            )
        assert changes["native_to_bounded"]["control"]["changed_rows"] == 0


def test_proposal_stays_visible_even_without_initial_address(monkeypatch):
    args = _bank(monkeypatch)
    text = "Apagá la luz"
    args[4]["forward"]["base"][1]["text"] = text
    args[5][key(text)] = dict(_row(key(text)), named=False)
    c = score.report(*args)["forward"]["by_view"]["early"]["base"]["control"]
    assert c["proposal_cut"] == c["proposal_partial"] == 1
    assert c["accepted_named_proposal_cut"] == c["accepted_named_proposal_partial"] == 0


def test_reverse_by_digest_and_exact_text_drift_are_distinct(monkeypatch):
    r = score.report(*_bank(monkeypatch))
    by_order = r["by_order_change"]
    change = by_order["early"]["base"]["all"]
    assert change["different_text"] == 3 and change["changed_rows"] == 0
    assert by_order["native"]["base"]["all"]["different_text"] == 0
    for change in (
        by_order["native"]["wla1"]["all"],
        r["forward"]["by_model_change"]["native"]["base_to_wla2"]["all"],
    ):
        assert change["different_text"] == change["changed_rows"] == 3
        gain = change["gained"]
        assert gain["proposal"] == gain["proposal_partial"] == 3
        assert gain["accepted_named_proposal_partial"] == 3
        assert gain["proposal_cut"] == gain["accepted_named_proposal_cut"] == 1
        assert change["lost"]["proposal_partial"] == 0
    assert (
        r["forward"]["by_view_change"]["base"]["native_to_early"]["all"]["gained"][
            "exact"
        ]
        == 2
    )
    delta = r["reverse"]["by_view_change"]["wla1"]["native_to_early"]["request"]
    assert delta["lost"]["exact"] == 2 and delta["added_errors"] == 8
    assert score.outcome.VIEWS == score.paired.VIEWS == ("native", "short", "pause")


@pytest.mark.parametrize(
    "original,allowed",
    [
        (64000 - 6 * F, True),
        (64000 - 6 * F + F // 2, False),
        (64000, False),
        (64000 + F // 2, True),
        (112000 - 6 * F, True),
    ],
)
def test_exact_caps_no_trimming(monkeypatch, original, allowed):
    args = _bank(monkeypatch, end=10 * F + original, bounded=(4 if allowed else 10) * F)
    r = score.report(*args)
    assert (
        r["forward"]["by_view_change"]["base"]["native_to_bounded"]["all"][
            "different_text"
        ]
        == 2 * allowed
    )

    wrong_start = (10 if allowed else 4) * F
    with pytest.raises(Invalid, match="^cv163s_starts$"):
        score.report(*_bank(monkeypatch, end=10 * F + original, bounded=wrong_start))


@pytest.mark.parametrize("duration", [64_000, 112_000])
def test_seventh_frame_is_exploratory_only_even_when_duration_fits(
    monkeypatch, duration
):
    end = 3 * F + duration
    args = _bank(monkeypatch, end=end, early=3 * F, bounded=10 * F)
    panel = score.report(*args)["forward"]["by_view_change"]["base"]
    assert panel["native_to_early"]["all"]["different_text"] == 3
    assert panel["native_to_bounded"]["all"]["changed_rows"] == 0
    # Neither a seven-frame extension nor trimming it back to six is valid.
    for start in (3 * F, 4 * F):
        with pytest.raises(Invalid, match="^cv163s_starts$"):
            score.report(*_bank(monkeypatch, end=end, early=3 * F, bounded=start))


def test_oversize_must_already_have_fallen_back_to_native(monkeypatch):
    end = 10 * F + 112000
    args = _bank(monkeypatch, end=end, early=10 * F, bounded=10 * F)
    p = score.report(*args)["forward"]["by_view_change"]["base"]
    assert p["native_to_early"]["all"]["changed_rows"] == 0
    with pytest.raises(Invalid, match="^cv163s_crop$"):
        score.report(*_bank(monkeypatch, end=end, bounded=10 * F))


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("dense", "cv163s_grid"),
        ("wrong_slot", "cv163s_position"),
        ("key", "cv163s_wave"),
        ("wave_mutable", "cv163s_wave"),
        ("wave_metadata", "cv163s_wave"),
        ("wave_half_frame", "cv163s_wave"),
        ("marks", "cv163s_wave"),
        ("hole", "cv163s_hole"),
        ("hole_move", "cv163s_holes"),
        ("unpublished", "cv163s_missing"),
        ("end", "cv163s_crop"),
        ("padding", "cv163s_crop"),
        ("closed", "cv163s_crop"),
        ("no_clip", "cv163s_missing"),
        ("clip_start", "cv163s_crop"),
        ("native_before_clip", "cv163s_starts"),
        ("parent", "cv163s_starts"),
        ("secondary", "cv163s_starts"),
        ("ambiguity", "cv163s_starts"),
        ("solo", "cv163s_starts"),
        ("cut", "cv163s_starts"),
        ("bounded", "cv163s_starts"),
        ("extra", "cv163s_position"),
        ("pcm_changed", "wt102_pcm"),
        ("pcm_order", "cv163s_keys"),
        ("pcm_mutable", "wt102_pcm"),
        ("pcm_metadata", "wt102_pcm"),
        ("pcm_extra", "cv163s_keys"),
    ],
)
def test_inconsistent_views_or_catalog_rejected(monkeypatch, fault, reason):
    args = _bank(monkeypatch)
    _, slots, pcm, layout, _, _ = args
    row = layout[1]
    if fault == "dense":
        layout.pop()
    elif fault == "wrong_slot":
        row["slot"] = True
    elif fault == "key":
        row["key"] = row["native"]["key"]
    elif fault == "wave_mutable":
        slots[1] = (slots[1][0], WAVE.copy(), slots[1][2])
    elif fault in ("wave_metadata", "wave_half_frame"):
        wave = (
            WAVE.view(np.dtype("<f4", metadata={"test": 1}))
            if fault == "wave_metadata"
            else WAVE[: -F // 2]
        )
        # All clips are unchanged. Rebind the entire wave and its marks.
        assert wave.size >= END and not wave.flags.writeable
        slots[1] = (slots[1][0], wave, dict(slots[1][2], samples=wave.size))
        row["key"] = sha(wave)
    elif fault == "marks":
        slots[1][2]["end"] = WAVE.size + 1
    elif fault == "hole":
        layout[-1]["key"] = row["key"]
    elif fault == "hole_move":
        # Move only the missing wave. Keep cases, profiles and slot numbers
        # aligned so the exact hole set is the only broken invariant.
        marks = dict(slots[-2][2], slot=layout[-1]["slot"], profile="near")
        slots[-2] = (slots[-2][0], None, None)
        slots[-1] = (slots[-1][0], WAVE, marks)
        layout[-1]["key"], layout[-2]["key"] = layout[-2]["key"], None
    elif fault == "unpublished":
        layout[-2]["early"] = row["early"]
    elif fault in ("end", "padding"):
        part = row["early"]
        if fault == "end":
            part["end"] -= F // 2
        else:
            part["start"] -= 1
        # Reject the geometry even with a digest of the modified span.
        part["key"] = sha(WAVE[part["start"] : part["end"]])
    elif fault == "closed":
        row["bounded"]["closed"] = True
    elif fault == "no_clip":
        row["clip"] = None
    elif fault == "clip_start":
        row["clip"]["start"] -= F
    elif fault == "native_before_clip":
        # A valid, already inventoried extension cannot replace native.
        row["native"] = row["early"].copy()
        assert row["native"]["start"] < row["clip"]["start"]
    elif fault == "parent":
        row["clip"]["parent"] = 0
    elif fault in ("secondary", "ambiguity", "solo", "cut"):
        row["clip"].update(
            {
                "secondary": {"kind": 5},
                "ambiguity": {"ambiguous": True},
                "solo": {"solo": False},
                "cut": {"leading_speech_cut": True},
            }[fault]
        )
    elif fault == "bounded":
        row["bounded"] = row["native"]
    elif fault == "extra":
        row["action"] = True
    elif fault == "pcm_changed":
        pcm[next(iter(pcm))] = WAVE[1 : 1 + END - 10 * F]
    elif fault == "pcm_order":
        first = next(iter(pcm))
        pcm[first] = pcm.pop(first)
        assert len(pcm) == 2 and next(iter(pcm)) != first
    elif fault == "pcm_mutable":
        pcm[next(iter(pcm))] = pcm[next(iter(pcm))].copy()
    elif fault == "pcm_metadata":
        first = next(iter(pcm))
        pcm[first] = pcm[first].view(np.dtype("<f4", metadata={"test": 1}))
    elif fault == "pcm_extra":
        pcm[sha(WAVE)] = WAVE
    with pytest.raises(Invalid, match=f"^{reason}$"):
        score.report(*args)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("forward", "wt102_row"),
        ("reverse", "wt102_row"),
        ("forward_arms", "cv163s_schedule"),
        ("arms", "cv163s_schedule"),
        ("orders", "cv163s_schedule"),
        ("missing", "wt102_count"),
        ("duplicate", "wt102_row"),
        ("text", "wt102s_receipts"),
        ("samples", "wt102_row"),
        ("clock", "wt102_clock"),
        ("extra_receipt", "wt102s_receipts"),
        ("receipt", "ft58i_fields"),
        ("missing_empty", "wt102s_receipts"),
        ("unknown", "ft58i_fields"),
        ("proposal", "ft58i_class"),
    ],
)
def test_every_traversal_and_exact_receipt_union_is_required(
    monkeypatch, fault, reason
):
    suite, slots, pcm, layout, tapes, receipts = _bank(monkeypatch)
    tape = tapes["reverse"]["base"]
    if fault in ("forward", "reverse"):
        tapes[fault]["base"].reverse()
    elif fault in ("forward_arms", "arms"):
        order = "forward" if fault == "forward_arms" else "reverse"
        tapes[order] = dict(reversed(tapes[order].items()))
    elif fault == "orders":
        tapes = dict(reversed(tapes.items()))
    elif fault == "missing":
        tape.pop()
    elif fault == "duplicate":
        tape[-1] = deepcopy(tape[0])
    elif fault == "text":
        tape[-1]["text"] = "CANARY"
    elif fault == "samples":
        tape[-1]["samples"] += 1
    elif fault == "clock":
        tape[-1]["wall_ns"] = 0
    elif fault == "extra_receipt":
        receipts[key("extra")] = _row(key("extra"))
    elif fault == "receipt":
        receipts[key(TEXT)]["key"] = key("")
    elif fault == "missing_empty":
        del receipts[key("")]
    elif fault == "unknown":
        receipts[key(TEXT)]["action"] = True
    elif fault == "proposal":
        receipts[key(TEXT)]["proposal"] = False
    with pytest.raises(Invalid, match=f"^{reason}$"):
        score.report(suite, slots, pcm, layout, tapes, receipts)


@pytest.mark.parametrize(
    "suite,n,holes",
    [
        ("ba1", 1204, set()),
        ("vd54", 240, {90, 91, 144, 145}),
        ("vd86", 1536, {*range(160, 164), *range(504, 508)}),
    ],
)
def test_full_synthetic_schedules_keep_exact_holes_and_group_denominators(
    monkeypatch, suite, n, holes
):
    # Keep three publications. Use an invented, short unpublished waveform
    # everywhere else except the original holes. No FT97 data are accessed.
    with monkeypatch.context() as m:
        _, seed, pcm, rows, tapes, receipts = _bank(m, suite)
    slots, layout = seed[:3], rows[:3]
    wave = WAVE[: 16 * F]
    splits = (
        ("tune", "holdout", "guard") if suite == "ba1" else ("design", "evaluation")
    )
    profiles = (
        ("near", "far") if suite == "vd54" else ("near", "far", "overlap", "music")
    )
    for i in range(3, n):
        case = dict(seed[i % 3][0], split=splits[(i // 12) % len(splits)])
        marks = dict(slot=i, profile=profiles[i % len(profiles)])
        if i in holes:
            slots.append((case, None, None if suite == "vd54" else marks))
        else:
            marks.update(samples=wave.size, onset=2 * F, end=12 * F)
            slots.append((case, wave, marks))
        layout.append(
            dict(
                slot=i,
                key=None if i in holes else sha(wave),
                clip=None,
                native=None,
                early=None,
                bounded=None,
            )
        )
    r = score.report(suite, slots, pcm, layout, tapes, receipts)
    assert r["cohorts"]["request"] + r["cohorts"]["control"] == n
    assert len(encode(r)) < 5 << 20
    for order in ("forward", "reverse"):
        for view in r[order]["by_view"].values():
            for result in view.values():
                total = result["all"]
                assert total["n"] == n
                assert total["failed"] == len(holes)
                assert total["unpublished"] == n - len(holes) - 3
                assert total["available"]["n"] == 3
                assert total["target_eligible"] == (
                    r["cohorts"]["request"] if suite == "ba1" else 0
                )

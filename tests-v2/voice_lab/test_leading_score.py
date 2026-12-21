"""CV163-S. Synthetic aliases and typed in-memory FT58-I2 doubles."""

from copy import deepcopy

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
    assert by_order["native"]["wla1"]["all"]["gained"]["proposal"] == 3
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


def test_oversize_must_already_have_fallen_back_to_native(monkeypatch):
    end = 10 * F + 112000
    args = _bank(monkeypatch, end=end, early=10 * F, bounded=10 * F)
    p = score.report(*args)["forward"]["by_view_change"]["base"]
    assert p["native_to_early"]["all"]["changed_rows"] == 0
    with pytest.raises(Invalid, match="cv163s_crop"):
        score.report(*_bank(monkeypatch, end=end, bounded=10 * F))


@pytest.mark.parametrize(
    "fault",
    [
        "dense",
        "wrong_slot",
        "key",
        "wave_mutable",
        "marks",
        "hole",
        "hole_move",
        "unpublished",
        "end",
        "padding",
        "closed",
        "no_clip",
        "clip_start",
        "parent",
        "secondary",
        "ambiguity",
        "solo",
        "cut",
        "bounded",
        "extra",
        "pcm_changed",
        "pcm_order",
        "pcm_mutable",
        "pcm_extra",
    ],
)
def test_inconsistent_views_or_catalog_rejected(monkeypatch, fault):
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
    elif fault == "marks":
        slots[1][2]["end"] = WAVE.size + 1
    elif fault == "hole":
        layout[-1]["key"] = row["key"]
    elif fault == "hole_move":
        # Move a hole and its row together, leaving every population unchanged.
        slots[-2], slots[-1] = (
            slots[-1],
            (slots[-2][0], WAVE, dict(slots[-2][2], profile="near")),
        )
        layout[-1]["key"], layout[-2]["key"] = layout[-2]["key"], None
    elif fault == "unpublished":
        layout[-2]["early"] = row["early"]
    elif fault == "end":
        row["early"]["end"] -= F // 2
    elif fault == "padding":
        row["early"]["start"] -= 1
    elif fault == "closed":
        row["bounded"]["closed"] = True
    elif fault == "no_clip":
        row["clip"] = None
    elif fault == "clip_start":
        row["clip"]["start"] -= F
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
    elif fault == "pcm_extra":
        pcm[sha(WAVE)] = WAVE
    with pytest.raises(Invalid):
        score.report(*args)


@pytest.mark.parametrize(
    "fault",
    [
        "reverse",
        "arms",
        "orders",
        "missing",
        "duplicate",
        "text",
        "samples",
        "clock",
        "extra_receipt",
        "receipt",
        "missing_empty",
        "unknown",
        "proposal",
    ],
)
def test_every_traversal_and_exact_receipt_union_is_required(monkeypatch, fault):
    suite, slots, pcm, layout, tapes, receipts = _bank(monkeypatch)
    tape = tapes["reverse"]["base"]
    if fault == "reverse":
        tape.reverse()
    elif fault == "arms":
        tapes["reverse"] = dict(reversed(tapes["reverse"].items()))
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
    with pytest.raises(Invalid):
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

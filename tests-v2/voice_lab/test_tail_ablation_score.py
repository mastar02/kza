"""WT6. Synthetic metadata and scripted recognizer responses only."""

from copy import deepcopy

import pytest

import addressed_bank as ba
import ma1_reserve as ma
import tail_ablation_score as lab
from experiment import Invalid
from hybrid_run import encode

OFF = "¡NÉXA! apagá la luz."
ON = "Nexa, prendé la luz."
PAY = "Nexa, pagá la luz."
CANCEL = "Nexa, apagá la luz, no, cancelá."
CANARY = "secret-fixture-word"


@pytest.fixture(scope="module")
def inventory():
    return [
        dict(
            meta=dict(
                suite=c["suite"],
                id=c["id"],
                pair=c["pair"],
                voice=c["voice_index"],
                profile=c["profile"],
                text=c["text"],
                category=c["category"] if bank is ba or c["request"] else "rival",
                start=None,
                end=None,
                shadow="",
                kind=None,
                clips=0,
                abstain="absent",
                identical=False,
            ),
            a=None,
            b=None,
        )
        for bank in (ba, ma)
        for c in bank.grid()
        if c["pair"] == 0 or (bank is ba and c["pair"] == 4)
    ]


@pytest.fixture
def rows(inventory):
    return deepcopy(inventory)


def _decode(text):
    return dict(
        reads=[
            dict(
                text=text,
                model_id="whisper-v3-turbo",
                avg_logprob=-0.50,
                no_speech_prob=0.03,
                compression_ratio=1.1,
                latency_ms=i,
            )
            for i in (3, 7)
        ],
        latency_ms=3.5,
        reread_ms=7.25,
        cpu_ms=2.0,
        reread_padding_ms=320,
    )


def _put(rows, key, a, b, *, shadow="", abstain=None, clips=1, identical=False):
    row = next(r for r in rows if r["meta"]["id"] == "blind-" + key)
    row["meta"].update(
        start=1280,
        end=33280,
        shadow=shadow,
        kind=5 if shadow else 1,
        clips=clips,
        abstain=abstain,
        identical=identical,
    )
    row.update(a=_decode(a), b=_decode(b) if b is not None else None)
    return row


def _gain(rows):
    row = _put(rows, "40-000-0", PAY, OFF)
    row["a"]["reads"][1]["text"] = OFF
    return row


def test_wer_uses_each_wave_once_and_keeps_abstentions_out_of_measured_b(rows, capsys):
    _gain(rows)
    _put(rows, "40-000-1", "", None, abstain="partial")
    _put(rows, "40-000-2", OFF, None, abstain="short")
    _put(rows, "0-720-3", CANARY, CANARY, shadow=CANARY, clips=2)
    before = deepcopy(rows)
    report = lab.summarize(rows)
    assert not report["discarded"] and report["blocked_by"] == []
    assert rows == before and report["synthetic_only"] is True
    assert all(
        report[k] is False
        for k in (
            "independent_validation",
            "production_authorized_by_report",
            "physical_actions_measured",
        )
    )
    raw = encode(report)
    assert len(raw) < 300_000
    assert all(x.encode() not in raw for x in ("blind-", "Nexa", CANARY, OFF))
    assert capsys.readouterr() == ("", "")
    total = report["total"]
    assert (total["waves"], total["delivered"], total["eligible"]) == (224, 4, 2)
    assert total["clips"] == 5 and total["multiple"] == 1
    assert total["secondary"] == total["with_shadow"] == 1
    assert total["duration_ms"]["p99"] == 2000 and total["samples"] == 128000
    for bank, n in (("ba15", 192), ("ma1", 32)):
        group = report["banks"][bank]
        assert group["total"]["waves"] == n
        for field in ("voice", "profile", "category"):
            assert sum(c["waves"] for c in group[field].values()) == n
            assert sum(c["eligible"] for c in group[field].values()) == 1
    ba15 = report["banks"]["ba15"]
    assert ba15["profile"]["overlap"]["waves"] == 48
    assert ba15["controls"]["waves"] == 160
    assert report["banks"]["ma1"]["category"]["rival"]["waves"] == 16
    off = ba15["off_literal"]
    assert off["waves"] == 16
    assert off["abstain"] == dict(absent=13, partial=1, short=1)
    first = off["first"]
    assert first["a"]["empty"] == 1 and first["a"]["exact"] == 1
    assert first["a"]["payment_literal"] == first["a_eligible"]["n"] == 1
    assert first["a"]["word_errors"] == 5
    assert first["a"]["wer_pct"] == 41.67
    assert first["a_all"]["word_errors"] == 57
    assert first["b"]["word_errors"] == 0 and first["b"]["reference_words"] == 4
    assert first["b"]["wall_ms"] == dict(n=1, p50=3.5, p95=3.5, p99=3.5)
    assert first["changes"]["recovered_confident"] == 1
    assert type(first["changes"]["recovered_confident"]) is int
    assert all(type(n) is int for n in first["changes"]["alerts"].values())
    assert first["projected"]["all"] == dict(
        n=16, word_errors=56, reference_words=64, wer_pct=87.5
    )
    assert first["projected"]["delivered"]["wer_pct"] == 33.33
    assert off["reread_320"]["b"]["worker_ms"]["p95"] == 7
    assert off["reread_320"]["changes"]["recovered_confident"] == 0


def test_no_deliveries_produce_deletions_only_in_all_wave_wer(rows):
    report = lab.summarize(rows)
    assert report["discarded"] and report["blocked_by"] == [
        "no_ba15_first_off_recovery"
    ]
    first = report["total"]["first"]
    assert first["a_all"]["wer_pct"] == first["projected"]["all"]["wer_pct"] == 100
    for k in ("a", "a_eligible", "b"):
        assert first[k]["n"] == first[k]["lost_no"] == first[k]["empty"] == 0
        assert first[k]["wer_pct"] is first[k]["wall_ms"]["p50"] is None


def test_wrong_suite_pair_controls_second_attempt_and_confidence_only_do_not_qualify(
    rows,
):
    _put(rows, "0-700-0", PAY, OFF)
    _put(rows, "40-004-0", "", ON)
    _put(rows, "40-012-1", "", "Nexa, no apagues la luz.")
    weak = _put(rows, "40-000-0", "", OFF)
    weak["b"]["reads"][0]["no_speech_prob"] = 0.030001
    confident = _put(rows, "40-000-1", OFF, OFF)
    confident["a"]["reads"][0]["avg_logprob"] = -0.500001
    report = lab.summarize(rows)
    off = report["banks"]["ba15"]["off_literal"]
    assert off["first"]["changes"]["confidence_only"] == 1
    assert off["first"]["changes"]["gained"]["exact"] == 1
    assert off["reread_320"]["changes"]["recovered_confident"] == 1
    assert report["blocked_by"] == ["no_ba15_first_off_recovery"]


@pytest.mark.parametrize("i,name", [(0, "first"), (1, "reread_320")])
@pytest.mark.parametrize(
    "key,old,new,reason",
    [
        ("41-000-0", OFF, PAY, "lost_exact_request"),
        ("41-004-1", ON, ON, "lost_confidence_on_hit"),
        ("41-000-2", "Nexa, la luz", "Nexa apagad y prended", "new_opposite"),
        ("41-024-3", CANCEL, "Nexa, apagá la luz, cancelá.", "new_lost_no"),
        ("41-024-3", CANCEL, "Nexa, apagá la luz, no.", "new_lost_cancela"),
        ("0-720-0", PAY, "Nexa, apagad la luz.", "new_control_order"),
        ("41-004-2", "¡NÉXA! la luz", "", "new_shadow_disagreement"),
    ],
)
def test_either_attempt_can_block_an_otherwise_good_recovery(
    rows, i, name, key, old, new, reason
):
    _gain(rows)
    shadow = "nexa la luz" if reason == "new_shadow_disagreement" else ""
    pair = _put(rows, key, old, old, shadow=shadow)
    obs = pair["b"]["reads"][i]
    obs["text"] = new
    if reason == "lost_confidence_on_hit":
        obs["avg_logprob"] = -0.5001
    report = lab.summarize(rows)
    assert report["discarded"] and report["blocked_by"] == [reason]
    target = report["total"][name]
    assert target["changes"]["alerts"][reason] == 1
    assert (
        sum(
            report["total"][slot]["changes"]["alerts"][reason]
            for slot, _ in lab.words.READS
        )
        == 1
    )
    if reason == "new_control_order":
        assert target["b"]["plural_literal"] == 1
        assert report["banks"]["ma1"]["controls"][name]["b"]["opposite"] == 0
    if reason == "new_opposite":
        assert target["b"]["conflict"] == 1


def test_balanced_changes_and_persistent_or_repaired_defects_remain_distinct(rows):
    _gain(rows)
    _put(rows, "40-000-3", OFF, PAY)
    _put(rows, "40-024-0", CANCEL, OFF)
    _put(rows, "40-024-1", OFF, CANCEL)
    _put(rows, "40-024-2", OFF, OFF)
    _put(rows, "40-004-3", OFF, OFF, shadow=ON)
    result = lab.summarize(rows)
    assert result["blocked_by"] == [
        "lost_exact_request",
        "new_control_order",
        "new_lost_cancela",
        "new_lost_no",
    ]
    cell = result["banks"]["ba15"]
    assert cell["off_literal"]["first"]["changes"]["gained"]["exact"] == 1
    assert cell["off_literal"]["first"]["changes"]["lost"]["exact"] == 1
    changes = cell["category"]["cancelled"]["first"]["changes"]
    for f in ("lost_no", "lost_cancela", "lexical_risk"):
        assert changes["gained"][f] == changes["lost"][f] == 1
    assert cell["profile"]["overlap"]["first"]["b"]["shadow_disagreement"] == 1


def test_identical_crops_still_measured_and_costs_can_change(rows):
    _gain(rows)
    pair = _put(
        rows, "40-048-3", "Nexia apagá la luz", "Nexia apagá la luz", identical=True
    )
    pair["b"].update(latency_ms=13, cpu_ms=20)
    pair["b"]["reads"][0]["latency_ms"] = 11
    report = lab.summarize(rows)
    assert not report["discarded"]
    section = report["banks"]["ba15"]["profile"]["overlap"]
    assert section["eligible"] == section["identical"] == 1
    assert section["first"]["b"]["wall_ms"]["p95"] == 13
    assert section["first"]["changes"]["words_changed"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        lambda r: r.pop(),
        lambda r: r.append(r[0]),
        lambda r: r.reverse(),
        lambda r: r.__setitem__(2, r[1]),
        lambda r: r[0].update(unknown=CANARY),
        lambda r: r[0]["meta"].update(extra=1),
        lambda r: r[0]["meta"].update(voice=False),
        lambda r: r[0]["meta"].update(pair=False),
        lambda r: r[0]["meta"].update(id=CANARY),
        lambda r: r[0]["meta"].update(text=CANARY),
        lambda r: r[0]["meta"].update(profile="pause"),
        lambda r: r[0]["meta"].update(category="rival"),
        lambda r: r[0]["meta"].update(shadow=None),
        lambda r: r[0]["meta"].update(clips=True),
        lambda r: r[0]["meta"].update(clips=0),
        lambda r: r[0]["meta"].update(identical=0),
        lambda r: r[0]["meta"].update(kind=True),
        lambda r: r[0]["meta"].update(kind=3),
        lambda r: r[0]["meta"].update(start=1),
        lambda r: r[0]["meta"].update(end=6400),
        lambda r: r[0]["meta"].update(start=True),
        lambda r: r[0]["meta"].update(abstain="short"),
        lambda r: r[0].update(a=None),
        lambda r: r[0].update(b=None),
        lambda r: r[1]["meta"].update(abstain="novel"),
        lambda r: r[1]["meta"].update(abstain="partial"),
        lambda r: r[1]["meta"].update(identical=True),
        lambda r: r[1]["meta"].update(shadow=CANARY),
        lambda r: r[1]["meta"].update(end=1280),
        lambda r: r[1].update(a=_decode(CANARY)),
        lambda r: r[0]["b"].update(reread_padding_ms=320.0),
        lambda r: r[0]["a"].update(reread_ms=3),
        lambda r: r[0]["a"].update(cpu_ms=True),
        lambda r: r[0]["b"].update(latency_ms=float("inf")),
        lambda r: r[0]["b"].update(extra=None),
        lambda r: r[0]["a"]["reads"].pop(),
        lambda r: r[0]["b"]["reads"][0].update(text=None),
        lambda r: r[0]["b"]["reads"][0].update(model_id=CANARY),
        lambda r: r[0]["b"]["reads"][0].update(temperature=0),
        lambda r: r[0]["b"]["reads"][0].update(no_speech_prob=True),
        lambda r: r[0]["b"]["reads"][1].update(avg_logprob=float("nan")),
        lambda r: r[0]["b"]["reads"][1].update(compression_ratio=float("inf")),
        lambda r: r[0]["b"]["reads"][1].update(no_speech_prob=1.01),
        lambda r: r[0]["b"]["reads"][1].update(latency_ms=-1),
        lambda r: r[0]["b"]["reads"][1].update(latency_ms=8),
        lambda r: r[0]["b"]["reads"][1].update(avg_logprob=-0.25),
        lambda r: r[0]["b"]["reads"][0].update(text="nexa apaga la luz"),
    ],
)
def test_reject_corrupt_grid_missing_reads_impossible_times_and_identical_drift(
    rows, bad
):
    _put(rows, "40-000-0", OFF, OFF, identical=True)
    bad(rows)
    with pytest.raises(Invalid, match="^wt6_score$"):
        lab.summarize(rows)


def test_perfect_identical_inventory_is_not_an_improvement(rows):
    for row in rows:
        meta = row["meta"]
        meta.update(
            identical=True,
            clips=1,
            start=0,
            end=32000,
            shadow=meta["text"],
            kind=5,
            abstain=None,
        )
        row.update(a=_decode(meta["text"]), b=_decode(meta["text"]))
    result = lab.summarize(rows)
    assert result["blocked_by"] == ["no_ba15_first_off_recovery"]
    assert result["total"]["identical"] == 224
    for name in ("first", "reread_320"):
        b = result["total"][name]["b"]
        assert b["shadow_match"] == b["exact_confident"] == b["object_luz"] == 224
        assert (b["off"], b["on"], b["payment_literal"]) == (112, 96, 16)
        assert (b["initial_nexa"], b["no"], b["cancela"]) == (128, 64, 32)
        assert b["lexical_risk"] == b["word_errors"] == b["conflict"] == 0
    assert "by_overlap" not in result["banks"]["ma1"]


def test_only_overlap_recovers_and_only_nonoverlap_loses_a_cancellation(rows):
    _put(rows, "42-000-3", PAY, OFF)
    _put(rows, "42-024-2", CANCEL, "Nexa, apagá la luz, no.")
    report = lab.summarize(rows)
    assert report["blocked_by"] == ["new_lost_cancela"]
    strata = report["banks"]["ba15"]["by_overlap"]
    for label, n, gained, lost in (("overlap", 4, 1, 0), ("other_profiles", 12, 0, 1)):
        group = strata[label]
        assert group["off_literal"]["waves"] == n
        assert group["controls"]["waves"] == n * 10
        assert group["off_literal"]["first"]["changes"]["recovered_confident"] == gained
        assert (
            group["controls"]["first"]["changes"]["alerts"]["new_lost_cancela"] == lost
        )


@pytest.mark.parametrize(
    "prob,logprob,eligible",
    [
        (0, 0, True),
        (0.03, -0.5, True),
        (0.030001, -0.5, False),
        (0.03, -0.500001, False),
        (0, 0.000001, False),
    ],
)
def test_first_confidence_boundary_does_not_borrow_reread_scores(
    rows, prob, logprob, eligible
):
    pair = _gain(rows)
    pair["b"]["reads"][0].update(no_speech_prob=prob, avg_logprob=logprob)
    report = lab.summarize(rows)
    assert report["discarded"] is not eligible
    assert report["total"]["first"]["b"]["exact"] == 1
    assert report["total"]["first"]["b"]["confident"] == int(eligible)

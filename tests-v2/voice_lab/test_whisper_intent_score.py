"""WIC1. Real recipe labels with invented logits and publication ordinals."""

from copy import deepcopy
import math

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode
import spanish_adapter_inputs as inputs
import whisper_intent_score as score

OFF = (8, 0, 0)
ON = (0, 8, 0)
REJECT = (0, 0, 8)
ASK_OFF = "¡Nexa, apagá la luz!"
CANARY = "synthetic-never-emit"


@pytest.fixture(scope="module")
def labels():
    result = []
    for suite, source in (
        ("ks2", inputs.speaker_reserve),
        ("lq1", inputs.modal_reserve),
        ("ma1", inputs.ma1_reserve),
    ):
        for case in source.grid():
            result.append(dict(suite=suite, **{k: case[k] for k in inputs.q.FIELDS}))
    return tuple(result)


@pytest.fixture
def trial(labels):
    logits = np.full((2119, 3), REJECT, dtype="<f4")
    rows = []
    cursor = 0
    # Preserve the per-bank publication and sharing counts with invented
    # intervals. Two cur publications for the first request and control.
    for n, cur, h90, shared, literal, control in (
        (216, 79, 141, 56, 0, 36),
        (288, 113, 186, 86, 18, 36),
        (640, 337, 510, 249, 0, 80),
    ):
        for j in range(n):
            row = dict(labels[len(rows)], whole=cursor, cur=[], h90=[])
            cursor += 1
            for arm, count in (("cur", cur - 2), ("h90", h90)):
                if j >= count:
                    continue
                if arm == "h90" and j < shared:
                    row[arm].append(dict(row["cur"][0], kind=5))
                    continue
                for cut in range(1 + (arm == "cur" and j in (0, control))):
                    # One complete local gain and one correctable Turbo risk
                    # per bank and arm. No other direction evidence by default.
                    if j == literal and not cut:
                        assert row["expected"] == "off"
                        logits[cursor] = OFF
                    text = ASK_OFF if j == control and not cut else ""
                    row[arm].append(
                        dict(
                            index=cursor,
                            kind=1,
                            complete=True,
                            turbo=text,
                            shadow=CANARY,
                        )
                    )
                    cursor += 1
            rows.append(row)
    assert cursor == len(logits)
    return tuple(rows), logits


def edit(trial, n, *, cut=0, arm="cur", text=None, complete=None, vote=None):
    rows, logits = trial
    r = rows[n]
    i = r[arm][cut]["index"]
    for c in r["cur"] + r["h90"]:
        if c["index"] == i:
            if text is not None:
                c["turbo"] = text
            if complete is not None:
                c["complete"] = complete
    if vote is not None:
        logits[i] = vote


def test_all_groups_conserve_their_denominators_without_text_or_authority(
    trial, capsys
):
    rows, x = trial
    before = deepcopy(rows)
    x.setflags(write=False)
    result = score.summarize(*trial)
    assert before == rows and result == score.summarize(*trial)
    assert result["waves"] == 1144 and result["signals"] == 2119
    assert result["synthetic_only"] is True
    for key in (
        "independent_validation",
        "production_authorized_by_report",
        "physical_actions_measured",
    ):
        assert result[key] is False
    assert result["blocked_by"] == {"class": [], "strict": [], "agreement": []}
    for name, n, literals, local, cur, h90 in (
        ("ks2", 216, 9, 27, 79, 141),
        ("lq1", 288, 12, 48, 113, 186),
        ("ma1", 640, 16, 112, 337, 510),
    ):
        bank = result["banks"][name]
        assert bank["off_literal"]["n"] == literals
        assert bank["local_off"]["n"] == local
        assert bank["controls"]["n"] == n // 2
        assert bank["switches"]["n"] + bank["other_requests"]["n"] == n // 2
        for arm, total in (("cur", cur), ("h90", h90)):
            assert (
                sum(
                    bank[g][arm]["all"]["class"]["n"]
                    for g in ("switches", "other_requests", "controls")
                )
                == total
            )
            for g in bank.values():
                assert set(g["whole"]) == {"class", "strict"}
                a = g[arm]
                assert a["published"] + a["missing"] == g["n"]
                assert (
                    a["first"]["class"]["n"]
                    == a["first_complete"]["class"]["n"]
                    == a["published"]
                )
                for view in ("first", "first_complete", "all"):
                    for m in ("class", "strict", "agreement", "turbo"):
                        counts = a[view][m]
                        assert (
                            sum(
                                counts[k]
                                for k in (
                                    "abstain",
                                    "opposite",
                                    "unexpected",
                                    "correct_direction",
                                )
                            )
                            == counts["n"]
                        )
            first = bank["off_literal"][arm]["first_complete"]
            assert first["strict_vs_turbo"]["gained"]["correct_direction"] == 1
            assert first["agreement"]["correct_direction"] == 0
            risks = bank["controls"][arm]["any_control"]
            assert risks["agreement_vs_turbo"]["lost"]["unexpected"] == 1
    raw = encode(result).decode().lower()
    assert not any(
        s in raw
        for s in (
            CANARY,
            "nexa,",
            "blind-",
            "apag",
            "la luz",
            '"id"',
            '"index"',
            '"text"',
        )
    )
    assert capsys.readouterr() == ("", "")


def test_named_light_never_repairs_local_denominator_or_escapes_inversion_gate(trial):
    rows, _ = trial
    for start, named, pair in ((0, 9, 3), (504, 504 + 56, 14)):
        assert rows[named]["expected"] == "off" and rows[named]["pair"] == pair
        assert "del escritorio" in rows[named]["text"]
        edit(trial, start, vote=REJECT)
        edit(trial, named, vote=OFF)
        edit(trial, named + 1, vote=ON)
    r = score.summarize(*trial)
    for name in ("ks2", "ma1"):
        bank = r["banks"][name]
        for arm in ("cur", "h90"):
            switch = bank["switches"][arm]["first_complete"]["strict"]
            assert switch["correct_direction"] == switch["opposite"] == 1
            assert (
                bank["local_off"][arm]["first_complete"]["strict"]["correct_direction"]
                == 0
            )
            for reason in ("no_local_off_gain", "opposite"):
                assert f"{name}.{arm}.{reason}" in r["blocked_by"]["strict"]


def test_unique_argmax_confidence_and_finite_float32_extremes():
    x = np.zeros((2119, 3), dtype="<f4")
    edge = np.float32(math.log(38))  # exp(x)/(exp(x)+2) = .95
    below, above = (np.nextafter(edge, np.float32(t)) for t in (0, 10))
    large = np.finfo(x.dtype).max
    x[:9] = [
        (0, 0, 0),
        (3, 3, 0),
        (0, 4, 4),
        (5, 0, 5),
        REJECT,
        (below, 0, 0),
        (0, above, 0),
        (large, -large, 0),
        (-large, large, large),
    ]
    with np.errstate(all="raise"):
        votes = score._votes(x)
    assert votes[:9] == [(None, None)] * 5 + [
        ("off", None),
        ("on", "on"),
        ("off", "off"),
        (None, None),
    ]


@pytest.mark.parametrize(
    "text,want",
    [
        ("¡NEXA, APAGA\u0301 LA LUZ!", "off"),
        ("Nexa, prendé el escritorio.", "on"),
        ("Nexa, apagad la luz.", "off"),
        ("Nexa, encended.", "on"),
        ("Ñexa, apagá la luz", None),
        ("Nesa, apagá la luz", None),
        ("Che, Nexa apagá", None),
        ("Nexa, no prendas la luz", None),
        ("Nexa, jamás enciendas", None),
        ("Nexa, apagá y apagá", None),
        ("Nexa, apagad y prendé", None),
        ("Nexa, pagar la luz", None),
        ("", None),
    ],
)
def test_turbo_uses_only_the_registered_lexical_screen(text, want):
    assert score._turbo(text) == want


def test_a_later_complete_cut_never_repairs_the_first_or_a_missing_wave(trial):
    edit(trial, 0, complete=False)
    edit(trial, 0, cut=1, vote=OFF)
    r = score.summarize(*trial)
    ks = r["banks"]["ks2"]
    g = ks["off_literal"]["cur"]
    assert g["first"]["strict"]["correct_direction"] == 1
    assert g["first"]["strict"]["partial_proposal"] == 1
    assert g["all"]["strict"]["correct_direction"] == 2
    assert g["first_complete"]["strict"]["correct_direction"] == 0
    assert g["first_complete"]["strict"]["n"] == g["published"] - 1
    assert g["missing"] > 0 and g["multiple"] == 1
    for arm in ("cur", "h90"):
        assert f"ks2.{arm}.partial_proposal" in r["blocked_by"]["strict"]
        assert f"ks2.{arm}.no_local_off_gain" in r["blocked_by"]["strict"]


def test_one_lost_direction_blocks_despite_two_gains_and_no_net_loss(trial):
    edit(trial, 1, text=ASK_OFF)
    edit(trial, 2, vote=OFF)
    r = score.summarize(*trial)
    delta = r["banks"]["ks2"]["local_off"]["cur"]["first_complete"]["strict_vs_turbo"]
    assert (
        delta["gained"]["correct_direction"] == 2
        and delta["lost"]["correct_direction"] == 1
    )
    for reasons in r["blocked_by"].values():
        assert reasons == [f"ks2.{a}.lost_correct_direction" for a in ("cur", "h90")]


def test_agreement_requires_strict_on_that_exact_publication(trial):
    # A class-only correct vote cannot corroborate Turbo. A strict vote on
    # the second interval must not authorize the first either.
    edit(trial, 0, text=ASK_OFF, vote=(1, 0, 0))
    edit(trial, 0, cut=1, text=ASK_OFF, vote=OFF)
    r = score.summarize(*trial)
    cuts = r["banks"]["ks2"]["off_literal"]["cur"]
    assert cuts["first"]["class"]["correct_direction"] == 1
    assert cuts["first"]["strict"]["correct_direction"] == 0
    assert cuts["first"]["agreement"]["correct_direction"] == 0
    assert cuts["all"]["agreement"]["correct_direction"] == 1
    assert "ks2.cur.lost_correct_direction" in r["blocked_by"]["agreement"]


def test_agreement_cannot_trade_one_turbo_hit_on_a_partial_for_reduced_risk(trial):
    edit(trial, 0, cut=1, text=ASK_OFF, complete=False, vote=REJECT)
    r = score.summarize(*trial)
    delta = r["banks"]["ks2"]["off_literal"]["cur"]["all"]["agreement_vs_turbo"]
    assert delta["lost"]["risky"] == delta["lost"]["correct_direction"] == 1
    assert r["blocked_by"]["agreement"] == ["ks2.cur.lost_correct_direction"]


def test_compensating_control_changes_and_a_later_risk_are_not_hidden(trial):
    edit(trial, 37, vote=OFF)
    r = score.summarize(*trial)
    c = r["banks"]["ks2"]["controls"]["cur"]["any_control"]
    assert c["strict"]["unexpected"] == c["turbo"]["unexpected"] == 1
    for side in ("gained", "lost"):
        assert c["strict_vs_turbo"][side]["unexpected"] == 1
    assert "ks2.cur.unexpected_controls" in r["blocked_by"]["strict"]
    edit(trial, 36, cut=1, vote=ON, text="Nexa, prendé", complete=False)
    r = score.summarize(*trial)
    c = r["banks"]["ks2"]["controls"]["cur"]
    assert c["first"]["agreement"]["unexpected"] == 0
    assert c["any_control"]["agreement"]["unexpected"] == 1
    assert c["all"]["turbo"]["unexpected"] == 2
    assert c["any_control"]["turbo"]["unexpected"] == 1
    assert c["any_control"]["turbo"]["abstain"] == c["published"] - 1
    assert set(r["blocked_by"]["agreement"]) == {
        "ks2.cur.unexpected_controls",
        "ks2.cur.partial_proposal",
    }


def test_room_direction_other_requests_and_no_possible_agreement_gain(trial):
    rows, x = trial
    assert rows[20]["expected"] == "room_off" and rows[32]["expected"] == "time"
    x[rows[20]["whole"]] = OFF
    x[rows[32]["whole"]] = ON
    x[rows[36]["whole"]] = OFF
    edit(trial, 20, vote=ON)
    edit(trial, 32, vote=ON, text="Nexa, encendé")
    edit(trial, 36, text="")
    r = score.summarize(*trial)
    ks = r["banks"]["ks2"]
    assert ks["switches"]["whole"]["strict"]["correct_direction"] == 1
    assert ks["local_off"]["whole"]["strict"]["correct_direction"] == 0
    assert ks["switches"]["cur"]["first"]["strict"]["opposite"] == 1
    assert {
        "ks2.whole.unexpected_controls",
        "ks2.whole.unexpected_other_requests",
        "ks2.cur.opposite",
    } <= set(r["blocked_by"]["strict"])
    assert {"ks2.cur.no_risk_reduction", "ks2.cur.unexpected_other_requests"} <= set(
        r["blocked_by"]["agreement"]
    )


@pytest.mark.parametrize(
    "fault",
    [
        "nan",
        "infinity",
        "shape",
        "count",
        "type",
        "endian",
        "list",
        "labels",
        "whole",
        "duplicate",
        "bounds",
        "kind",
        "shared",
        "complete",
        "turbo",
    ],
)
def test_invalid_inputs_fail_without_disclosure(trial, fault):
    rows, x = trial
    clip = rows[0]["cur"][0]
    if fault == "nan":
        x[-1, -1] = np.nan
    elif fault == "infinity":
        x[0, 0] = -np.inf
    elif fault == "shape":
        x = x.T
    elif fault == "count":
        x = x[:-1]
    elif fault == "type":
        x = x.astype("<f8")
    elif fault == "endian":
        x = x.astype(">f4")
    elif fault == "list":
        rows = list(rows)
    elif fault == "labels":
        rows[0]["text"] = CANARY
    elif fault == "whole":
        rows[0]["whole"] = False
    elif fault == "duplicate":
        rows[2]["id"] = rows[1]["id"]
    elif fault == "bounds":
        clip["index"] = 2119
    elif fault == "kind":
        clip["kind"] = True
    elif fault == "shared":
        rows[0]["h90"][0]["turbo"] = CANARY
    elif fault == "complete":
        clip["complete"] = 1
    else:
        clip["turbo"] = None
    with pytest.raises(Invalid, match="^wic1_score$"):
        score.summarize(rows, x)

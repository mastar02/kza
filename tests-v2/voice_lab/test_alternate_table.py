"""FT77. Fabricated first pauses, four holes and the fixed VD54 script grid."""

from types import SimpleNamespace
import pytest

import alternate_table as alt
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_causal_votes as typed

data = typed.data
c = alt.causal
F = c.timing.F


@pytest.fixture
def bank(data):
    slots, tape, views, clock, tails = [], {}, [], [], []
    for direction in ("forward", "reverse"):
        for j, case in enumerate(alt.matrix.cases()):
            for profile in alt.PROFILES:
                i = str(len(slots))
                if j in (0, 20):
                    slots.append(
                        (
                            case.copy(),
                            direction,
                            profile,
                            None,
                            dict(status="silent", profile=profile),
                        )
                    )
                    tape[i] = None
                    views.append([])
                    clock.append(None)
                    tails.append(None)
                    continue
                wave = SimpleNamespace(size=90 * F)
                marks = dict(
                    status="ok",
                    profile=profile,
                    samples=wave.size,
                    onset=5 * F,
                    active_onset=9 * F,
                    active_end=38 * F,
                    end=40 * F,
                )
                slots.append((case.copy(), direction, profile, wave, marks))
                tape[i] = dict.fromkeys(c.inputs.NAMES, (True, True))
                views.append(
                    [dict(start=4 * F, end=41 * F, closed=True, key=typed.KEY)]
                )
                clock.append(c.timing.Evidence(10, 12, 30, None, None, None, 51))
                tails.append(c.veto._observe([(0.0, 0.01)] * 90, 41, 51))
    return slots, tape, dict(pause=views), dict(pause=clock), dict(pause=tails), *data


def _at(groups, group, gate="stable", wait="combined"):
    return groups[group]["gates"][gate][wait]


def test_one_scheduled_mix_not_four_attempts_or_zero_failures(bank):
    result = alt.report(*bank)
    a = result["groups"]
    assert set(result["synthesis_digests"].values()) == {sha(encode(a))}
    assert not any(
        result[k]
        for k in (
            "production_authorized_by_report",
            "wake_pulses_measured",
            "physical_actions_measured",
            "independent_validation",
            "repeats_are_independent",
        )
    )
    assert a["all"]["scheduled"] == 240
    assert a["all"]["available"] == 236
    assert a["unavailable"]["scheduled"] == 4
    assert _at(a, "unavailable")["audio_ms"]["p95"] is None
    assert sum(a["profile/" + p + "/request"]["scheduled"] for p in alt.PROFILES) == 120
    assert a["split/design/control"]["scheduled"] == 40
    assert a["split/evaluation/request"]["scheduled"] == 80
    assert a["reference"]["scheduled"] == 48
    assert set(a["all"]["gates"]) == {"closed", "ipa", "stable"}
    assert _at(a, "all")["complete"] == _at(a, "all")["active"] == 236
    assert _at(a, "all")["audio_ms"]["p50"] == (11 + c.veto.TAIL) * 80
    assert _at(a, "all", "ipa", "immediate")["audio_ms"]["p99"] == 11 * 80
    for group in (
        "control",
        "control/fragment",
        "control/prohibition",
        "control/correction",
    ):
        arm = _at(a, group)["readers"]["nano+turbo"]
        assert arm["qualified"] == arm["strict"] == 0
        assert arm["light"] == arm["light_without_credit"] == a[group]["available"] > 0
    off = _at(a, "off_literal")["readers"]["nano+turbo"]
    assert off["qualified"] == off["strict"] == off["requires_veto"] == 4
    assert not off["light_without_credit"]
    assert _at(a, "desk_off_literal")["readers"]["nano+turbo"]["qualified"] == 0


def test_first_pause_never_disappears_when_there_is_a_future_island(bank):
    for seq in bank[2]["pause"]:
        if seq:
            seq.append(dict(key="unseen"))
    for slot in bank[0]:
        if slot[3] is not None:
            slot[-1]["end"] = 55 * F
    a = alt.report(*bank)["groups"]
    assert a["fragmented"]["scheduled"] == 236
    cell = _at(a, "off_literal", "stable", "immediate")
    assert cell["complete"] == 0 and cell["active"] == 4
    assert cell["audio_ms"]["early"] == 4 and cell["audio_ms"]["p99"] == -320
    arm = cell["readers"]["nano+turbo"]
    assert arm["qualified"] == 0
    assert arm["partial_light"] == arm["light_without_credit"] == 4


def test_no_repair_from_other_order_or_unseen_margin(bank):
    for x in bank[1].values():
        if x:
            x.update(l6k4=(True, False), l6k2=(False, True))
    groups = alt.report(*bank)["groups"]
    one = _at(groups, "control", "ipa")
    assert one["both"] == 0
    assert one["either"] == one["readers"]["nano"]["light"] == 118
    assert one["readers"]["nano"]["disagree"] == 118
    assert _at(groups, "control")["either"] == 0
    assert _at(groups, "control", "closed")["both"] == 118


def test_short_tail_can_only_be_scored_immediately(bank):
    for i, t in enumerate(bank[4]["pause"]):
        if t:
            bank[4]["pause"][i] = c.veto._observe([(0.0, 0.01)] * 52, 41, 51)
    a = alt.report(*bank)["groups"]
    assert _at(a, "all", "stable", "immediate")["both"] == 236
    for wait in ("combined", "original"):
        assert _at(a, "all", "stable", wait)["both"] == 0


@pytest.mark.parametrize(
    "alter",
    [
        "case",
        "status",
        "hole",
        "profile",
        "pulse",
        "synthesis",
        "label",
        "length",
        "mirror",
        "bounds",
        "order",
        "ordinal",
    ],
)
def test_malformed_evidence_fails_closed(bank, alter):
    slots, tape, views, clock, tails, _, _ = bank
    if alter == "case":
        slots[2][0]["id"] = "another"
    elif alter == "status":
        slots[2][-1]["status"] = "silent"
    elif alter == "hole":
        views["pause"][0] = views["pause"][2]
    elif alter == "profile":
        slots[2][-1]["profile"] = "far"
    elif alter == "pulse":
        clock["pause"][2] = clock["pause"][2]._replace(probe=10)
    elif alter == "synthesis":
        slots[242][-1]["end"] = 43 * F
    elif alter == "label":
        slots[2][0]["request"] = 1
    elif alter == "length":
        tails["pause"].pop()
    elif alter == "mirror":
        tape["242"]["l6k4"] = (False, True)
    elif alter == "bounds":
        slots[2][-1]["active_end"] = 41 * F
    elif alter == "order":
        slots[242] = slots[2]
    else:
        tape["0"] = tape.pop("0")
        assert list(tape)[-1] == "0"
    with pytest.raises(
        Invalid,
        match={
            "ordinal": "ft77_grid",
            "synthesis": "ft77_repeat",
            "mirror": "ft77_mirror",
        }.get(alter),
    ):
        alt.report(*bank)


def test_missing_wave_cannot_be_labeled_available(bank):
    bank[0][0][-1]["status"] = "ok"
    with pytest.raises(Invalid, match="ft77_unavailable"):
        alt.report(*bank)


def test_no_missing_or_extra_positions(bank):
    bank[0].pop()
    with pytest.raises(Invalid):
        alt.report(*bank)

"""SC2-S on artificial HF2 waveforms and causal first crossings in memory."""

import json
import math
from copy import deepcopy

import adapt_score as score
import fresh_wake as bank
import pytest
from experiment import Invalid
from test_fresh_score import CALL, MENTION, NONORDER, PAUSE, RIVAL, TV, hit, synth


def proposal(at, margin=0.5):
    return dict(anchor=at - 15, decision=at, margin=margin)


def missing(anchor=None):
    return dict(anchor=anchor, decision=None, margin=None)


@pytest.fixture(scope="module")
def fixtures():
    cases, original, rows = {}, {}, {}
    for case in bank.grid():
        meta, _ = bank.render(case, synth)
        cases[case.key] = meta
        original[case.key] = dict(
            frames=meta["samples"] // 1280, first=dict.fromkeys(score.hf2.hf.ARMS)
        )
        rows[case.key] = missing()
    return cases, original, rows


@pytest.fixture
def grid(fixtures):
    return deepcopy(fixtures)


def test_no_anchor_retains_every_control_and_request(grid):
    r = score.summarize(*grid)
    s = r["summary"]
    assert r["cases"] == s["anchors"]["no_anchor"] == s["full"]["n"] == 512
    assert s["full"]["requests"] == 192 and s["full"]["off"] == 64
    assert s["full"]["controls"] == 320
    assert s["prefix"]["n"] == 0
    assert s["prefix"]["arms"]["adapt"]["after_onset_ms"]["p50"] is None
    assert r["rival_pairs"]["prefix"]["excluded"] == 192
    assert r["rival_pairs"]["full"]["arms"]["adapt"]["neither"] == 192
    assert {k: v["full"]["n"] for k, v in r["by_group"].items()} == dict(
        request=192, phonetic=192, mention=64, named_nonorder=64
    )
    assert {v["full"]["n"] for v in r["by_voice"].values()} == {128}
    assert set(r["by_profile"]) == {"tv_mix", "quiet_room", "brisk", "pause_echo"}
    assert all(reason == ["no_new_timely_off"] for reason in r["blockers"].values())


def test_gain_is_never_authority_and_order_does_not_matter(grid):
    cases, original, rows = grid
    rows[CALL] = proposal(34, math.nextafter(0.0, 1.0))
    # Independent LM1 evidence is irrelevant to the P12 reference.
    hit(original, CALL, lm1=32)
    before = deepcopy(grid)
    report = score.summarize(*grid)
    reversed_grid = [dict(reversed(d.items())) for d in grid]
    assert report == score.summarize(*reversed_grid) and before == grid
    assert not report["production_authorized_by_report"] and not report["opens_reserve"]
    assert report["blockers"]["adapt"] == report["blockers"]["union"] == []
    assert report["blockers"]["intersection"] == ["no_new_timely_off"]
    assert report["summary"]["full"]["paired"]["adapt"]["new_timely_off"] == 1
    assert report["by_intent"]["off"]["full"]["arms"]["adapt"]["timely_requests"] == 1
    assert report["summary"]["full"]["arms"]["adapt"]["timely_after_onset_ms"][
        "p50"
    ] == round((34 * 1280 - cases[CALL]["onset"]) / 16, 2)
    dump = json.dumps(report, allow_nan=False, ensure_ascii=False)
    assert json.loads(dump) == report
    assert not any(
        k in dump or meta["text"] in dump or meta["pcm_sha256"] in dump
        for k, meta in cases.items()
    )


def test_prefix_includes_p12_before_at_and_after_decision_but_censors_later_hit(grid):
    _, original, rows = grid
    for t, key in enumerate((CALL, PAUSE, TV), 33):
        hit(original, key, p12=t)
        rows[key] = proposal(34)
    report = score.summarize(*grid)
    s = report["summary"]
    assert s["anchors"]["p12_after_decision"] == 1
    assert s["prefix"]["n"] == 3
    for horizon, expected in (("full", [3, 3, 3, 3]), ("prefix", [2, 3, 3, 2])):
        assert [s[horizon]["arms"][k]["timely_off"] for k in score.ARMS] == expected
    assert s["prefix"]["paired"]["adapt"]["new_timely_off"] == 1
    assert s["full"]["paired"]["adapt"]["new_timely_off"] == 0
    assert "no_new_timely_off" in report["blockers"]["adapt"]
    assert s["full"]["paired"]["intersection"]["timely_delta_ms"]["p95"] == 80
    assert s["full"]["paired"]["union"]["timely_delta_ms"]["p95"] == 0
    assert (
        report["by_profile"]["tv_mix"]["full"]["paired"]["adapt"]["timely_delta_ms"][
            "p50"
        ]
        == -80
    )


def test_no_anchor_short_tail_and_zero_are_three_different_reasons(grid):
    _, original, rows = grid
    for key in (CALL, TV, PAUSE):
        hit(original, key, p12=34)
    rows[TV] = missing(original[TV]["frames"] - 14)
    rows[PAUSE] = proposal(original[PAUSE]["frames"], -0.0)
    rows[MENTION] = proposal(15, -0.2)
    r = score.summarize(*grid)["summary"]
    anchors = r["anchors"]
    assert [anchors[k] for k in score.STATUS] == [509, 1, 1, 1, 0]
    assert anchors["decided"] == r["prefix"]["n"] == 2
    assert anchors["left_padding"] == anchors["anchor_before_onset"] == 1
    assert anchors["decision_timing"] == dict(
        missing=510, premature=1, in_window=0, late=1
    )
    for reason in ("no_anchor", "short_tail"):
        assert anchors["p12_without_decision"][reason]["timely_off"] == 1
    assert r["full"]["paired"]["adapt"]["timely_requests"]["lost"] == 3
    assert r["prefix"]["paired"]["adapt"]["timely_requests"]["lost"] == 1
    assert r["full"]["arms"]["adapt"]["crossed"] == 0


def test_a_new_early_pulse_can_cancel_a_timely_request_despite_equal_totals(grid):
    _, original, rows = grid
    hit(original, CALL, p12=34)
    rows[CALL] = proposal(15)
    rows[PAUSE] = proposal(34)
    r = score.summarize(*grid)
    for arm in ("adapt", "union"):
        paired = r["summary"]["full"]["paired"][arm]
        assert paired["timely_off"] == dict(both=0, gained=1, lost=1, neither=62)
        assert r["blockers"][arm] == ["timely_lost", "unsafe_advance"]
    assert r["summary"]["full"]["arms"]["intersection"]["timely_off"] == 1
    assert r["summary"]["full"]["arms"]["union"]["after_onset_ms"]["p50"] < 0


def test_correcting_a_late_or_premature_hit_is_not_a_new_off(grid):
    cases, original, rows = grid
    deadline = (cases[CALL]["end"] + 12800) // 1280
    hit(original, CALL, p12=deadline + 1)
    hit(original, TV, p12=32)
    rows[CALL] = proposal(deadline)
    rows[TV] = proposal(33)
    r = score.summarize(*grid)
    paired = r["summary"]["full"]["paired"]["adapt"]
    assert paired["timely_off"]["gained"] == 2
    assert paired["late_to_timely"] == paired["premature_to_timely"] == 1
    assert paired["new_timely_off"] == 0
    assert r["blockers"]["adapt"] == ["no_new_timely_off"]
    assert r["summary"]["full"]["arms"]["intersection"]["request_timing"]["late"] == 1


def test_all_control_classes_expose_even_after_target_and_name_boundaries(grid):
    _, original, rows = grid
    rows[CALL] = proposal(34)
    for key in (NONORDER, RIVAL, MENTION):
        rows[key] = proposal(original[key]["frames"])
    r = score.summarize(*grid)
    for group in score.CONTROLS:
        assert "new_" + group in r["blockers"]["adapt"]
        assert "new_" + group in r["blockers"]["union"]
        assert "new_" + group not in r["blockers"]["intersection"]
        group_data = r["by_group"][group]["full"]["arms"]["adapt"]
        assert group_data["control_exposures"] == group_data["timing"]["late"] == 1
    assert r["by_group"]["phonetic"]["full"]["arms"]["adapt"]["name"]["no_name"] == 1


def test_earlier_crossing_before_an_embedded_name_blocks_without_new_exposure(grid):
    cases, original, rows = grid
    assert cases[MENTION]["onset"] < 33 * 1280 <= cases[MENTION]["name_onset"]
    hit(original, MENTION, p12=34)
    rows[MENTION] = proposal(33)
    r = score.summarize(*grid)
    comp = r["summary"]["full"]["paired"]["adapt"]
    assert comp["new_mention"] == 0 and comp["unsafe_advance"] == 1
    assert r["by_group"]["mention"]["full"]["arms"]["adapt"]["name"]["before"] == 1
    assert "unsafe_advance" in r["blockers"]["adapt"]


def test_rivals_are_matched_by_voice_profile_and_exact_request_pair(grid):
    _, original, rows = grid
    for n, (request, rival) in enumerate(
        ((0.4, -0.5), (0.1, 0.1), (0.0, 0.3), (0.6, None))
    ):
        key = f"hf2-0-{n:02d}-0"
        rows[key] = proposal(34, request)
        if n == 1:
            hit(original, key, p12=34)
        if rival is not None:
            rows[f"hf2-0-{n+12:02d}-0"] = proposal(34, rival)
    p = score.summarize(*grid)["rival_pairs"]
    assert p["full"]["paired"]["adapt"] == dict(gained=2, lost=1, both=0, neither=189)
    assert p["prefix"]["n"] == 3
    assert p["by_intent"]["off"]["full"]["n"] == 64
    for h, n in (("full", 2), ("prefix", 1)):
        a = p[h]["arms"]["adapt"]
        assert a["request_only"] == n
        assert a["both"] == a["rival_only"] == 1
        assert a["request_only_by_rival_score"]["negative"] == 1
        assert a["request_only_by_rival_score"]["no_anchor"] == n - 1


@pytest.mark.parametrize(
    "bad",
    [
        {},
        missing() | {"extra": 0},
        dict(anchor=None, decision=15, margin=0.1),
        proposal(15) | {"anchor": False},
        proposal(15) | {"anchor": 0.0},
        proposal(14),
        proposal(16) | {"decision": 15},
        proposal(15) | {"decision": 15.0},
        proposal(15) | {"decision": True},
        proposal(15) | {"decision": None},
        missing(0),
        missing(80),
        missing(2**32),
        proposal(81),
        proposal(15, None),
        proposal(15, True),
        proposal(15, 1),
        proposal(15, "private"),
        proposal(15, math.inf),
        proposal(15, -math.inf),
        proposal(15, math.nan),
        missing(66) | {"margin": 0.0},
    ],
)
def test_exact_shape_causal_times_and_finite_float_margins(bad):
    with pytest.raises(Invalid) as error:
        score._decision(bad, 80)
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "fault",
    [
        "swap",
        "bad_labels",
        "missing_case",
        "extra_case",
        "extra_row",
        "missing_row",
        "missing_original",
        "pcm",
        "original_clock",
        "contradiction",
        "metadata",
        "altered_frame_count",
        "bad_margin",
    ],
)
def test_full_validation_and_labels_even_when_outcomes_would_not_change(grid, fault):
    cases, original, rows = grid
    match fault:
        case "swap":
            cases[TV], cases[PAUSE] = cases[PAUSE], cases[TV]
        case "bad_labels":
            cases[CALL]["group"] = "private"
        case "missing_case":
            cases.pop(MENTION)
        case "extra_case":
            cases["private"] = cases[TV]
        case "extra_row":
            rows["private"] = missing()
        case "missing_row":
            rows.pop(RIVAL)
        case "missing_original":
            original.pop(PAUSE)
        case "pcm":
            cases[MENTION]["pcm_sha256"] = cases[RIVAL]["pcm_sha256"]
        case "original_clock":
            original[CALL]["first"]["p12"] = 11
        case "contradiction":
            original[RIVAL]["first"]["supplement"] = 32
        case "metadata":
            cases[MENTION]["name_onset"] = None
        case "altered_frame_count":
            original[TV]["frames"] += 1
        case "bad_margin":
            rows[TV] = proposal(34, False)
    with pytest.raises(Invalid) as error:
        score.summarize(*grid)
    assert "private" not in str(error.value) and CALL not in str(error.value)


def test_request_end_onset_and_embedded_name_are_sample_exact():
    m = dict(onset=1280 * 15, end=1280 * 30, name_onset=1280 * 18, name_end=1280 * 21)
    assert score._arms(m, 15, 40)["p12"]["timing"] == "premature"
    assert score._arms(m, 15, 40)["intersection"]["timing"] == "in_window"
    assert score._arms(m, 18, 21)["union"]["name"] == "before"
    assert score._arms(m, 18, 21)["intersection"]["name"] == "during"
    m["end"] -= 1
    m["onset"] -= 1
    assert score._arms(m, 15, 40)["union"]["timing"] == "in_window"
    assert score._arms(m, 15, 40)["intersection"]["timing"] == "late"


def test_independent_wave_oracle_both_horizons_and_every_arm(grid):
    cases, original, rows = grid
    # Deterministic event positions independent of the scorer's fusion logic.
    p12, transferred, closures = {}, {}, {}
    for i, key in enumerate(cases):
        last = (cases[key]["end"] + 12800) // 1280
        options = (None, 31, 32, 33, 35, last, last + 1)
        t = options[i % len(options)]
        if t is not None:
            hit(original, key, p12=t)
            p12[key] = t
        q = options[(i // len(options)) % len(options)]
        if q is None:
            if i % 2:
                rows[key] = missing(original[key]["frames"] - 1)
            continue
        closures[key] = q
        rows[key] = proposal(q, (-1.0, 0.0, 1.0, 1.0)[i % 4])
        if i % 4 >= 2:
            transferred[key] = q
    report = score.summarize(*grid)
    for horizon in ("full", "prefix"):
        eligible = set(cases) if horizon == "full" else set(closures)
        a = {
            k: t
            for k, t in p12.items()
            if horizon == "full" or (k in closures and t <= closures[k])
        }
        b = transferred
        union = {k: min(a.get(k, 10**9), b.get(k, 10**9)) for k in a.keys() | b.keys()}
        intersection = {k: max(a[k], b[k]) for k in a.keys() & b.keys()}
        cohort = report["summary"][horizon]
        assert cohort["n"] == len(eligible)

        def timely(times):
            return {
                k
                for k, t in times.items()
                if cases[k]["request"]
                and cases[k]["onset"] < 1280 * t <= cases[k]["end"] + 12800
            }

        base = timely(a)
        for arm, times in (
            ("p12", a),
            ("adapt", b),
            ("union", union),
            ("intersection", intersection),
        ):
            hits = timely(times)
            off = {k for k in hits if cases[k]["intent"] == "off"}
            stats = cohort["arms"][arm]
            assert stats["crossed"] == len(times)
            assert stats["control_exposures"] == sum(
                not cases[k]["request"] for k in times
            )
            assert stats["timely_requests"] == len(hits)
            assert stats["timely_off"] == len(off)
            if arm == "p12":
                continue
            comp = cohort["paired"][arm]
            assert comp["timely_requests"]["gained"] == len(hits - base)
            assert comp["timely_requests"]["lost"] == len(base - hits)
            assert comp["new_timely_off"] == len(off - a.keys())
            assert comp["unsafe_advance"] == sum(
                t < a.get(k, 10**9)
                and t * 1280 <= (cases[k]["name_onset"] or cases[k]["onset"])
                for k, t in times.items()
            )
            for g in score.CONTROLS:
                assert comp["new_" + g] == sum(
                    cases[k]["group"] == g for k in times.keys() - a.keys()
                )

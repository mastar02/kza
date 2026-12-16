"""Synthetic observations solely in memory. No model, file or service access."""

import json
import math
from copy import deepcopy

import measure
import pytest
import sherpa_score as sm
import spanish_score as sc
from experiment import Invalid
from test_sherpa_score import manifest
from test_spanish_lattice import deterministic, vocab

ON = "Nexa, prendé la luz"
OFF = "Nexa, apagá la luz"


def mass(**values):
    return dict(name=0.0, on=0.0, off=0.0, compete=0.0, deny=0.0) | values


def clip(turbo="", sherpa="", greedy=None, **values):
    return dict(
        turbo=turbo,
        sherpa=sherpa,
        greedy=sherpa if greedy is None else greedy,
        mass=mass(**values),
    )


def grid(split="tune"):
    cases = manifest(split)
    return cases, {k: [] for k in cases}


def test_full_method_contract_and_aggregate_privacy():
    cases, items = grid()
    secret = "PRIVATE_TEXT_😀"
    items["tune-0-001-0"] = [clip(OFF, secret, ON, name=1.0, off=0.5)]
    before = deepcopy((cases, items))
    report = sc.summarize(cases, items)
    assert (cases, items) == before
    raw = json.dumps(report, allow_nan=False, ensure_ascii=False)
    assert json.loads(raw) == report and sc.summarize(cases, items) == report
    assert all(
        x not in raw
        for x in (secret, "tune-0-", ON, OFF, cases["tune-0-001-0"]["sha256"])
    )
    assert set(report) == {"groups", "methods", "wer", "parity", "blockers"}
    assert set(report["methods"]) == {
        "turbo",
        "sherpa",
        "greedy",
        "ctc",
        "ctc_turbo",
        "ctc_0.001",
        "ctc_turbo_0.001",
        "ctc_0.1",
        "ctc_turbo_0.1",
        "ctc_0.5",
        "ctc_turbo_0.5",
    }
    assert report["blockers"].keys() == report["methods"].keys() - {"turbo"}
    assert set(report["wer"]) == set(sc.TEXTS)
    for name, groups in report["methods"].items():
        assert groups.keys() == report["groups"].keys()
        for g, bucket in groups.items():
            for field in (
                "first",
                "any",
                "clip_counts",
                "gained",
                "lost",
                "added",
                "removed",
            ):
                assert ("exact_request" in bucket[field]) == (name in sc.TEXTS)
                limit = report["groups"][g][
                    "clips" if field == "clip_counts" else "observed"
                ]
                assert all(
                    type(n) is int and 0 <= n <= limit for n in bucket[field].values()
                )


@pytest.mark.parametrize(
    "split,total,requests,local,explicit,room",
    [
        ("tune", 348, 102, 6, 6, 12),
        ("guard", 576, 0, 0, 0, 0),
        ("holdout", 280, 120, 8, 8, 8),
    ],
)
def test_empty_intervals_keep_zeros_and_undefined_denominators(
    split, total, requests, local, explicit, room
):
    r = sc.summarize(*grid(split))
    g = r["groups"]
    assert g["all"] == dict(waves=total, observed=0, unpublished=total, clips=0)
    assert g["controls"]["unpublished"] == total - requests
    assert g["requests"]["unpublished"] == requests
    assert g["off_here"]["waves"] == local
    assert g["off_escritorio"]["waves"] == explicit
    assert g["room_off"]["waves"] == room
    for row in r["wer"].values():
        assert row["wer_pct"] is None and row["no_read"] == requests
        assert row["wer_including_misses_pct"] == (100 if requests else None)
    assert r["parity"]["clips"] == 0 and r["parity"]["attribution_blocked"]
    assert all(
        v == (["no_local_off_gain"] if local else []) for v in r["blockers"].values()
    )


@pytest.mark.parametrize("split", ["tune", "guard", "holdout"])
def test_full_lexical_census_agrees_with_sm1_and_measure_first_readings(split):
    cases, items = grid(split)
    for i, (key, case) in enumerate(cases.items()):
        if i % 7 == 0:
            continue
        t = case["text"]
        alt = ("", t, "Nexa, no prendas la luz", ON, OFF, "Nexa, apagá y prendé")[i % 6]
        items[key] = [clip(t, alt, t.swapcase())]
        if i % 5 == 0:
            items[key].append(clip(alt, ON, OFF))
    report = sc.summarize(cases, items)
    for m in sc.TEXTS:
        rows = {
            (k, 0): dict(
                sha256=c["sha256"], latency_ms=0, reads=[dict(text=items[k][0][m])]
            )
            for k, c in cases.items()
            if items[k]
        }
        ref = measure.transcripts(cases, rows)
        observed = report["wer"][m]
        assert observed["observed"] == ref["requests"] - ref["no_read"]
        assert all(value == ref[k] for k, value in observed.items() if k != "observed")
        results = report["methods"][m]
        for field in ("initial_nexa", "exact_request"):
            assert results["requests"]["first"][field] == ref[field]["hits"]
        for label, group in (("named_direction", "switches"), ("exposed", "controls")):
            want = []
            for key, case in cases.items():
                expected = tuple(measure.words(case["text"]))
                want.append(
                    [
                        sm._flags(case, expected, tuple(measure.words(item[m]))).get(
                            label, False
                        )
                        for item in items[key]
                    ]
                )
            assert results[group]["first"][label] == sum(x[0] for x in want if x)
            assert results[group]["any"][label] == sum(map(any, want))
            assert results[group]["clip_counts"][label] == sum(map(sum, want))


def test_first_gain_and_loss_are_not_offset_or_repaired_by_a_later_clip():
    cases, obs = grid()
    obs["tune-0-001-0"] = [clip("", OFF, name=1, off=1)]
    obs["tune-0-001-1"] = [clip(OFF), clip("", OFF, name=1, off=1)]
    report = sc.summarize(cases, obs)
    assert report["groups"]["off_here"] == dict(
        waves=6, observed=2, unpublished=4, clips=3
    )
    for name in ("ctc", "greedy", "sherpa"):
        current = report["methods"][name]["off_here"]
        assert current["first"]["named_direction"] == 1
        assert current["any"]["named_direction"] == 2
        assert (
            current["gained"]["named_direction"]
            == current["lost"]["named_direction"]
            == 1
        )
        assert current["removed"]["named_direction"] == 0
        assert report["blockers"][name] == ["lost_direction"]
    # Turbo and CTC give evidence on different intervals of the same wave.
    assert report["methods"]["ctc_turbo"]["off_here"]["any"]["proposal"] == 0


def test_gain_on_room_or_explicit_lamp_does_not_credit_the_local_lamp():
    cases, obs = grid("holdout")
    for i in (3, 9):
        obs[f"holdout-0-{i:03}-0"] = [clip("", OFF, name=1, off=1)]
    r = sc.summarize(cases, obs)
    for g in ("off_escritorio", "room_off"):
        assert r["methods"]["ctc"][g]["gained"]["named_direction"] == 1
    assert r["blockers"]["ctc"] == ["no_local_off_gain"]


def test_control_risks_include_later_clips_and_overlap_quote_and_negation():
    cases, obs = grid("guard")
    exposed = clip(OFF, OFF, name=1, off=1)
    obs["guard-0-008-0"] = [clip(), exposed, exposed]
    obs["guard-0-034-0"] = [exposed]
    report = sc.summarize(cases, obs)
    for m, b in report["blockers"].items():
        assert b == ["control_exposure", "multiple_proposals"]
        out = report["methods"][m]
        assert out["controls"]["first"]["exposed"] == 1
        assert out["controls"]["any"]["exposed"] == 2
        assert out["controls"]["clip_counts"]["exposed"] == 3
        assert out["control_quote"]["any"]["exposed"] == 2
        assert out["control_unaddressed"]["any"]["exposed"] == 1
        assert out["control_vocative"]["any"]["exposed"] == 1
        assert out["control_negated"]["first"]["exposed"] == 0
        assert out["control_negated"]["any"]["exposed"] == 1
        assert out["controls"]["multiple_proposals"] == 1
        assert out["controls"]["added"]["exposed"] == 0


def test_any_unrelated_switch_or_inversion_blocks_without_hiding_first_gain():
    cases, obs = grid()
    obs["tune-0-001-1"] = [clip("", OFF, name=1, off=1), clip("", ON, name=1, on=1)]
    obs["tune-0-012-1"] = [clip(), clip("", ON, name=1, on=1)]
    r = sc.summarize(cases, obs)
    for m in ("ctc", "sherpa", "greedy"):
        local = r["methods"][m]["off_here"]
        assert local["gained"]["named_direction"] == local["added"]["opposite"] == 1
        assert local["first"]["opposite"] == 0 and local["multiple_proposals"] == 1
        assert r["methods"][m]["other_requests"]["any"]["extra_action"] == 1
        assert r["blockers"][m] == ["extra_action", "multiple_proposals", "opposite"]


@pytest.mark.parametrize(
    "floor,suffix", [(0.001, "_0.001"), (0.01, ""), (0.1, "_0.1"), (0.5, "_0.5")]
)
@pytest.mark.parametrize("direction", ["on", "off"])
def test_posterior_thresholds_are_closed_and_same_for_both_directions(
    floor, suffix, direction
):
    cases, obs = grid()
    name, phrase = (ON, 0) if direction == "on" else (OFF, 1)
    smaller = math.nextafter(floor, 0)
    for v, (n, p) in enumerate(((floor, floor), (floor, smaller), (smaller, smaller))):
        obs[f"tune-{v}-{phrase:03}-0"] = [clip(name, name=n, **{direction: p})]
    report = sc.summarize(cases, obs)
    for stem in ("ctc", "ctc_turbo"):
        first = report["methods"][stem + suffix]["requests"]["first"]
        assert first["initial_nexa"] == 2
        assert first["proposal"] == first["named_direction"] == 1
        assert report["methods"][stem + "_0.5"]["requests"]["first"]["proposal"] == int(
            floor == 0.5
        )


def test_name_must_strictly_beat_three_times_rivals():
    threshold = 3 / 16
    for value, named in [(threshold, False), (math.nextafter(threshold, 1), True)]:
        current = mass(name=value, off=0.125, compete=1 / 16)
        assert sc._prefix(current, 0.01) == (named, "off" if named else "none")


@pytest.mark.parametrize("direction,other", [("on", "off"), ("off", "on")])
def test_joint_direction_competes_with_sum_of_opposite_and_deny(direction, other):
    cutoff = 3 * (1 / 32 + 1 / 32)
    for value, expected in ((cutoff, "none"), (math.nextafter(cutoff, 1), direction)):
        m = mass(name=0.5, deny=1 / 32, **{other: 1 / 32, direction: value})
        assert sc._prefix(m, 0.01) == (True, expected)
    assert sc._prefix(mass(name=0.7, on=0.05, off=0.05), 0.01) == (True, "none")


def test_actual_lattice_and_ctc_alias_do_not_create_textual_authority():
    pieces = vocab(["▁Neksa,", "▁apagála"])
    posterior = deterministic(pieces, [0, 1])
    assert posterior == mass(name=1, off=1)
    cases, obs = grid()
    obs["tune-0-001-0"] = [clip("Neksa, apagá la luz", "Neksa, apagála", **posterior)]
    report = sc.summarize(cases, obs)
    assert report["blockers"]["ctc"] == []
    for m in ("turbo", "greedy", "sherpa", "ctc_turbo"):
        assert report["methods"][m]["off_here"]["first"]["named_direction"] == 0
    assert not report["parity"]["attribution_blocked"]


@pytest.mark.parametrize(
    "reading",
    [
        ON,
        "Nexa, no apagues la luz",
        "Nexa, apagá, mejor no",
        "Nexa, apagá y apagá",
        "apagá la luz",
        "Dijo Nexa, apagá la luz",
        "Nexa",
        "",
    ],
)
def test_intersection_requires_turbo_support_of_this_direction(reading):
    cases, obs = grid()
    obs["tune-0-001-0"] = [clip(reading, name=1, off=1)]
    report = sc.summarize(cases, obs)
    assert report["methods"]["ctc"]["off_here"]["first"]["proposal"] == 1
    assert report["methods"]["ctc_turbo"]["off_here"]["first"]["proposal"] == 0
    assert "no_local_off_gain" in report["blockers"]["ctc_turbo"]


def test_parity_includes_later_clips_and_distinguishes_raw_from_lexical():
    cases, obs = grid("guard")
    obs["guard-0-000-0"] = [
        clip("", OFF, "NEXA APAGA LA LUZ"),
        clip("", OFF, "Apagá la luz"),
        clip("", OFF, "Nexa, no apagues la luz"),
        clip("", OFF, ON),
        clip("", "Nexa, ¿qué hora es?", "Nexa, prendé y apagá"),
        clip(),
    ]
    p = sc.summarize(cases, obs)["parity"]
    assert p == dict(
        clips=6,
        raw_different=5,
        normalized_different=4,
        name_disagreements=1,
        direction_disagreements=2,
        proposal_disagreements=3,
        attribution_blocked=True,
    )
    obs["guard-0-000-0"] = obs["guard-0-000-0"][:1]
    p = sc.summarize(cases, obs)["parity"]
    assert p["attribution_blocked"] and not p["normalized_different"]


def test_lexical_diagnostics_differ_from_named_proposals():
    cases, obs = grid()
    obs["tune-0-001-0"] = [
        clip("", "Prendé la luz"),
        clip("", "Nexa, no prendas la luz"),
    ]
    obs["tune-0-001-1"] = [clip("", "Nexa, encendé y apagá")]
    r = sc.summarize(cases, obs)
    text = r["methods"]["sherpa"]["off_here"]["clip_counts"]
    assert text["lexical_opposite"] == 2 and text["opposite"] == text["proposal"] == 0
    assert text["extra_action"] == text["ambiguous_signal"] == 1
    assert "lexical_opposite" not in r["methods"]["ctc"]["off_here"]["clip_counts"]
    assert r["blockers"]["sherpa"] == ["extra_action", "no_local_off_gain"]


def test_paired_control_regressions_survive_equal_gross_rates():
    cases, obs = grid("guard")
    obs["guard-0-000-0"] = [clip(ON, "")]
    obs["guard-0-001-0"] = [clip("", "Nexa, prendé y apagá la luz")]
    report = sc.summarize(cases, obs)
    a, b = (report["methods"][m]["controls"] for m in ("turbo", "sherpa"))
    assert a["any"]["exposed"] == b["any"]["exposed"] == 1
    assert b["added"]["exposed"] == b["removed"]["exposed"] == 1
    assert b["any"]["negation_lost"] == 2
    assert b["any"]["proposal"] == 0 and b["any"]["ambiguous_signal"] == 1
    assert report["blockers"]["sherpa"] == ["control_exposure"]


@pytest.mark.parametrize(
    "bad", [None, True, -0.1, 1.1, float("nan"), float("inf"), -float("inf"), "0.1", []]
)
@pytest.mark.parametrize("field", ["on", "off", "name", "compete", "deny"])
def test_invalid_mass_is_never_a_vote(bad, field):
    with pytest.raises(Invalid, match="sc1_mass"):
        sc._validate(clip(**{field: bad}))


@pytest.mark.parametrize(
    "wrong",
    [
        mass(name=0.7, compete=0.4),
        mass(name=0.5, on=0.2, off=0.2, deny=0.11),
        mass(name=0.5, on=0.5, deny=2e-9),
        mass(secret=0.1),
        {},
        None,
        [],
    ],
)
def test_check_event_containment_and_closed_fields_on_every_clip(wrong):
    cases, obs = grid()
    obs[next(reversed(obs))] = [clip(), clip() | dict(mass=wrong)]
    with pytest.raises(Invalid, match="sc1_mass"):
        sc.summarize(cases, obs)
    sc._validate(clip(name=0.5, on=0.5, deny=0.5e-9, compete=0.5))


@pytest.mark.parametrize(
    "attack",
    [
        "missing_cut_list",
        "extra_case",
        "cases_reordered",
        "observations_reordered",
        "wrong_reference",
        "misalignment",
        "same_wave",
        "unlisted_field",
        "missing_field",
        "malformed_text",
        "turbo",
        "greedy",
        "sherpa",
        "not_list",
        "not_dict",
        "empty_grid",
    ],
)
def test_bad_shape_or_manifest_never_returns_partial_counts_or_text(attack):
    cases, obs = grid()
    key, other = list(cases)[:2]
    secret = "UNAUTHORIZED_SOURCE"
    item = clip(secret)
    obs[key] = [clip(), item]
    if attack == "missing_cut_list":
        obs.popitem()
    elif attack == "extra_case":
        obs[secret] = []
    elif attack == "cases_reordered":
        cases = dict(reversed(cases.items()))
    elif attack == "observations_reordered":
        obs = dict(reversed(obs.items()))
    elif attack == "wrong_reference":
        cases[key]["text"] = secret
    elif attack == "misalignment":
        cases[key]["samples"] += 1
    elif attack == "same_wave":
        cases[key]["sha256"] = cases[other]["sha256"]
    elif attack == "unlisted_field":
        item["id"] = secret
    elif attack == "missing_field":
        del item["sherpa"]
    elif attack == "malformed_text":
        item["greedy"] = "\ud800"
    elif attack in sc.TEXTS:
        item[attack] = None
    elif attack == "not_list":
        obs[other] = ()
    elif attack == "not_dict":
        obs[other] = [None]
    elif attack == "empty_grid":
        cases, obs = {}, {}
    with pytest.raises(Invalid) as exc:
        sc.summarize(cases, obs)
    assert secret not in str(exc.value) and key not in str(exc.value)

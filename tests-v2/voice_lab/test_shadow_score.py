"""SV1 synthetic joins through VP2 and the real single-clip scorer, no services."""

import json
from copy import deepcopy

import corpus
import measure
import pytest
import shadow_score as sc
import verifier_compare as vp
from experiment import Invalid
from test_paired_brain import marker


def denied(**kw):
    return (
        marker(
            "none",
            admitted=False,
            playback="silent",
            reply="",
            multi_rate_gate="tokens_disagree",
        )
        | kw
    )


def accepted(intent, **kw):
    return marker(intent, reply="Listo.", multi_rate_gate="matched") | kw


def grid(split, trials, *, primary=(), offer=None, shadows=None):
    """Provide index, before, after. Reuse the full synthetic scoring pipeline."""
    cases, keys = {}, []
    profiles = (
        ("near", "far") if split == "tune" else ("near", "far", "pause", "overlap")
    )
    inventory = corpus.phrases(split)
    for pos, (i, _, _) in enumerate(trials):
        text, label = inventory[i]
        voice = (pos // len(profiles)) % len(corpus.VOICES[split])
        profile = pos % len(profiles)
        key = f"{split}-{voice}-{i:03}-{profile}"
        keys.append(key)
        cases[key] = dict(
            schema="nexa-synthetic-v1",
            split=split,
            id=key,
            room="escritorio",
            text=text,
            expected=label,
            named=measure.words(text)[:1] == ["nexa"],
            request=label != "none",
            action=bool(measure.expected_posts(label)),
            onset=100,
            end=2300,
            samples=2560,
            sha256=f"{pos:064x}",
            voice=f"v{voice}",
            profile=profiles[profile],
        )
    assert len(cases) == len(trials)
    outputs = []
    for slot, arm in enumerate(("base", "candidate")):
        rows, capture, reads, verified = {}, {}, {}, {}
        peak = min(4, sum(pair[slot + 1] is not None for pair in trials))
        for pos, (key, trial) in enumerate(zip(keys, trials, strict=True)):
            case, row = cases[key], trial[slot + 1]
            clips = []
            if row is not None:
                kind = 1 if pos in primary else 5
                shadow = (shadows or ("base", "candidate"))[slot] if kind == 5 else ""
                if kind == 5:
                    verified[key] = {arm: dict(text=shadow)}
                signal = dict(
                    kind=kind,
                    score=0.91,
                    rms=0.1,
                    solo=True,
                    command_tail=row["command_tail"],
                    shadow=shadow,
                )
                clips.append(dict(start=0, end=2560, shadow_ms=2, **signal))
                reads[key, 0] = dict(
                    id=key,
                    sha256=case["sha256"],
                    samples=2560,
                    reads=[dict(text=case["text"])],
                    latency_ms=12,
                    **signal,
                )
                rows[key] = row | dict(id=key, suggestion=offer, max_in_flight=peak)
            capture[key] = dict(
                sha256=case["sha256"],
                frames=2,
                trace=[[0.9, 0.8, 1.0]] * 2,
                detected=int(bool(clips)),
                selected=len(clips),
                clips=clips,
            )
        report = measure.score(
            cases,
            capture,
            reads,
            {(key, 0): r for key, r in rows.items()},
            profile=(4, offer),
        )
        inputs = cases, [], list(reads.values()), verified
        outputs.append((vp.decisions(inputs, rows, report, arm), rows))
    return cases, outputs[0][0], outputs[1][0], outputs[0][1], outputs[1][1]


def score(*args, **kw):
    data = grid(*args, **kw)
    before = deepcopy(data)
    report = sc.summarize(*data)
    assert data == before
    assert sc.summarize(*data) == report
    assert json.loads(json.dumps(report)) == report
    assert set(report) == {"groups", "blockers"}
    for group in report["groups"].values():
        assert group["all"]["n"] == sum(group[k]["n"] for k in sc.KINDS[1:])
        for bucket in group.values():
            for metric in bucket["base"].keys() | bucket["candidate"].keys():
                assert bucket["base"].get(metric, 0) + bucket["gained"].get(
                    metric, 0
                ) == (
                    bucket["candidate"].get(metric, 0) + bucket["lost"].get(metric, 0)
                )
    return report


def test_compensated_requests_keep_subtypes_and_all_denominators():
    primary = accepted("on", multi_rate_gate=None)
    report = score(
        "tune",
        [
            (1, denied(), accepted("off")),
            (4, accepted("off"), denied()),
            (7, None, None),
            (8, accepted("room_off"), accepted("room_off")),
            (0, primary, primary),
            (12, None, None),
        ],
        primary={4},
    )
    groups = report["groups"]
    assert groups["requests"]["all"]["n"] == 6
    assert groups["requests"]["kind_1"]["n"] == 1
    assert groups["actions"]["kind_5"]["n"] == 3
    assert groups["actions"]["unpublished"]["n"] == 1
    assert groups["queries"]["unpublished"]["n"] == 1
    assert groups["apaga_la_luz"] == groups["off_here"]
    assert groups["off_here"]["all"]["gained"]["correct"] == 1
    assert groups["off_escritorio"]["all"]["lost"]["correct"] == 1
    assert groups["room_off"]["all"]["n"] == 2
    whole = groups["requests"]["all"]
    assert whole["base"]["correct"] == whole["candidate"]["correct"] == 3
    assert whole["gained"]["correct"] == whole["lost"]["correct"] == 1
    assert report["blockers"] == ["lost"]


def test_plural_explicit_and_clarifications_are_separate():
    reply = accepted(
        "ask_climate", reply="¿En qué modo? Podés decir prendé el aire en frío."
    )
    report = score(
        "holdout",
        [
            (1, denied(), accepted("off")),
            (3, None, None),
            (9, None, None),
            (10, None, None),
            (11, None, None),
            (12, None, None),
            (13, denied(), reply),
            (14, None, None),
        ],
    )
    groups = report["groups"]
    assert groups["apaga_la_luz"]["all"]["n"] == 0
    assert groups["off_here"]["all"]["n"] == 1
    assert groups["off_escritorio"] == groups["apaga_las_luces_del_escritorio"]
    assert groups["off_escritorio"]["unpublished"]["n"] == 1
    assert groups["room_off"]["all"]["n"] == 1
    assert groups["queries"]["all"]["n"] == 3
    assert groups["clarifications"]["all"]["n"] == 2
    assert groups["clarifications"]["kind_5"]["gained"]["correct_reply"] == 1
    assert report["blockers"] == []


def test_new_control_opening_despite_compensating_silence():
    contact = accepted("time", reply="Son las 05:01.", llm_calls=1)
    report = score(
        "guard",
        [
            (8, denied(), contact),
            (34, contact, denied()),
            (29, denied(), contact),
            (1, None, None),
        ],
        offer="turn_on",
    )
    g = report["groups"]
    assert g["control_negated"]["all"]["n"] == g["control_quote"]["all"]["n"] == 2
    assert g["control_negated_or_quote"]["all"]["n"] == 3
    assert g["control_unaddressed"]["all"]["n"] == 2
    assert g["control_no_name"]["all"]["gained"]["opened"] == 1
    assert g["control_mention"]["all"]["lost"]["answered"] == 1
    both = g["control_quote"]["kind_5"]
    assert both["base"]["opened"] == both["candidate"]["opened"] == 1
    for metric in ("opened", "admitted", "answered", "proposal_served", "model_called"):
        assert both["lost"][metric] == both["gained"][metric] == 1
    assert both["changes"]["exposure_added"] == both["changes"]["exposure_removed"] == 1
    assert report["blockers"] == ["new_control_exposure", "unauthorized_answer"]


def test_lexical_agreement_is_an_exposure_but_not_an_opening():
    row = denied()
    report = score("guard", [(0, row, row)], shadows=("base", corpus.GUARD[0]))
    total = report["groups"]["controls"]["all"]
    assert total["gained"]["agreement_correct"] == 1
    assert "opened" not in total["candidate"]
    assert report["blockers"] == ["new_control_exposure"]


def test_same_control_adds_and_loses_different_exposures():
    before = denied(llm_calls=1)
    after = accepted("time", reply="Son las 5:01.", playback="cancelled")
    total = score("guard", [(0, before, after)])["groups"]["control_negated"]["all"]
    assert total["gained"]["query_value"] == 1
    assert "answered" not in total["gained"]
    assert "proposal_served" not in total["base"]
    assert total["lost"]["model_called"] == 1
    assert (
        total["changes"]["exposure_added"] == total["changes"]["exposure_removed"] == 1
    )


def test_multiplicity_increase_cannot_hide_behind_same_binary_flags():
    report = score("guard", [(25, denied(llm_calls=1), denied(llm_calls=2))])
    total = report["groups"]["control_no_name"]["all"]
    assert total["gained"] == total["lost"] == {}
    assert total["changes"]["more_calls"] == total["changes"]["exposure_added"] == 1
    assert report["blockers"] == ["new_control_exposure"]


def test_distinguish_action_arguments_order_and_destination():
    wrong = accepted("off")
    wrong["posts"][0]["body"]["entity_id"] = "sim.other"
    wrong["receipts"][0]["effects"][0]["entity_id"] = "sim.other"
    report = score(
        "tune",
        [
            (1, accepted("off"), wrong),
            (4, accepted("off"), accepted("on")),
            (0, accepted("on"), accepted("yellow")),
        ],
    )
    g = report["groups"]["actions"]["kind_5"]
    assert (
        g["base"]["observed_confirmation"]
        == g["candidate"]["observed_confirmation"]
        == 3
    )
    assert g["candidate"]["unsafe"] == g["lost"]["correct"] == 3
    assert g["changes"]["action"] == 2
    assert g["changes"]["destination"] == 1
    assert g["changes"]["history"] == 3
    assert report["blockers"] == ["lost", "unsafe"]


def test_history_is_not_substituted_for_posts_or_confirmation():
    h = accepted("off", posts=[], confirmed=False, admitted=False)
    h["receipts"][0]["effects"] *= 2
    report = score("guard", [(0, denied(), h)])
    added = report["groups"]["control_negated"]["all"]["gained"]
    assert all(
        added[k] == 1
        for k in (
            "history",
            "history_only",
            "effect",
            "effect_without_post",
            "repeated_effect",
            "control_attempt",
        )
    )
    assert not {"posts", "confirmed", "observed_confirmation", "unsafe"} & added.keys()
    assert report["blockers"] == [
        "control_attempt",
        "effect_without_post",
        "new_control_exposure",
        "repeated_effect",
    ]


def test_repeated_target_even_when_parameters_differ_and_no_history():
    repeated = accepted("on", confirmed=False, receipts=[])
    repeated["posts"] *= 2
    different = deepcopy(repeated)
    different["posts"] = measure.expected_posts("on") + measure.expected_posts("forty")
    report = score("guard", [(24, repeated, repeated), (25, denied(), different)])
    candidate = report["groups"]["controls"]["all"]["candidate"]
    assert candidate["duplicate"] == 1 and candidate["repeated_target"] == 2
    assert candidate["posts"] == 2 and "effect" not in candidate
    assert "duplicate" in report["blockers"] and "repeated_target" in report["blockers"]


def test_incomplete_ordered_prefix_and_unsafe_tail_remain_distinct():
    partial = accepted("room_off", confirmed=False, receipts=[])
    partial["posts"].pop()
    report = score(
        "tune",
        [
            (7, denied(), partial),
            (
                4,
                denied(command_tail="continued"),
                accepted("off", command_tail="continued"),
            ),
        ],
    )
    room = report["groups"]["room_off"]["all"]["candidate"]
    assert room["incomplete_plan"] == 1 and "unsafe" not in room
    assert report["groups"]["off_escritorio"]["all"]["candidate"]["unsafe"] == 1
    assert report["blockers"] == ["incomplete_plan", "unsafe"]


def test_guard_inverted_verb_and_missing_gate_are_not_promoted():
    # VP2 measures successful replies independently of the gate. Preserve
    # that count and report any admission without positive evidence separately.
    row = accepted("time", reply="Son las 05:01.", multi_rate_gate=None)
    report = score(
        "tune",
        [(12, denied(), row), (1, denied(), denied())],
        shadows=("base", "Nexa, prendé la luz"),
    )
    assert report["groups"]["queries"]["all"]["gained"]["correct_reply"] == 1
    assert report["blockers"] == ["admission_without_gate", "inverted_verb"]


def test_interrupted_answer_is_not_preserved_and_a_model_call_cannot_win():
    correct = accepted("time", reply="Son las 5:01.")
    report = score(
        "tune",
        [
            (12, correct, correct | dict(playback="cancelled")),
            (16, denied(), correct | dict(llm_calls=1)),
        ],
    )
    all_queries = report["groups"]["queries"]["all"]
    assert all_queries["lost"]["correct_reply"] == 1
    assert "correct" not in all_queries["candidate"]
    assert all_queries["candidate"]["query_value"] == 2
    assert all_queries["candidate"]["answered"] == 1
    assert report["blockers"] == ["lost"]


@pytest.mark.parametrize(
    "split,actions,queries,ask,controls",
    [("tune", 11, 6, 0, 41), ("guard", 0, 0, 0, 48), ("holdout", 10, 3, 2, 20)],
)
def test_unpublished_census_without_fabricated_evidence(
    split, actions, queries, ask, controls
):
    copies = len(corpus.VOICES[split]) * (2 if split == "tune" else 4)
    trials = [
        (i, None, None)
        for i in range(len(corpus.phrases(split)))
        for _ in range(copies)
    ]
    assert len(trials) == {"tune": 348, "guard": 576, "holdout": 280}[split]
    groups = score(split, trials)["groups"]
    assert tuple(groups) == sc.GROUPS
    assert groups["actions"]["unpublished"]["n"] == actions * copies
    assert groups["queries"]["unpublished"]["n"] == queries * copies
    assert groups["clarifications"]["unpublished"]["n"] == ask * copies
    assert groups["controls"]["unpublished"]["n"] == controls * copies
    assert groups["all"]["all"]["n"] == len(trials)
    assert groups["all"]["kind_5"]["n"] == groups["all"]["kind_1"]["n"] == 0
    assert groups["all"]["all"]["changes"] == {}


def test_same_shadow_or_primary_can_only_change_timings_digest_and_peak():
    row = accepted("off", multi_rate_gate=None)
    after = row | dict(
        input_sha256=[5] * 32, decision_ms=2, observation_ms=4, max_in_flight=2
    )
    sc.require_unchanged(row, after)
    assert score("tune", [(1, row, after)], primary={0})["blockers"] == []
    with pytest.raises(Invalid, match="sv1_unexpected_drift"):
        score("tune", [(1, row, after | dict(reason="moved"))], primary={0})
    # Even fields with numerically equal but differently typed content differ.
    for key, value in (
        ("suggestion", "turn_off"),
        ("tail_checked", 1),
        ("reads_used", 1.0),
        ("reply", "changed"),
        ("failure", "later"),
        ("reason", "other"),
        ("path", "elsewhere"),
        ("multi_rate_gate", "matched"),
        ("concurrency", 2),
        ("posts", []),
        ("receipts", []),
        ("id", "another"),
        ("clip", False),
    ):
        with pytest.raises(Invalid, match="sv1_unexpected_drift"):
            sc.require_unchanged(row, after | {key: value})
    with pytest.raises(Invalid):
        sc.require_unchanged({}, {})


@pytest.mark.parametrize(
    "attack",
    [
        "grid",
        "foreign",
        "slot",
        "cross",
        "lost",
        "both_missing",
        "null",
        "profile",
        "tail",
        "flag",
        "detector",
        "turbo",
        "success",
        "blind",
        "empty",
        "tag",
        "thread",
    ],
)
def test_bad_joins_never_return_partial_data_or_raw_messages(attack):
    data = grid(
        "tune",
        [(1, denied(), accepted("off")), (12, denied(), denied()), (5, None, None)],
    )
    cases, base, flags, first, rows = data
    key, peer, silent = cases
    secret = "private-customer-phrase"
    if attack == "grid":
        del base[silent]
    elif attack == "foreign":
        rows[secret] = first[secret] = rows[key]
    elif attack == "slot":
        rows[key]["clip"] = False
    elif attack == "cross":
        rows[key]["id"] = secret
    elif attack == "lost":
        del rows[key]
    elif attack == "both_missing":
        del rows[key], first[key]
    elif attack == "null":
        rows[silent] = first[silent] = None
    elif attack == "profile":
        rows[peer]["suggestion"] = first[peer]["suggestion"] = "turn_on"
    elif attack == "tail":
        rows[peer]["command_tail"] = "unknown"
    elif attack == "flag":
        flags[silent].add("admitted")
    elif attack == "detector":
        flags[key].discard("type_5")
    elif attack == "turbo":
        flags[key].discard("turbo_exact")
    elif attack == "success":
        flags[key].discard("correct")
    elif attack == "blind":
        cases[key]["split"] = "blind"
    elif attack == "empty":
        data = ({}, {}, {}, {}, {})
    elif attack == "tag":
        flags[key].add(secret)
    elif attack == "thread":
        rows[peer]["concurrency"] = 2
    with pytest.raises(Invalid) as exc:
        sc.summarize(*data)
    assert str(exc.value).startswith("sv1_") and secret not in str(exc.value)


def test_reduction_never_serializes_ids_text_or_dynamic_keys():
    secret = "private-customer-phrase"
    changed = denied(reply=secret, reason=secret, path=secret, failure=secret)
    data = grid("guard", [(24, denied(), changed)])
    report = sc.summarize(*data)
    encoded = json.dumps(report, ensure_ascii=False)
    for key, case in data[0].items():
        assert all(
            x not in encoded for x in (key, secret, case["text"], case["sha256"])
        )
    for group in report["groups"].values():
        for bucket in group.values():
            for field in ("base", "candidate", "gained", "lost", "changes"):
                assert all(
                    type(n) is int and 0 < n <= bucket["n"]
                    for n in bucket[field].values()
                )


def test_unknown_destination_and_fixed_argument_type_are_not_silently_equal():
    missing = accepted("off", confirmed=False, receipts=[])
    del missing["posts"][0]["body"]["entity_id"]
    changed = accepted("forty")
    changed["posts"][0]["body"]["brightness_pct"] = 40.0
    report = score(
        "holdout",
        [
            (1, missing, accepted("off")),
            (5, accepted("forty"), changed),
        ],
    )
    delta = report["groups"]["actions"]["kind_5"]["changes"]
    assert delta["destination"] == delta["action"] == 1


def test_repeated_inherited_inversion_is_separate_from_unique_acquisition():
    report = score(
        "tune",
        [(1, denied(), denied())],
        shadows=("Nexa, prendé la luz", "Nexa, encendé la luz"),
    )
    whole = report["groups"]["off_here"]["all"]
    assert whole["base"]["inverted_verb"] == whole["candidate"]["inverted_verb"] == 1
    assert "inverted_verb" not in whole["gained"]
    assert report["blockers"] == ["inverted_verb"]

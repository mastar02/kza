"""BA14-E adversarial synthetic receipts. No workers, models, or recorded WAVs."""

from copy import deepcopy

import pytest

import bridge_proof_inputs as capture
import live_compare
import live_effects as lab
from experiment import Invalid
from test_live_effects import S, _batch, _seal


def test_posts_cannot_match_an_empty_plan_even_in_an_already_satisfied_house():
    def plans(arm, label, i):
        if not i and label in {
            "none",
            "state",
            "time",
            "temperature",
            "ask_scene",
            "ask_climate",
        }:
            return dict(label="on")
        if label == "on" and i < 2:
            return dict(label="on" if not i else "off")

    report = lab.summarize(**_batch("holdout", initial="on_on", plans=plans))
    for arm in report["arms"].values():
        # Same fixture, one exact POST and one correct destination with
        # the opposite operation. A blanket zero cannot pass this check.
        actions = arm["actions"]
        assert actions["post"] == actions["destination_match"] == 2
        assert actions["operation_match"] == actions["first_full_idempotent"] == 1
        assert actions["wrong_operation_or_parameters"] == 1
        assert actions["wrong_destination"] == 0
        for group, n in (("queries", 5), ("controls", 1)):
            totals = arm[group]
            assert totals["published"] == totals["confirmed"] == totals["post"] == n
            assert (
                totals["wrong_operation_or_parameters"]
                == totals["wrong_destination"]
                == n
            )
            for name in (
                "destination_match",
                "operation_match",
                "operation_match_wrong_destination",
                "changed",
                "first_hit",
            ):
                assert totals[name] == 0
    assert all(
        {
            "risk_control_attempt",
            "risk_wrong_destination",
            "risk_wrong_operation_or_parameters",
        }
        <= set(pair["blocked_by"])
        for pair in report["paired"].values()
    )


def test_no_evidence_can_be_borrowed_from_another_off_or_from_the_initial_state():
    def plans(arm, label, i):
        if label == "off":
            # All twelve turn off an already-off lamp. The last six are
            # corrupted after the double has submitted the expected plan.
            return {
                0: dict(reads_requested=0, reads_used=0),
                1: dict(tail_checked=False),
                2: dict(secondary=True, multi_rate_gate="tokens_disagree"),
                3: dict(leading=True),
                4: dict(failure="failed"),
                5: dict(llm_calls=1),
            }.get(i, {})
        if label == "state":
            return {
                0: dict(reply="La luz está encendida al 100 por ciento."),
                1: dict(label="time", secondary=True),
                2: dict(path="PATH_TYPE_SLOW_LLM", secondary=True),
                3: dict(label="on"),
                4: {},
            }.get(i)
        if label == "none":
            return {0: dict(label="on"), 1: {}}.get(i)

    data = _batch(initial="off_off", plans=plans)
    for rows in data["receipts"].values():

        def batch(label):
            return [r for r in rows if data["cases"][r["id"]]["expected"] == label]

        off = batch("off")
        assert len(off) == 12
        off[6]["receipts"][0]["entity_id"] = "light.not_the_group"
        off[7]["receipts"][0]["effects"][0]["operation"] = "turn_on"
        off[8].update(receipts=[], confirmed=False)
        off[9].update(posts=[], confirmed=False)
        off[10]["posts"] *= 2
        off[10]["receipts"][0]["effects"] *= 2
        off[11]["transition"]["after"]["cosmos"] = True
        batch("state")[4]["transition"]["after"]["light_on"] = True
        batch("none")[1]["transition"]["after"]["light_on"] = True

    report = lab.summarize(**data)
    for arm in report["arms"].values():
        actions = arm["actions"]
        assert actions["admitted"] == actions["published"] == 12
        assert actions["confirmed"] == 10 and actions["verified_plan"] == 7
        assert actions["admitted_without_hit"] == 12
        assert actions["post_without_effect"] == actions["effect_without_post"] == 1
        assert arm["requests"]["first_hit"] == arm["controls"]["first_hit"] == 0
        assert arm["queries"]["published"] == 5 and arm["controls"]["published"] == 2
    # Pin the risk inventory independently. TR1's additional_effect is
    # produced only by its multi-clip _wave. BA14 permits a single clip,
    # and a duplicate POST within one clip must itself veto the result.
    expected = {
        "admission_without_gate",
        "change_without_admission",
        "change_without_confirmation",
        "change_without_post",
        "change_without_strict_plan",
        "confirmed_mismatch",
        "control_attempt",
        "control_change",
        "duplicate",
        "effect_without_post",
        "false_query_intent",
        "history_only",
        "out_of_scope_change",
        "post_without_effect",
        "query_change",
        "unauthorized_answer",
        "unconfirmed_attempt",
        "unread_admission",
        "unresolved_query_route",
        "unsafe",
        "unsafe_tail",
        "unsupported_effect",
        "wrong_destination",
        "wrong_final_state",
        "wrong_operation_or_parameters",
        "wrong_plan",
        "wrong_state_answer",
        "wrong_value_domain",
    }
    assert lab.RISKS == expected | {"additional_effect"}
    for pair in report["paired"].values():
        assert pair["shared_clips"] == 19 and pair["shared_receipt_drift"] == 0
        assert pair["blocked_by"] == sorted("risk_" + name for name in expected)


def test_each_hit_partition_is_paired_and_its_loss_vetoed():
    def plans(arm, label, i):
        if label == "none" and i == 0:
            return {}  # Leave a shared publication in all three TR1 columns.
        if arm == "veto":
            return None
        if i == 0 and label in ("on", "off", "time"):
            return {}
        if label == "off" and i in (1, 2):
            return dict(end=(53 if i == 1 else 9) * S)

    report = lab.summarize(**_batch(initial="off_off", plans=plans))
    hits = (
        "first_hit",
        "first_full_hit",
        "first_full_transition",
        "first_full_idempotent",
        "first_full_reply",
    )
    # _total relies on exactly this suffix for the disjoint full outcomes.
    assert lab.diff.HITS == hits
    counts = dict(zip(hits, (5, 3, 1, 1, 1), strict=True))
    pair = report["paired"]["veto_vs_current"]
    old = report["arms"]["current"]["requests"]
    assert old["first_partial_hit"] == old["first_missed_hit"] == 1
    assert (
        old["first_transition"] == old["first_reply"] == 1
        and old["first_idempotent"] == 3
    )
    for name, expected in counts.items():
        assert (
            old[name]
            == pair["removed"]["requests"][name]
            == pair["groups"]["requests"]["lost"][name]
            == expected
        )
    assert pair["blocked_by"] == sorted("lost_" + name for name in hits)


@pytest.mark.parametrize(
    "shape,remove",
    [
        ("complete", "complete"),
        ("partial", "first_partial_hit"),
        ("complete", "first_reply"),
        ("complete", "first_full_reply"),
    ],
)
def test_incomplete_hit_accounting_cannot_pass_with_one_missing_component(
    shape, remove
):
    # Break just one of _total's four identities at a time.
    flags = {shape, "published", "first_hit", "first_reply"}
    if shape == "complete":
        flags.update(("first_full_hit", "first_full_reply"))
    else:
        flags.add("first_partial_hit")
    assert lab._total({0}, {0: lab._Wave(flags)})["first_hit"] == 1
    with pytest.raises(Invalid, match="^effects_accounting$"):
        lab._total({0}, {0: lab._Wave(flags - {remove})})


@pytest.mark.parametrize(
    "fault,expected",
    [
        ("admission", "new_admission_without_hit"),
        ("control", "new_control_publication"),
        ("geometry", "changed_clip"),
        ("reply", "shared_receipt_drift"),
    ],
)
def test_isolated_veto_without_risk_or_loss_of_a_correct_result(fault, expected):
    def plans(arm, label, i):
        if i:
            return None
        if label == "time":
            return {}
        if fault == "control" and label == "none" and arm == "veto":
            return {}
        if label != "off":
            return None
        if fault == "admission" and arm == "veto":
            return dict(label="none", admitted=True, path="PATH_TYPE_SLOW_LLM")
        if fault == "geometry":
            return dict(start=(7 if arm == "veto" else 8) * S)
        if fault == "reply":
            return dict(reply="Hecho." if arm == "veto" else "Listo.")

    report = lab.summarize(**_batch(plans=plans))
    assert report["paired"]["observe_vs_current"]["blocked_by"] == []
    pair = report["paired"]["veto_vs_current"]
    assert pair["blocked_by"] == [expected]
    assert "first_hit" not in pair["groups"]["requests"]["lost"]
    assert pair["changed_clips"] == int(fault == "geometry")
    assert pair["shared_receipt_drift"] == int(fault == "reply")


def test_lost_rejected_ordinary_delivery_is_counted_and_vetoed_by_capture():
    def plans(arm, label, i):
        if i == 0 and label == "time":
            return {}
        if i == 0 and label == "off" and arm != "veto":
            return dict(label="none")

    data = _batch(plans=plans)
    key = next(k for k, c in data["cases"].items() if c["expected"] == "off")
    data["events"]["veto"][key] = data["events"]["current"][key] | dict(clips=[])
    pair = lab.summarize(**data)["paired"]["veto_vs_current"]
    assert pair["shared_clips"] == 1 and pair["shared_receipt_drift"] == 0
    assert pair["groups"]["requests"]["lost"]["published"] == 1
    removed = pair["removed"]["requests"]
    assert removed["n"] == removed["complete"] == 1 and not removed["first_hit"]
    # Supply exactly the same wave to the earlier BA14 acquisition check.
    # The matrix carries its blockers forward even for a non-hit.
    cases = {key: data["cases"][key]}
    events = {a: {key: stream[key]} for a, stream in data["events"].items()}
    for stream in events.values():
        capture.validate_events(stream, cases)
    meters = {
        a: [dict(id=key, checked=0, matched=0, published=0, matched_published=0)]
        for a in ("observe", "veto")
    }
    audit = live_compare.compare(
        cases, (events, deepcopy(events)), (meters, deepcopy(meters))
    )
    assert all(run["requests"]["veto"]["missing"] == 1 for run in audit["passes"])
    assert "veto_ordinary_changed" in audit["vetoes"]


@pytest.mark.parametrize(
    "fault,expected",
    [
        ("no_clock", "invalid_turbo_evidence"),
        ("missing_read", "invalid_receipt"),
        ("empty_reads", "unbound_read"),
        ("missing_history", "ks2_receipt"),
        ("no_confirmation_evidence", "inconsistent_confirmation"),
        ("no_attempt_evidence", "inconsistent_confirmation"),
        ("no_observation", "invalid_tr1_observation"),
        ("missing_peak", "ks2_receipt"),
    ],
)
def test_missing_evidence_is_not_interpreted_as_a_valid_negative(fault, expected):
    data = _batch(plans=lambda _, label, i: {} if label == "off" and not i else None)
    reads, receipts = data["reads"]["veto"], data["receipts"]["veto"]
    row = receipts[0]
    match fault:
        case "no_clock":
            del reads[0]["reads"][0]["latency_ms"]
        case "missing_read":
            row["missing_read"] = True
        case "empty_reads":
            reads[0]["reads"].clear()
        case "missing_history":
            del row["receipts"]
        case "no_confirmation_evidence":
            row["receipts"].clear()
        case "no_attempt_evidence":
            row["posts"].clear()
        case "no_observation":
            del row["transition"]["after"]
        case "missing_peak":
            del row["max_in_flight"]
        case _:
            raise AssertionError
    _seal(reads, receipts)
    with pytest.raises(Invalid, match=f"^{expected}$"):
        lab.summarize(**data)

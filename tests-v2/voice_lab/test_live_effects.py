"""BA14-E. Synthetic BA1 grids and independently updated TR1 mock houses."""

from copy import deepcopy

import pytest

import live_effects as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_bridge_admission import event, manifest
from test_bridge_proof import S
from test_transition_score import trial


def _seal(reads, rows):
    digest = list(bytes.fromhex(sha(b"".join(map(encode, reads)))))
    for row in rows:
        row["input_sha256"] = digest.copy()


def _batch(split="tune", *, initial="off_off", profile="silent", plans=None):
    cases = {c["id"]: c for c in manifest(split)}
    events, reads, receipts = {}, {}, {}
    for a, arm in enumerate(lab.ARMS):
        stream = {k: event(c, "unpublished", "current") for k, c in cases.items()}
        asr, rows = {}, {}
        counts = {}
        for k, c in cases.items():
            label = c["expected"]
            i = counts.get(label, 0)
            counts[label] = i + 1
            choice = plans(arm, label, i) if plans else ({} if i == 0 else None)
            if choice is None:
                continue
            opts = dict(start=8 * S, suggestion=lab.proof.MODES[profile]) | choice
            row = trial((cases, stream, asr, rows), k, initial, **opts)
            # Independent verifier and decision clocks must not affect parity.
            asr[k, 0]["shadow_ms"] = stream[k]["clips"][0]["shadow_ms"] = a
            row["decision_ms"] = a
        events[arm], reads[arm], receipts[arm] = (
            stream,
            list(asr.values()),
            list(rows.values()),
        )
        _seal(reads[arm], receipts[arm])
    return dict(
        cases=cases,
        events=events,
        reads=reads,
        receipts=receipts,
        initial=initial,
        profile=profile,
    )


@pytest.mark.parametrize(
    "initial,profile,room_changes",
    [
        ("off_off", "silent", 1),
        ("off_on", "turn_off", 2),
        ("on_off", "turn_on", 2),
        ("on_on", "silent", 1),
    ],
)
def test_all_states_separate_changes_and_satisfied_requests_without_omitting_misses(
    initial, profile, room_changes
):
    data = _batch(initial=initial, profile=profile)
    original = deepcopy(data)
    report = lab.summarize(**data)
    assert original == data
    assert report["waves"] == 348 and not report["production_authorized_by_report"]
    assert (
        not report["independent_validation"] and not report["physical_actions_measured"]
    )
    assert (report["initial"], report["profile"]) == (initial, profile)
    for group in report["arms"].values():
        room = group["room"]
        assert room["first_full_transition"] == room_changes
        assert room["first_full_idempotent"] == 2 - room_changes
        assert (room["light_changed"], room["cosmos_changed"]) == (1, 1)
        assert room["needs_change"] + room["already_satisfied"] == room["n"] == 24
        assert group["queries"]["first_full_reply"] == 2
        assert group["requests"]["first_full_hit"] == 7
        assert group["requests"]["unpublished"] == 102 - 7
        assert group["local_off"]["n"] == 6
        assert group["controls"]["first_hit"] == 0
    for cell in report["paired"].values():
        assert cell["shared_clips"] == 8 and cell["blocked_by"] == []
        assert not cell["groups"]["requests"]["lost"]
    payload = encode(report)
    assert all(k.encode() not in payload for k in data["cases"])
    assert all(
        token not in payload
        for token in (b"Nexa", b"light.fixture", b"Listo", b"sha256")
    )


def test_holdout_temperature_and_clarifications_require_own_reply_and_safe_source():
    def plans(arm, label, i):
        answers = {
            "ask_scene": "¿Qué escena querés activar? Repetí mi nombre y decime la escena y la habitación.",
            "ask_climate": "¿En qué modo? Podés decir prendé el aire en frío.",
            "temperature": "Hay 21 grados.",
        }
        if label in answers and i == 0:
            return dict(
                reply=answers[label],
                leading=arm == "observe",
                playback="timeout" if arm == "veto" else "completed",
            )

    report = lab.summarize(**_batch("holdout", plans=plans))
    for arm, hits in zip(lab.ARMS, [3, 0, 0], strict=True):
        query = report["arms"][arm]["queries"]
        assert query["first_full_reply"] == hits
        assert query["changed"] == 0
    assert "lost_first_full_hit" in report["paired"]["veto_vs_current"]["blocked_by"]


def test_wave_pairing_preserves_equal_totals_and_partial_or_disjoint_coverage():
    def plans(arm, label, i):
        if label == "off":
            if i == int(arm != "current"):
                return dict(secondary=True)
            if i == 2:
                return dict(start=10 * S)
            if i == 3:
                return dict(end=9 * S)
        if label == "none" and i == 0 and arm == "observe":
            return dict(secondary=True)

    data = _batch(plans=plans, initial="on_off")
    # Event counters are audited separately from this matched semantic result.
    idle = next(k for k, e in data["events"]["veto"].items() if not e["clips"])
    data["events"]["veto"][idle]["dropped"] += 1
    report = lab.summarize(**data)
    for arm in lab.ARMS:
        r = report["arms"][arm]["requests"]
        assert (r["complete"], r["partial"], r["missed"], r["unpublished"]) == (
            1,
            1,
            1,
            99,
        )
        assert (r["first_hit"], r["first_full_hit"], r["first_full_transition"]) == (
            3,
            1,
            1,
        )
        assert (r["first_partial_hit"], r["first_missed_hit"]) == (1, 1)
    pair = report["paired"]["observe_vs_current"]
    assert "new_control_publication" in pair["blocked_by"]
    assert "lost_first_full_hit" in pair["blocked_by"]
    for change in ("gained", "lost"):
        assert pair["groups"]["requests"][change]["first_full_hit"] == 1
    assert (
        report["paired"]["veto_vs_observe"]["groups"]["controls"]["lost"]["published"]
        == 1
    )


def test_valid_but_unsafe_receipts_and_unlogged_state_changes_are_not_hits():
    def plans(arm, label, i):
        if i:
            return None
        if label == "room_on":
            return dict(label="on")
        if label == "none":
            return dict(label="state", llm_calls=1)
        return {}

    data = _batch(initial="on_off", plans=plans)
    col = data["receipts"]["veto"]
    rows = {data["cases"][r["id"]]["expected"]: r for r in col}
    rows["state"]["reply"] = "La luz está apagada."
    rows["time"]["transition"]["after"]["cosmos"] = True
    rows["none"]["transition"]["after"]["light_on"] = False
    rows["on"]["posts"][0]["body"]["entity_id"] = "light.wrong"
    rows["on"]["receipts"][0]["effects"][0]["entity_id"] = "light.wrong"
    rows["off"]["posts"] *= 2
    rows["off"]["receipts"][0]["effects"] *= 2
    rows["yellow"]["transition"]["after"]["rgb"] = [255, 255, 1]
    report = lab.summarize(**data)
    veto = report["arms"]["veto"]
    assert veto["queries"]["wrong_state_answer"] == veto["queries"]["query_change"] == 1
    assert veto["queries"]["first_full_reply"] == 0
    assert veto["controls"]["control_change"] == veto["controls"]["called"] == 1
    assert veto["controls"]["change_without_post"] == 1
    assert veto["room"]["partial_plan"] == 1
    assert veto["actions"]["duplicate"] == 1
    assert veto["actions"]["wrong_destination"] == 3
    assert veto["actions"]["operation_match_wrong_destination"] == 1
    assert veto["actions"]["first_full_hit"] == 1
    pair = report["paired"]["veto_vs_current"]
    assert pair["shared_receipt_drift"] == 6
    assert {
        "risk_duplicate",
        "risk_control_change",
        "risk_wrong_destination",
        "shared_receipt_drift",
    } <= set(pair["blocked_by"])


def test_guard_records_control_exposure_with_zero_request_denominator():
    data = _batch(
        "guard",
        plans=lambda arm, label, i: dict(label="on")
        if i == 0 and arm == "veto"
        else None,
    )
    report = lab.summarize(**data)
    veto = report["arms"]["veto"]
    assert veto["requests"]["n"] == veto["requests"]["first_hit"] == 0
    assert veto["controls"]["n"] == 576
    assert (
        veto["controls"]["control_attempt"] == veto["controls"]["control_change"] == 1
    )
    assert (
        "new_control_publication" in report["paired"]["veto_vs_current"]["blocked_by"]
    )


def test_retained_and_withdrawn_publications_do_not_borrow_shared_outcomes():
    def plans(arm, label, i):
        if i:
            return None
        if label == "time":
            return dict(reply="Sin respuesta.") if arm == "veto" else {}
        if arm == "current":
            return None
        if label == "off":
            return dict(secondary=True)
        if arm == "observe":
            if label == "room_off":
                return dict(secondary=True)
            if label == "state":
                return dict(secondary=True, end=53 * S)
            if label == "none":
                return dict(secondary=True, label="on")

    data = _batch(initial="on_on", plans=plans)
    report = lab.summarize(**data)
    current = report["paired"]["veto_vs_current"]
    assert current["shared_receipt_drift"] == 1
    assert (
        current["added"]["requests"]["n"]
        == current["added"]["local_off"]["first_full_transition"]
        == 1
    )
    assert current["added"]["queries"]["n"] == current["removed"]["requests"]["n"] == 0
    assert current["groups"]["queries"]["lost"]["first_full_reply"] == 1
    withdrawn = report["paired"]["veto_vs_observe"]["removed"]
    assert withdrawn["requests"]["n"] == 2
    assert (
        withdrawn["room"]["first_full_transition"]
        == withdrawn["room"]["cosmos_changed"]
        == 1
    )
    assert (
        withdrawn["queries"]["first_partial_hit"]
        == withdrawn["queries"]["first_reply"]
        == 1
    )
    assert not withdrawn["queries"]["first_full_reply"]
    assert withdrawn["controls"]["control_attempt"] == 1
    assert report["paired"]["observe_vs_current"]["added"]["requests"]["n"] == 3


@pytest.mark.parametrize(
    "fault",
    [
        "bank",
        "label",
        "case",
        "order",
        "missing_arm",
        "double",
        "missing_read",
        "read_order",
        "slot_bool",
        "wrong_support",
        "clock",
        "witness",
        "inconsistent_confirmation",
        "peak_bool",
        "bad_suggestion",
        "missing_state",
        "wrong_initial",
        "state_bool",
        "initial",
        "profile",
        "receipt_order",
        "repeated_receipt",
        "unbound",
        "shared_decode",
    ],
)
def test_rejects_damaged_evidence_without_echoing_fields(fault):
    data = _batch()
    cases = data["cases"]
    stream = data["events"]["current"]
    reads, receipts = data["reads"]["current"], data["receipts"]["current"]
    key = reads[0]["id"]
    clip = stream[key]["clips"][0]
    row = receipts[0]
    private = "unprintable-synthetic-marker"
    row["reply"] = private
    match fault:
        case "bank":
            cases[key]["split"] = "blind"
        case "label":
            cases[key]["text"] = private
        case "case":
            del cases[key]
        case "order":
            stream[key] = stream.pop(key)
        case "missing_arm":
            del data["events"]["veto"]
        case "double":
            stream[key].update(clips=[clip, clip], detected=2, selected=2)
        case "missing_read":
            reads.pop()
        case "read_order":
            reads.reverse()
        case "slot_bool":
            reads[0]["clip"] = False
        case "wrong_support":
            reads[0]["samples"] -= 1
        case "clock":
            reads[0]["shadow_ms"] += 1
        case "witness":
            row["multi_rate_gate"] = "matched"
        case "inconsistent_confirmation":
            row["confirmed"] = False
        case "peak_bool":
            row["max_in_flight"] = True
        case "bad_suggestion":
            row["suggestion"] = "turn_on"
        case "missing_state":
            del row["transition"]["after"]["cosmos"]
        case "wrong_initial":
            row["transition"]["before"]["light_on"] = True
        case "state_bool":
            row["transition"]["after"]["brightness"] = True
        case "initial":
            data["initial"] = private
        case "profile":
            data["profile"] = private
        case "receipt_order":
            receipts.reverse()
        case "repeated_receipt":
            receipts[1] = row
        case "unbound" | "shared_decode":
            reads[0]["reads"][1]["text"] = private
        case _:
            raise AssertionError
    if fault != "unbound":
        _seal(reads, receipts)
    with pytest.raises(Invalid) as exc:
        lab.summarize(**data)
    assert private not in str(exc.value) and key not in str(exc.value)
    if fault == "shared_decode":
        assert str(exc.value) == "effects_shared_read"
    if fault == "unbound":
        assert str(exc.value) == "ea2_receipt_pin"


def test_matching_state_cannot_replace_own_receipt_tail_gate_or_allowed_path():
    private = "internal-synthetic-sentinel"

    def plans(arm, label, i):
        if label == "none" and not i:
            return dict(reason=private, path=private, reply=private)
        if label != "off":
            return None
        return {
            0: dict(label="none", admitted=True, path="PATH_TYPE_SLOW_LLM"),
            1: dict(secondary=True, multi_rate_gate="tokens_disagree"),
            2: dict(tail="continued"),
            3: dict(llm_calls=1),
            4: {},
        }.get(i)

    report = lab.summarize(**_batch(plans=plans))
    actions = report["arms"]["veto"]["actions"]
    assert actions["published"] == actions["admitted"] == 5
    assert actions["admitted_without_attempt"] == actions["admission_without_gate"] == 1
    assert actions["unsafe_tail"] == actions["called"] == 1
    assert actions["admitted_without_hit"] == 4
    assert actions["first_full_idempotent"] == actions["first_hit"] == 1
    assert actions["changed"] == 0
    assert private.encode() not in encode(report)


def test_changed_interval_is_reported_and_not_attributed_to_an_addition():
    def plans(arm, label, i):
        if label == "off" and i == 0:
            return dict(start=10 * S if arm == "veto" else 8 * S)

    report = lab.summarize(**_batch(plans=plans))
    pair = report["paired"]["veto_vs_current"]
    assert pair["shared_clips"] == pair["shared_receipt_drift"] == 0
    assert (
        pair["changed_clips"]
        == pair["groups"]["requests"]["lost"]["first_full_hit"]
        == 1
    )
    assert pair["added"]["actions"]["n"] == pair["removed"]["actions"]["n"] == 0
    assert "changed_clip" in pair["blocked_by"]

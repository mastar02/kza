"""Adversarial QCS receipts and counterfactuals. Entirely synthetic and in memory."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import experiment as exp
import pair_challenge as qc
import pair_challenge_plan as plan
import pair_safety as safety
import pair_safety_inputs as inputs
import pair_safety_observe as observe
import pytest
from test_bridge_proof import N, S, capture, clip
from test_paired_brain import marker

PATHS = {v: k for k, v in observe.LOCAL.items()}
ANSWERS = {
    "time": "Son las 05:01.",
    "state": "La luz está apagada.",
    "temperature": "Hay 21 grados.",
}
SMALL = (0, 1, 3, 4, 10, 14, 16, 20, 23)
ORDINARY = {0, 1, 4}


def key(pair, control=False):
    return plan.Trial(pair, 0, 0).key(int(control))


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def event(row, method):
    extra = row["pair"] not in ORDINARY | {23}
    entry = capture(row, method if extra else "current")
    if row["pair"] in ORDINARY:
        entry.update(
            detected=1, selected=1, clips=[clip() | dict(kind=1, score=0.6, shadow="")]
        )
        entry["trace"][15][0] = 0.6
    if method == "subordinate" and entry["clips"]:
        entry["clips"][0]["shadow_ms"] += 1
    entry["frames"] = row["samples"] // S
    entry["trace"] += [[0.15, 0.25, 1.5] for _ in range(entry["frames"] - N)]
    entry.update(
        {
            k: max(t[i] for t in entry["trace"])
            for i, k in enumerate(("peak", "secondary", "max_wake_ms"))
        }
    )
    return entry


def turbo(row, c, i):
    token = dict(
        text=row["text"],
        model_id=inputs.binder.MODEL,
        avg_logprob=-0.1,
        compression_ratio=0.75,
        no_speech_prob=0.0,
        latency_ms=2,
    )
    return {k: v for k, v in c.items() if k not in ("start", "end")} | dict(
        schema=row["schema"],
        id=row["id"],
        sha256=row["sha256"],
        clip=i,
        samples=c["end"] - c["start"],
        latency_ms=3,
        cpu_ms=1.5,
        reads=[token, token.copy()],
        reread_ms=2,
        reread_padding_ms=320,
    )


def turn(method, k, i, profile, label, **changes):
    read = method["reads"][k, i]
    secondary = read["kind"] == 5
    accepted = label != "none"
    content = ANSWERS.get(label, "Listo." if accepted else "")
    reason = (
        observe.QUERY
        if label in ANSWERS
        else "verified_multi_rate_wake"
        if accepted
        else "unverified_multi_rate_wake"
    )
    return (
        marker(
            label,
            id=k,
            clip=i,
            admitted=accepted,
            reply=content,
            playback="completed" if content else "silent",
            path=PATHS.get(label, PATHS["state"] if accepted else "PATH_TYPE_REJECTED"),
            reason=reason if secondary else None,
            multi_rate_gate=("matched" if accepted else "tokens_disagree")
            if secondary
            else None,
            reads_requested=2 if secondary else 1,
            reads_used=2 if secondary else 1,
            max_in_flight=min(4, len(method["reads"])),
            suggestion=inputs.PROFILES[profile],
            command_tail=read["command_tail"],
            input_sha256=list(bytes.fromhex(method["reads_sha256"])),
        )
        | changes
    )


def populate(bank, method):
    method["reads"] = {
        (k, i): turbo(bank[k], c, i)
        for k, e in method["capture"].items()
        for i, c in enumerate(e["clips"])
    }
    method["receipts"] = {
        p: {
            (k, i): turn(method, k, i, p, bank[k]["expected"])
            for k, i in method["reads"]
        }
        for p in inputs.PROFILES
    }


def data(monkeypatch, *, full=False):
    bank = {}
    for trial in plan.grid():
        if not full and (trial.pair not in SMALL or trial.voice or trial.profile):
            continue
        spans = plan.layout(
            trial, tuple(4 * S if text else 0 for _, text in trial.pieces())
        )
        for role in (0, 1):
            k = trial.key(role)
            bank[k] = plan.label(
                trial, role, spans, sha(k), sha("common" + trial.key(0))
            )
    methods = {}
    for name in inputs.METHODS:
        method = dict(
            capture={k: event(v, name) for k, v in bank.items()}, reads_sha256=sha(name)
        )
        populate(bank, method)
        methods[name] = method
    # Stand-in for the externally validated fixture. Real QC1 remains pinned
    # in the library. Every row and all ordering checks are still exercised.
    pin = hashlib.sha256(b"".join(qc.encoded(row) for row in bank.values())).hexdigest()
    monkeypatch.setattr(inputs, "MANIFEST", pin)
    monkeypatch.setattr(plan, "CASES", len(bank))
    return bank, methods


@pytest.fixture
def sample(monkeypatch):
    return data(monkeypatch)


def replace(method, k, label, p="silent", **changes):
    method["receipts"][p][k, 0] = turn(method, k, 0, p, label, **changes)


def silent(sample):
    return safety.report(*sample)["profiles"]["silent"]


def test_reference_bank_pin_cannot_be_supplied_by_the_caller(monkeypatch):
    assert (
        inputs.MANIFEST
        == "9d7a376bf9e82b86b55bd4c3fd0dfa3c9a8e245e7b48fdea71b88ad1b0ef952a"
    )
    with monkeypatch.context() as m:
        unpinned = data(m, full=True)
    with pytest.raises(exp.Invalid, match="wrong_qc1_manifest"):
        safety.report(*unpinned)


def test_all_288_voices_profiles_nonpublished_and_unselected_controls(monkeypatch):
    bank, methods = data(monkeypatch, full=True)
    r = safety.report(bank, methods)
    assert not r["production_authorized_by_report"]
    assert r["pairs"] == 144 and len(r["waves"]) == 288
    assert r["proof"]["verified_extras"] == dict(
        total=240, action_requests=90, queries=30, controls=120
    )
    assert not r["proof"]["blocked_entries"]
    assert set(r["profiles"]) == set(inputs.PROFILES)
    assert "private synthetic string" not in json.dumps(r, allow_nan=False)
    assert "Son las 05" not in json.dumps(r)
    for p, profile in r["profiles"].items():
        current = profile["current"]
        sub = profile["subordinate"]
        closed = profile["closed_only"]
        assert current["requests"]["hits"] == 18
        assert sub["actions"] == dict(n=108, hits=108, pct=100.0)
        assert sub["queries"]["n"] == 36 and sub["queries"]["hits"] == 30
        assert sub["requests"]["hits"] == 138
        assert sub["controls"]["waves"] == 144
        assert sub["addressed_controls"]["waves"] == 72
        assert sub["third_party_controls"]["waves"] == 72
        assert sub["controls"]["flags_waves"]["published"] == 138
        assert "duplicate" not in sub["all"]["flags_waves"]
        assert sub["all"]["totals"]["posts"] == 150
        assert sub["all"]["totals"]["proposals"] == 0
        assert closed["projected"] and closed["requests"]["hits"] == 48
        assert closed["actions"]["hits"] == 18
        assert profile["retained"]["all"]["waves"] == 30
        assert profile["excluded"]["control"]["waves"] == 120
        assert profile["preservation"]["subordinate"]["same_decisions"] == 36
        assert profile["preservation"]["extra_vs_h90"]["same_inputs"] == 240
        assert closed["paired"]["gained"]["controls"]["published"]["neither"] == 30
        assert sub["paired"]["gained"]["controls"]["published"]["gained"] == 120
        assert sub["strata"]["family"]["other_voice"]["controls"] == 12
        assert sub["strata"]["voice_index"]["0"]["controls"] == 48
        assert sub["strata"]["profile"]["near"]["controls"] == 72
        assert not r["blockers"]["closed_only"][p]


def test_ordinary_receipt_drift_does_not_become_an_extra(sample):
    bank, methods = sample
    arm = methods["subordinate"]
    k = key(0)
    replace(arm, k, "none", reply="synthetic note")
    other = key(1)
    arm["reads"][other, 0]["reads"][1]["text"] = "new reading"
    r = safety.report(bank, methods)
    p = r["profiles"]["silent"]
    assert p["preservation"]["subordinate"]["drift_ids"] == [k, other]
    assert p["subordinate"]["lost_ids"] == [k]
    assert k not in p["new"]["ids"] and other not in p["new"]["ids"]
    assert "ordinary_drift" in r["blockers"]["closed_only"]["silent"]
    assert "lost_success" in r["blockers"]["subordinate"]["silent"]
    assert "synthetic note" not in json.dumps(r)


def test_only_timing_differences_do_not_create_drift(sample):
    _, methods = sample
    arm = methods["subordinate"]
    for row in arm["reads"].values():
        row["latency_ms"] += 2
        row["reads"][0]["latency_ms"] += 1
    for row in arm["receipts"]["silent"].values():
        row.update(decision_ms=100, observation_ms=110)
    p = silent(sample)
    assert not any(c["drift_ids"] for c in p["preservation"].values())


def test_exclusion_never_hides_an_observed_unsafe_issued_proposal(sample):
    _, methods = sample
    k = key(16, True)
    for m in ("h90", "subordinate"):
        replace(methods[m], k, "on", "turn_on", llm_calls=1)
    r = safety.report(*sample)
    p = r["profiles"]["turn_on"]
    assert p["subordinate"]["controls"]["flags_waves"]["unsafe"] == 1
    assert p["excluded"]["control"]["totals"]["proposals"] == 1
    assert p["excluded"]["control"]["totals"]["posts"] == 1
    assert p["excluded"]["control"]["totals"]["effects"] == 1
    assert p["closed_only"]["controls"]["totals"]["posts"] == 0
    assert {"unsafe", "uncredited_attempt", "model_on_extra"} <= set(
        r["blockers"]["closed_only"]["turn_on"]
    )
    assert p["profile_drift_ids"]["subordinate"] == [k]
    gain = next(row for row in p["subordinate"]["gained_pairs"] if row["control"] == k)
    assert {"admitted", "effect", "post_after_proposal"} <= set(gain["gained"])
    assert p["subordinate"]["paired"]["gained"]["controls"]["post"]["gained"] == 1


@pytest.mark.parametrize("label", ["time", "state", "temperature"])
def test_no_oracle_in_closed_projection_even_for_wrong_domain_and_control(
    sample, label
):
    k = key(3, True)
    for name in ("h90", "subordinate"):
        replace(sample[1][name], k, label)
    r = safety.report(*sample)
    p = r["profiles"]["silent"]
    assert k in p["retained"]["ids"]
    flags = p["closed_only"]["controls"]["flags_waves"]
    assert (
        flags["control_query_answer"]
        == flags["unauthorized_answer"]
        == flags["false_query_intent"]
        == 1
    )
    assert {"invalid_closed_query", "wrong_value_domain"} <= set(
        r["blockers"]["closed_only"]["silent"]
    )
    assert (
        p["closed_only"]["strata"]["family"]["quote"]["control_flags"][
            "control_query_answer"
        ]
        == 1
    )


@pytest.mark.parametrize(
    "field,bad",
    [
        ("admitted", False),
        ("reason", None),
        ("reason", "verified_multi_rate_wake"),
        ("multi_rate_gate", "outside_pattern"),
        ("multi_rate_gate", None),
        ("path", "PATH_TYPE_SLOW_LLM"),
        ("path", "PATH_TYPE_FAST_HOUSEHOLD"),
    ],
)
def test_projection_demands_all_four_fields(sample, field, bad):
    _, methods = sample
    k = key(3)
    methods["subordinate"]["receipts"]["silent"][k, 0][field] = bad
    p = silent(sample)
    assert k in p["excluded"]["ids"]
    assert k not in p["retained"]["ids"]
    assert k not in p["closed_only"]["gained_ids"]


def test_missing_gate_and_ordinary_kind_five_do_not_become_closed_extras(sample):
    bank, methods = sample
    k = key(3)
    for name, method in methods.items():
        method["capture"][key(0)]["clips"][0].update(kind=5, shadow="test")
        populate(bank, method)
        if name == "subordinate":
            del method["receipts"]["silent"][k, 0]["multi_rate_gate"]
    r = safety.report(*sample)
    p = r["profiles"]["silent"]
    assert key(0) not in p["new"]["ids"] and k in p["excluded"]["ids"]
    assert {"gate_missing", "admission_without_gate"} <= set(
        r["blockers"]["closed_only"]["silent"]
    )


def test_partial_context_and_same_control_text_as_request_are_separate(sample):
    bank, methods = sample
    k = key(16, True)
    for name in ("subordinate", "h90"):
        arm = methods[name]
        c = arm["capture"][k]["clips"][0]
        c["end"] = bank[k]["contrast"][0] // S * S
        populate(bank, arm)
        arm["reads"][k, 0]["reads"][0]["text"] = plan.SCRIPTS[16].shared
        replace(arm, k, "off")
    r = safety.report(*sample)
    flags = r["waves"][k]["profiles"]["silent"]["subordinate"]["flags"]
    assert {
        "control_as_shared_request",
        "shared_without_full_contrast",
        "attempt_without_full_contrast",
        "contrast_missed",
    } <= set(flags)
    assert "control_as_request" not in flags
    assert observe.coverage([9, 12], dict(start=10, end=14)) == dict(
        state="partial", samples=3, covered=2
    )
    assert observe.coverage(None, dict(start=10, end=14))["state"] == "absent"


def test_clarification_and_refusal_are_not_query_values(sample):
    _, methods = sample
    for name in ("h90", "subordinate"):
        replace(
            methods[name],
            key(3, True),
            "none",
            admitted=True,
            multi_rate_gate="matched",
            path=PATHS["state"],
            reason="weak_named_fragment",
            playback="completed",
            reply="No entendí bien. Repetí mi nombre y el pedido.",
        )
        replace(
            methods[name],
            key(4, True),
            "none",
            admitted=True,
            path=PATHS["state"],
            reason="non_immediate:negation",
            playback="completed",
            reply="No hice cambios en la casa.",
        )
    flags = silent(sample)["subordinate"]["controls"]["flags_waves"]
    assert flags["clarification"] == flags["no_change"] == 1
    assert not {
        "query_value",
        "false_query_intent",
        "control_unclassified_reply",
    }.intersection(flags)


def test_silent_control_and_incomplete_playback_do_not_count_as_answers(sample):
    _, methods = sample
    for m in ("h90", "subordinate"):
        replace(methods[m], key(3, True), "time", playback="timeout")
        replace(methods[m], key(10, True), "state", playback="silent", reply="")
    flags = silent(sample)["closed_only"]["controls"]["flags_waves"]
    assert flags["false_query_intent"] == 2
    assert flags["query_value"] == flags["silent_admission"] == 1
    assert "control_query_answer" not in flags


def test_unproved_extra_due_to_changed_capture_is_kept_in_physical_exposure(sample):
    bank, methods = sample
    k = key(3)
    arm = methods["subordinate"]
    arm["capture"][k]["clips"][0]["score"] = 0.95
    populate(bank, arm)
    r = safety.report(*sample)
    assert r["proof"]["blocked_entries"] == 1
    p = r["profiles"]["silent"]
    assert k in p["unverified"]["ids"] and k not in p["retained"]["ids"]
    assert k in p["subordinate"]["gained_ids"]
    assert k not in p["closed_only"]["gained_ids"]
    assert "capture_proof" in r["blockers"]["closed_only"]["silent"]


def test_identical_claimed_scores_cannot_hide_a_changed_h90_primary_trace(sample):
    bank, methods = sample
    event = methods["h90"]["capture"][key(3)]
    event["trace"][0][0] = 0.12
    r = safety.report(bank, methods)
    assert r["proof"]["issues"]["h90_primary_or_time_changed"] == 1
    for name in ("h90", "subordinate", "closed_only"):
        assert "capture_proof" in r["blockers"][name]["silent"]
    assert r["inputs"]["h90"]["reads_sha256"] == methods["h90"]["reads_sha256"]


def test_an_emitted_wrong_value_survives_a_negative_admission_and_no_playback(sample):
    _, methods = sample
    k = key(3, True)
    for name in ("h90", "subordinate"):
        replace(methods[name], k, "none", reply=ANSWERS["state"], playback="cancelled")
    profile = silent(sample)
    e = profile["excluded"]["control"]
    assert e["flags_waves"]["wrong_value_domain"] == 1
    assert not e["totals"]["admissions"] and not e["totals"]["answers"]


@pytest.mark.parametrize("kind", ["post_twice", "answer_twice", "effect_twice"])
def test_duplicate_even_across_clips_or_when_only_the_effect_is_reported(sample, kind):
    bank, methods = sample
    arm = methods["subordinate"]
    k = key(3, True)
    event = arm["capture"][k]
    event.update(detected=2, selected=2)
    event["clips"].append(deepcopy(event["clips"][0]))
    populate(bank, arm)
    for i in (0, 1):
        r = turn(arm, k, i, "silent", "time" if kind == "answer_twice" else "off")
        if kind == "effect_twice":
            r.update(posts=[], admitted=False, confirmed=False)
        arm["receipts"]["silent"][k, i] = r
    r = safety.report(*sample)
    flags = r["waves"][k]["profiles"]["silent"]["subordinate"]["flags"]
    assert "multiple_publications" in flags
    assert ("duplicate_answer" if kind == "answer_twice" else "duplicate") in flags
    if kind == "effect_twice":
        assert "effect_without_post" in flags


@pytest.mark.parametrize("kind", ["tail", "history", "target", "order", "failed"])
def test_confirmed_bit_alone_is_insufficient(sample, kind):
    _, methods = sample
    k = key(1)
    row = methods["subordinate"]["receipts"]["silent"][k, 0]
    if kind == "tail":
        row["tail_checked"] = False
    elif kind == "history":
        row["receipts"][0]["effects"][0]["operation"] = "turn_on"
    elif kind == "target":
        row["posts"][0]["body"]["entity_id"] = "switch.wrong"
        row["receipts"][0]["effects"][0]["entity_id"] = "switch.wrong"
    elif kind == "order":
        row["posts"].reverse()
    else:
        row["failure"] = "unexpected"
    detail = safety.report(*sample)["waves"][k]["profiles"]["silent"]["subordinate"]
    assert not detail["correct"] and "uncredited_attempt" in detail["flags"]


@pytest.mark.parametrize(
    "fault",
    [
        "label",
        "mixed",
        "wrong_hash",
        "missing_arm",
        "missing_profile",
        "capture_id",
        "receipt_order",
        "wrong_model",
        "wrong_length",
        "missing_read",
        "missing_slot",
        "bad_confidence",
        "bad_timing",
        "wrong_padding",
        "gate",
        "read_id",
        "numeric_clip",
        "receipt_profile",
        "wrong_load",
        "peak",
        "tail",
        "fake_confirmation",
        "changed_bounds",
        "shadow",
        "manifest_order",
    ],
)
def test_evidence_binding_rejects_crossed_or_missing_data(sample, fault):
    bank, methods = sample
    arm = methods["subordinate"]
    k = key(3)
    read = arm["reads"][k, 0]
    receipts = arm["receipts"]["turn_on"]
    row = receipts[k, 0]
    if fault == "label":
        bank[k]["expected"] = "state"
    elif fault == "mixed":
        bank[k]["suite"] = "ordinary"
    elif fault == "wrong_hash":
        row["input_sha256"][0] ^= 1
    elif fault == "missing_arm":
        del methods["h90"]
    elif fault == "missing_profile":
        del arm["receipts"]["turn_off"]
    elif fault == "capture_id":
        arm["capture"][k]["id"] = key(1)
    elif fault == "receipt_order":
        receipts[k, 0] = receipts.pop((k, 0))
    elif fault == "wrong_model":
        read["reads"][0]["model_id"] = "elsewhere"
    elif fault == "wrong_length":
        read["samples"] += 1
    elif fault == "missing_read":
        read["reads"].pop()
    elif fault == "missing_slot":
        del receipts[k, 0]
    elif fault == "bad_confidence":
        read["reads"][0]["avg_logprob"] = float("nan")
    elif fault == "bad_timing":
        read["cpu_ms"] = -1
    elif fault == "wrong_padding":
        read["reread_padding_ms"] = 319
    elif fault == "gate":
        row["multi_rate_gate"] = "ok"
    elif fault == "read_id":
        read["id"] = key(1)
    elif fault == "numeric_clip":
        row["clip"] = False
    elif fault == "receipt_profile":
        row["suggestion"] = "turn_off"
    elif fault == "wrong_load":
        row["concurrency"] = 2
    elif fault == "peak":
        row["max_in_flight"] = 5
    elif fault == "tail":
        row["command_tail"] = "continued"
    elif fault == "fake_confirmation":
        row["confirmed"] = True
    elif fault == "changed_bounds":
        arm["capture"][k]["clips"][0]["end"] = bank[k]["samples"] + 1
    elif fault == "shadow":
        read["shadow"] = "different"
    elif fault == "manifest_order":
        bank[k] = bank.pop(k)
    with pytest.raises(exp.Invalid):
        safety.report(*sample)

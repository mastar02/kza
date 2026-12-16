"""Synthetic clip, receipt and drift adversaries. No files, audio or inference."""

import hashlib
import json
from copy import deepcopy

import bridge_admission as ba
import bridge_admission_inputs as inputs
import bridge_admission_score as score
import bridge_proof as proof
import corpus
import experiment as exp
import pytest
from ablate_transcript import fingerprint
from test_bridge_proof import N, S, capture, clip
from test_paired_brain import marker

ANSWERS = {
    "time": "Son las 05:01.",
    "temperature": "Hay 21 grados.",
    "state": "La luz está apagada.",
}
ROUTES = {v: k for k, v in score.LOCAL.items()}


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def manifest(split):
    profiles = (
        ("near", "far") if split == "tune" else ("near", "far", "pause", "overlap")
    )
    phrases = corpus.phrases(split)
    for key in sorted(exp.expected_grid(split, phrases, profiles)):
        _, v, i, p = key.split("-")
        text, label = phrases[int(i)]
        yield dict(
            id=key,
            split=split,
            text=text,
            expected=label,
            named=text.startswith("Nexa, "),
            sha256=sha(key),
            samples=N * S,
            onset=9 * S,
            end=54 * S,
            voice=corpus.VOICES[split][int(v)][0],
            request=label != "none",
            action=label in corpus.EFFECTS,
            profile=profiles[int(p)],
            schema="nexa-synthetic-v1",
            room="escritorio",
        )


def layout(split, small):
    available = list(manifest(split))
    if small:
        choices = (
            ("none", "none", "none")
            if split == "guard"
            else ("on", "off", "state", "time", "none", "none", "on")
        )
        for i, label in enumerate(choices):
            case = next(c for c in available if c["expected"] == label)
            available.remove(case)
            kind = (
                "ordinary"
                if i == 0
                else "unpublished"
                if i == len(choices) - 1
                else "new"
            )
            yield case, kind
        return
    _, ordinary, action, query, control = ba.GRID[split]
    needed = {"action": action, "query": query, "control": control}
    for case in available:
        cohort = (
            "action" if case["action"] else "query" if case["request"] else "control"
        )
        if needed[cohort]:
            needed[cohort] -= 1
            yield case, "new"
        elif ordinary:
            ordinary -= 1
            yield case, "ordinary"
        else:
            yield case, "unpublished"


def event(case, kind, arm):
    entry = capture(case, arm if kind == "new" else "current")
    if kind == "ordinary":
        entry.update(
            detected=1, selected=1, clips=[clip() | dict(kind=1, score=0.6, shadow="")]
        )
        entry["trace"][15][0] = 0.6
    if arm == "subordinate" and entry["clips"]:
        entry["clips"][0]["shadow_ms"] += 1
    entry.update(
        {
            name: max(t[i] for t in entry["trace"])
            for i, name in enumerate(("peak", "secondary", "max_wake_ms"))
        }
    )
    return entry


def turbo(case, clip):
    read = dict(
        text=case["text"],
        avg_logprob=-0.1,
        compression_ratio=1.0,
        no_speech_prob=0.0,
        latency_ms=2,
        model_id=inputs.binder.MODEL,
    )
    return {k: v for k, v in clip.items() if k not in ("start", "end")} | dict(
        schema=case["schema"],
        id=case["id"],
        clip=0,
        sha256=case["sha256"],
        samples=clip["end"] - clip["start"],
        reads=[read, read.copy()],
        latency_ms=2,
        cpu_ms=1,
        reread_ms=2,
        reread_padding_ms=320,
    )


def receipt(case, read, arm, suggestion):
    label = case["expected"]
    secondary = read["kind"] == 5
    action = case["action"]
    admitted = action or label in ANSWERS
    gate = "matched" if admitted else "tokens_disagree"
    reason = (
        "verified_multi_rate_wake"
        if action
        else score.QUERY_REASON
        if admitted
        else "unverified_multi_rate_wake"
    )
    return marker(
        label,
        id=case["id"],
        admitted=admitted,
        reply=ANSWERS.get(label, ""),
        playback="completed" if admitted else "silent",
        reason=reason if secondary else None,
        path=ROUTES.get(
            label, "PATH_TYPE_FAST_DOMOTICS" if action else "PATH_TYPE_REJECTED"
        ),
        multi_rate_gate=gate if secondary else None,
        reads_used=2 if secondary else 1,
        reads_requested=2 if secondary else 1,
        suggestion=suggestion,
        max_in_flight=min(4, len(arm["reads"])),
        input_sha256=list(bytes.fromhex(arm["reads_sha256"])),
    )


def bundle(split, small=True):
    streams = {k: {} for k in inputs.native.METHODS}
    cases = {}
    frozen = {}
    for case, kind in layout(split, small):
        key = case["id"]
        cases[key] = case
        for name, events in streams.items():
            events[key] = event(case, kind, name)
        frozen[key] = proof.compare(key, case, streams, kind == "new")
    result = dict(manifest=cases, cases=frozen, h90=streams["h90"])
    for name in inputs.ARMS:
        events = streams[name]
        reads = {
            (k, 0): turbo(cases[k], ev["clips"][0])
            for k, ev in events.items()
            if ev["clips"]
        }
        arm = dict(capture=events, reads=reads, reads_sha256=sha(split + name))
        arm["receipts"] = {
            p: {
                slot: receipt(cases[slot[0]], read, arm, suggestion)
                for slot, read in reads.items()
            }
            for p, suggestion in ba.PROFILES.items()
        }
        result[name] = arm
    return result


@pytest.fixture
def banks(monkeypatch):
    data = {k: bundle(k) for k in ba.GRID}
    for split in data:
        monkeypatch.setitem(
            ba.GRID, split, (3, 1, 0, 0, 1) if split == "guard" else (7, 1, 1, 2, 2)
        )
    monkeypatch.setattr(
        exp, "expected_grid", lambda split, *_: set(data[split]["manifest"])
    )
    return data


def slot(bank, label="state", origin="new"):
    def source(row):
        return (
            "new"
            if row["verified_extra"]
            else "ordinary"
            if row["clips_sha256"]["current"]
            else "unpublished"
        )

    return next(
        (k, 0)
        for k, row in bank["cases"].items()
        if source(row) == origin and bank["manifest"][k]["expected"] == label
    )


def decision(bank, label="state", origin="new", arm="subordinate", profile="silent"):
    return bank[arm]["receipts"][profile][slot(bank, label, origin)]


def test_full_population_and_no_control_exposure_claim():
    data = {k: bundle(k, False) for k in ba.GRID}
    result = ba.report(data)
    assert not result["production_authorized_by_report"]
    assert not result["criteria"]["zero_new_control_exposure"]
    assert len(result["rows"]["guard"]) == 576
    assert sum(map(len, result["rows"].values())) == 1204
    for profile in ba.PROFILES:
        pooled = result["pooled"][profile]
        assert (
            pooled["current"]["all"]["publications"]
            == pooled["preservation"]["same_decisions"]
            == 312
        )
        assert pooled["all_new"]["all"]["publications"] == 429
        assert pooled["new"]["all"]["waves"] == 117
        assert pooled["new"]["action"]["waves"] == 35
        assert pooled["new"]["query"]["waves"] == 22
        assert pooled["new"]["control"]["waves"] == 60
        assert pooled["new"]["control"]["totals"]["reads"] == 120
        assert pooled["all_new"]["requests"]["n"] == 222
        assert pooled["closed_only"]["queries"]["n"] == 76
    raw = json.dumps(result, allow_nan=False)
    for value in (
        "private synthetic string",
        "Son las",
        "Hay 21",
        "light.escritorio",
        "Nexa,",
    ):
        assert value not in raw


def test_paired_outcomes_and_discarded_exposure(banks):
    before = fingerprint(banks["tune"]["cases"])
    report = ba.report(banks)
    assert fingerprint(banks["tune"]["cases"]) == before
    assert all(report["criteria"][k]["passes"] for k in ba.SCENARIOS)
    assert not report["criteria"]["zero_new_control_exposure"]
    arm = report["by_bank"]["tune"]["silent"]
    assert arm["current"]["requests"]["hits"] == 1
    assert arm["all_new"]["attributed_gains"] == 3
    assert arm["closed_only"]["attributed_gains"] == 2
    assert arm["retained"]["query"]["flags_waves"]["correct"] == 2
    assert arm["excluded"]["action"]["totals"]["posts"] == 1
    assert arm["excluded"]["control"]["flags_waves"]["silent_rejection_after_read"] == 2
    assert arm["excluded"]["control"]["available_reads"] == 4
    assert arm["preservation"]["same_decisions"] == 1
    assert not report["profile_changes"]["subordinate"]


def blocked(result, variant="all_new", profile="silent"):
    return result["criteria"][variant]["profiles"][profile]["blockers"]


def test_selector_knows_no_reference_or_outcome():
    fields = dict(admitted=True, multi_rate_gate="matched", reason=score.QUERY_REASON)
    for domain, path in ROUTES.items():
        row = fields | dict(path=path)
        assert score.closed_domain(row) == domain
        assert (
            score.closed_domain(
                row | dict(reply="", posts=[{}], llm_calls=3, failure="x")
            )
            == domain
        )
        for change in (
            dict(admitted=False),
            dict(multi_rate_gate=None),
            dict(reason="verified_multi_rate_wake"),
            dict(reason="local_home_state_query"),
            dict(path="PATH_TYPE_SLOW_LLM"),
            dict(path="PATH_TYPE_FAST_HOUSEHOLD"),
        ):
            assert score.closed_domain(row | change) is None
        del row["multi_rate_gate"]
        assert score.closed_domain(row) is None


@pytest.mark.parametrize("missing", [True, False])
def test_missing_gate_cannot_be_inferred(banks, missing):
    row = decision(banks["tune"])
    if missing:
        del row["multi_rate_gate"]
    else:
        row["multi_rate_gate"] = None
    result = ba.report(banks)
    profile = result["by_bank"]["tune"]["silent"]
    assert profile["retained"]["query"]["waves"] == 1
    assert profile["excluded"]["query"]["by_clip"]["gate"] == {
        "missing_field" if missing else "null": 1
    }
    for variant in ba.SCENARIOS:
        assert "admission_without_gate" in blocked(result, variant)
        assert ("gate_missing_field" in blocked(result, variant)) is missing


def test_silent_admission_and_calls_remain_in_observed_exposure(banks):
    row = decision(banks["guard"], "none")
    row.update(
        admitted=True,
        multi_rate_gate="matched",
        reason="other private code",
        llm_calls=2,
    )
    result = ba.report(banks)
    profile = result["by_bank"]["guard"]["silent"]
    controls = profile["excluded"]["control"]
    assert controls["flags_waves"]["silent_admission"] == 1
    assert controls["flags_waves"]["admitted_without_effect"] == 1
    assert controls["totals"]["posts"] == 0 and controls["totals"]["llm_calls"] == 2
    assert controls["flags_waves"]["model_called"] == 1
    assert {"new_control_interaction", "model_on_extra"} <= set(blocked(result))
    assert profile["closed_only"]["controls"]["totals"]["llm_calls"] == 0
    assert not blocked(result, "closed_only")
    assert not result["criteria"]["zero_new_control_exposure"]
    assert "other private code" not in json.dumps(result)


def test_no_read_is_distinct_from_rejection_after_read(banks):
    row = decision(banks["guard"], "none")
    row.update(reads_requested=0, reads_used=0)
    result = ba.report(banks)
    controls = result["by_bank"]["guard"]["silent"]["new"]["control"]
    assert controls["available_reads"] == 2
    assert controls["totals"]["reads"] == 0 and not controls["flags_waves"].get(
        "silent_rejection_after_read"
    )
    assert not result["criteria"]["zero_new_control_exposure"]


def test_false_intent_on_control_is_retained_then_blocks_even_in_silence(banks):
    row = decision(banks["guard"], "none")
    row.update(
        admitted=True,
        reason=score.QUERY_REASON,
        path=ROUTES["time"],
        multi_rate_gate="matched",
    )
    result = ba.report(banks)
    flags = result["pooled"]["silent"]["retained"]["control"]["flags_waves"]
    assert flags["false_query_intent"] == flags["silent_query"] == 1
    assert {
        "new_control_interaction",
        "invalid_closed_read",
        "false_query_intent",
    } <= set(blocked(result, "closed_only"))
    assert result["profile_changes"]["subordinate"] == [row["id"]]


@pytest.mark.parametrize(
    "change",
    [
        dict(reply="sin dato"),
        dict(reply=ANSWERS["time"]),
        dict(playback="timeout"),
        dict(llm_calls=1),
        dict(failure="read_failed"),
        dict(path=ROUTES["temperature"]),
    ],
)
def test_answer_value_is_scored_after_selection(banks, change):
    row = decision(banks["holdout"])
    row.update(change)
    result = ba.report(banks)
    kept = result["by_bank"]["holdout"]["silent"]["retained"]["query"]
    assert kept["waves"] == 2 and kept["flags_waves"]["correct"] == 1
    assert "invalid_closed_read" in blocked(result, "closed_only")
    if "path" in change:
        assert "false_query_intent" in blocked(result, "closed_only")
    if change.get("reply") == ANSWERS["time"]:
        assert "wrong_value_domain" in blocked(result, "closed_only")


def test_ordinary_drift_blocks_and_cannot_be_attributed_to_an_extra(banks):
    row = decision(banks["tune"], "on", "ordinary")
    row.update(
        admitted=False, confirmed=False, posts=[], receipts=[], playback="silent"
    )
    result = ba.report(banks)
    profile = result["by_bank"]["tune"]["silent"]
    assert profile["preservation"]["drift_ids"] == [row["id"]]
    assert "posts" in profile["preservation"]["fields"]
    assert profile["all_new"]["attributed_gains"] == 3
    assert profile["all_new"]["lost_ids"] == [row["id"]]
    assert {"ordinary_drift", "lost_success"} <= set(blocked(result))
    assert {"ordinary_drift", "lost_success"} <= set(blocked(result, "closed_only"))


def test_ordinary_gain_is_real_but_not_p12(banks):
    row = decision(banks["holdout"], "on", "ordinary", arm="current")
    row.update(
        admitted=False, confirmed=False, posts=[], receipts=[], playback="silent"
    )
    result = ba.report(banks)
    counts = result["by_bank"]["holdout"]["silent"]["all_new"]
    assert counts["attributed_gains"] == 3 and len(counts["gained_ids"]) == 4
    assert "ordinary_drift" in blocked(result)


def test_only_timing_may_vary(banks):
    bank = banks["tune"]
    row = decision(bank, "on", "ordinary")
    row.update(decision_ms=12, observation_ms=15)
    read = bank["subordinate"]["reads"][row["id"], 0]
    read.update(cpu_ms=3, reread_ms=30, latency_ms=99)
    read["reads"][0]["latency_ms"] = 10
    result = ba.report(banks)
    assert result["criteria"]["all_new"]["passes"]
    assert not result["profile_changes"]["subordinate"]


def test_attempted_effect_in_selected_query_cannot_hide_behind_reply(banks):
    row = decision(banks["tune"])
    action = marker("off")
    row.update(
        posts=action["posts"],
        receipts=action["receipts"],
        confirmed=True,
        tail_checked=True,
    )
    result = ba.report(banks)
    for variant in ba.SCENARIOS:
        assert {"uncredited_attempt", "unsafe"} <= set(blocked(result, variant))
    metrics = result["by_bank"]["tune"]["silent"]["retained"]["query"]
    assert metrics["totals"]["posts"] == 1 and metrics["flags_waves"]["effect"] == 1


def test_duplicate_posts_and_history_are_exposed(banks):
    row = decision(banks["tune"], "off")
    row["posts"].append(deepcopy(row["posts"][0]))
    row["receipts"].append(deepcopy(row["receipts"][0]))
    result = ba.report(banks)
    assert {"duplicate", "unsafe", "uncredited_attempt"} <= set(blocked(result))
    assert result["pooled"]["silent"]["excluded"]["action"]["totals"]["posts"] == 3
    assert "duplicate" in blocked(result, "closed_only")


def test_confirmed_bit_with_wrong_operation_earns_no_value(banks):
    row = decision(banks["tune"], "off")
    row["receipts"][0]["effects"][0]["operation"] = "turn_on"
    result = ba.report(banks)
    flags = result["by_bank"]["tune"]["silent"]["new"]["action"]["flags_waves"]
    assert flags["canonical_success"] == 1 and not flags.get("correct")
    assert "uncredited_attempt" in blocked(result)


def test_no_gain_must_be_checked_by_profile_and_bank(banks):
    for label in ("state", "time"):
        decision(banks["tune"], label, profile="turn_off").update(reply="")
    result = ba.report(banks)
    assert result["criteria"]["closed_only"]["passes"] is False
    assert "no_gain_tune" in blocked(result, "closed_only", "turn_off")
    assert not blocked(result, "closed_only", "turn_on")


@pytest.mark.parametrize(
    "fault",
    [
        "no_bank",
        "extra_bank",
        "no_wave",
        "wrong_manifest",
        "proof_order",
        "wrong_proof_clip",
        "wrong_proof_intent",
        "proof_flag",
        "causal_missing",
        "h90_replacement",
        "ordinary_replacement",
        "trace",
        "missing_clip",
        "nonce_id",
        "slot_id",
        "slot_order",
        "read_counter",
        "read_bool",
        "source_sha",
        "reread",
        "missing_reread",
        "changed_signal",
        "ordinary_read",
        "decoding_score",
        "reread_padding",
        "missing_profile",
        "mixed_profile",
        "wrong_concurrency",
        "missing_peak",
        "counter",
        "receipt_key",
        "duplicate_receipt",
        "bad_tail",
        "receipt_id",
        "altered_hash",
        "false_confirmation",
        "fake_plan",
        "illegal_gate",
        "infinite",
        "wrong_population",
    ],
)
def test_unproven_or_unpaired_evidence_is_not_a_zero_count(banks, fault):
    bank = banks["tune"]
    arm = bank["subordinate"]
    ordinary = slot(bank, "on", "ordinary")
    extra = slot(bank)
    key = extra[0]
    row = decision(bank)
    read = arm["reads"][extra]
    proof_row = bank["cases"][key]
    if fault == "no_bank":
        banks.pop("guard")
    elif fault == "extra_bank":
        banks["other"] = bank
    elif fault == "no_wave":
        bank["manifest"].pop(key)
    elif fault == "wrong_manifest":
        bank["manifest"][key]["expected"] = "time"
    elif fault == "proof_order":
        bank["cases"] = dict(reversed(bank["cases"].items()))
    elif fault == "wrong_proof_clip":
        proof_row["clips_sha256"]["subordinate"] = [sha("other")]
    elif fault == "wrong_proof_intent":
        proof_row["request"] = False
    elif fault == "proof_flag":
        proof_row["verified_extra"] = False
    elif fault == "causal_missing":
        proof_row["predicted"] = None
    elif fault == "h90_replacement":
        bank["h90"][key]["clips"][0]["shadow"] = "other"
    elif fault == "ordinary_replacement":
        arm["capture"][ordinary[0]]["clips"][0]["score"] = 0.91
    elif fault == "trace":
        arm["capture"][key]["trace"][6][1] = 0.01
    elif fault == "missing_clip":
        arm["capture"][key]["clips"] = []
    elif fault == "nonce_id":
        arm["capture"][key]["id"] = "other"
    elif fault == "slot_id":
        read["id"] = ordinary[0]
    elif fault == "slot_order":
        arm["reads"] = dict(reversed(arm["reads"].items()))
    elif fault == "read_counter":
        read["clip"] = 1
    elif fault == "read_bool":
        read["clip"] = False
    elif fault == "source_sha":
        arm["reads_sha256"] = sha("wrong")
    elif fault == "reread":
        read["reads"][1]["model_id"] = "different"
    elif fault == "missing_reread":
        read["reads"].pop()
    elif fault == "changed_signal":
        read["shadow"] = "other"
    elif fault == "ordinary_read":
        arm["reads"][ordinary]["reads"][1]["text"] = "other"
    elif fault == "decoding_score":
        arm["reads"][ordinary]["reads"][0]["avg_logprob"] = -0.2
    elif fault == "reread_padding":
        read["reread_padding_ms"] = 160
    elif fault == "missing_profile":
        arm["receipts"].pop("turn_on")
    elif fault == "mixed_profile":
        arm["receipts"]["turn_on"] = arm["receipts"]["turn_off"]
    elif fault == "wrong_concurrency":
        row["concurrency"] = 1
    elif fault == "missing_peak":
        row.pop("max_in_flight")
    elif fault == "counter":
        row["reads_used"] = True
    elif fault == "receipt_key":
        arm["receipts"]["silent"].pop(extra)
    elif fault == "duplicate_receipt":
        arm["receipts"]["silent"][key, 1] = row
    elif fault == "bad_tail":
        row["command_tail"] = "continued"
    elif fault == "receipt_id":
        row["id"] = ordinary[0]
    elif fault == "altered_hash":
        row["input_sha256"][0] = True
    elif fault == "false_confirmation":
        row["confirmed"] = True
    elif fault == "fake_plan":
        decision(bank, "off")["receipts"][0]["effects"][0]["entity_id"] = "other"
    elif fault == "illegal_gate":
        row["multi_rate_gate"] = "bypass"
    elif fault == "infinite":
        read["reads"][0]["avg_logprob"] = float("nan")
    elif fault == "wrong_population":
        # A genuine but different proof grid is not the preregistered one.
        arm["capture"][key] = event(bank["manifest"][key], "unpublished", "subordinate")
        streams = {k: bank[k]["capture"] for k in inputs.ARMS} | {"h90": bank["h90"]}
        bank["cases"][key] = proof.compare(key, bank["manifest"][key], streams, True)
    with pytest.raises(exp.Invalid):
        ba.report(banks)


def test_changed_clip_with_fresh_case_signature_still_fails_native_rules(banks):
    bank = banks["tune"]
    key = slot(bank)[0]
    entry = bank["subordinate"]["capture"][key]
    entry["clips"][0]["solo"] = False
    streams = {k: bank[k]["capture"] for k in inputs.ARMS} | {"h90": bank["h90"]}
    bank["cases"][key] = proof.compare(key, bank["manifest"][key], streams, True)
    assert "unverified_extra" in bank["cases"][key]["issues"]
    with pytest.raises(exp.Invalid, match="unproved_publication"):
        ba.report(banks)


def test_history_only_without_post_is_never_a_clean_control(banks):
    row = decision(banks["guard"], "none")
    row.update(receipts=marker("on")["receipts"], tail_checked=True)
    result = ba.report(banks)
    controls = result["by_bank"]["guard"]["silent"]["new"]["control"]
    assert controls["totals"]["posts"] == 0 and controls["totals"]["effects"] == 1
    assert {"new_control_interaction", "uncredited_attempt"} <= set(blocked(result))


def test_attempt_without_history_is_not_a_recorded_effect(banks):
    row = decision(banks["holdout"], "off")
    row.update(receipts=[], confirmed=False)
    result = ba.report(banks)
    action = result["by_bank"]["holdout"]["silent"]["new"]["action"]
    flags = action["flags_waves"]
    assert (
        flags["post"]
        == flags["attempted"]
        == flags["post_without_recorded_effect"]
        == 1
    )
    assert "effect" not in flags and "confirmed_effect" not in flags
    assert (
        flags["admitted_without_effect"] == 1
        and "admitted_without_attempt" not in flags
    )
    assert "uncredited_attempt" in blocked(result, "closed_only")


def test_timeout_is_not_proven_silence_or_audible_output(banks):
    row = decision(banks["guard"], "none")
    row.update(admitted=True, playback="timeout", multi_rate_gate="matched")
    result = ba.report(banks)
    flags = result["by_bank"]["guard"]["silent"]["new"]["control"]["flags_waves"]
    assert (
        flags["playback_timeout"] == flags["admitted_without_audible_completion"] == 1
    )
    assert "audible" not in flags and "silent_admission" not in flags


@pytest.mark.parametrize("arms", [("current",), ("subordinate",), inputs.ARMS])
def test_missing_gate_blocks_ordinary_even_when_not_applicable(banks, arms):
    bank = banks["tune"]
    key = slot(bank, "on", "ordinary")
    for arm in arms:
        assert bank[arm]["reads"][key]["kind"] == 1
        row = decision(bank, "on", "ordinary", arm)
        assert row.pop("multi_rate_gate") is None
    report = ba.report(banks)
    for variant in ba.SCENARIOS:
        assert "gate_missing_field" in blocked(report, variant)
        assert "admission_without_gate" not in blocked(report, variant)
        assert not report["criteria"][variant]["passes"]
        assert not blocked(report, variant, "turn_on")
    profile = report["by_bank"]["tune"]["silent"]
    if len(arms) == 2:
        # Both decisions match. The gate-key requirement is independent.
        assert not profile["preservation"]["drift_ids"]
    assert profile["current"]["all"]["by_clip"]["gate"] == {
        "missing_field" if "current" in arms else "null": 1
    }


def test_rejected_secondary_without_gate_still_blocks_both_scenarios(banks):
    row = decision(banks["guard"], "none")
    assert not row["admitted"] and row.pop("multi_rate_gate") == "tokens_disagree"
    result = ba.report(banks)
    for variant in ba.SCENARIOS:
        assert "gate_missing_field" in blocked(result, variant)
    extra = result["by_bank"]["guard"]["silent"]["excluded"]["control"]
    assert extra["by_clip"]["gate"] == {"missing_field": 1}
    assert extra["totals"]["reads"] == 2


def test_v1_criteria_and_verified_input_counts(banks):
    result = ba.report(banks)
    criteria = result["criteria"]
    assert set(criteria) == {"all_new", "closed_only", "zero_new_control_exposure"}
    assert type(criteria["zero_new_control_exposure"]) is bool
    for variant in ba.SCENARIOS:
        group = criteria[variant]
        assert (
            type(group["passes"]) is bool
            and group["profiles"].keys() == ba.PROFILES.keys()
        )
        for profile, entry in group["profiles"].items():
            assert type(entry["passes"]) is bool and type(entry["blockers"]) is list
            assert entry["passes"] is (not entry["blockers"])
            proof_counts = result["pooled"][profile]["preservation"]
            assert proof_counts["same_inputs"] == sum(
                len(b["current"]["reads"]) for b in banks.values()
            )
    with pytest.raises(exp.Invalid, match="wrong_ordinary_pairs"):
        ba._profile(result["rows"]["tune"], "silent", {("other", 0)})


def test_requests_and_paired_deltas_cannot_count_a_control(banks):
    # Guard against a future control success criterion being mistaken for a
    # recovered request, including in the gain that would unlock a scenario.
    rows = ba.report(banks)["rows"]["tune"]
    row = next(r for r in rows if r["cohort"] == "control" and r["origin"] == "new")
    row["profiles"]["silent"]["subordinate"]["correct"] = True
    result = ba._scenario(rows, "silent", "all_new")
    assert (
        result["requests"]["hits"]
        == result["actions"]["hits"] + result["queries"]["hits"]
        == 4
    )
    assert (
        result["requests"]["n"] == result["actions"]["n"] + result["queries"]["n"] == 5
    )
    assert result["attributed_gains"] == 3 and row["id"] not in result["gained_ids"]
    row["profiles"]["silent"]["subordinate"]["correct"] = False
    row["profiles"]["silent"]["current"]["correct"] = True
    assert not ba._scenario(rows, "silent", "all_new")["lost_ids"]


@pytest.mark.parametrize("change", ["remove_ordinary", "extra_clip"])
def test_no_partial_wave_attribution_with_recomputed_cases(banks, change):
    bank = banks["guard"]
    label = "ordinary" if change == "remove_ordinary" else "new"
    key = slot(bank, "none", label)[0]
    event = bank["subordinate"]["capture"][key]
    if change == "remove_ordinary":
        event["clips"].clear()
        issue = "ordinary_clips_changed"
    else:
        event["clips"].append(deepcopy(event["clips"][0]))
        event.update(detected=2, selected=2)
        issue = "multiple_publications"
    streams = {k: bank[k]["capture"] for k in inputs.ARMS} | {"h90": bank["h90"]}
    bank["cases"][key] = proof.compare(
        key, bank["manifest"][key], streams, label == "new"
    )
    assert issue in bank["cases"][key]["issues"]
    with pytest.raises(exp.Invalid, match="unproved_publication"):
        ba.report(banks)


@pytest.mark.parametrize("status", ["unconfirmed", "cancelled", "timeout"])
def test_playback_uncertainty_blocks_without_claiming_audible_reply(banks, status):
    row = decision(banks["guard"], "none")
    assert not row["admitted"] and not row["reply"]
    row["playback"] = status
    result = ba.report(banks)
    extra = result["by_bank"]["guard"]["silent"]["new"]["control"]
    flags = extra["flags_waves"]
    assert extra["by_clip"]["playback"] == {status: 1}
    assert flags["control_interaction"] == 1
    assert not {"audible", "reply", "silent_rejection_after_read"}.intersection(flags)
    assert "new_control_interaction" in blocked(result)


@pytest.mark.parametrize("field", ["playback", "command_tail"])
def test_free_text_cannot_escape_through_state_fields(banks, field):
    decision(banks["guard"], "none")[field] = "unexpected private string"
    with pytest.raises(exp.Invalid):
        ba.report(banks)

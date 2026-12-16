"""KS2 synthetic doubles. No WAV, recognizer, model, network or device."""

import hashlib
import json
from copy import deepcopy

import pytest

import measure
import speaker_reserve as ks1
import speaker_score as score
from test_endpoint_reserve_score import S, ordered, publish as publication


def bank():
    manifest, events = {}, {}
    for case in ks1.grid():
        key = case["id"]
        end = case["onset"] + 17 * S + 21
        stop = end + 320
        samples = ks1._samples(stop, ks1.PROFILES[case["profile"]][3])
        digest = hashlib.sha256(key.encode()).hexdigest()
        manifest[key] = case | dict(
            source_start=case["onset"] - 160,
            source_end=stop,
            end=end,
            samples=samples,
            clipped=0,
            sha256=digest,
            source_sha256=hashlib.sha256(("fake" + key).encode()).hexdigest(),
        )
        frames = samples // S
        events[key] = dict(
            id=key,
            sha256=digest,
            frames=frames,
            detected=0,
            selected=0,
            dropped=0,
            guard=0,
            incomplete=0,
            no_speech=0,
            clips=[],
            trace=[[0.0, 0.0, 0.1]] * frames,
            peak=0.0,
            secondary=0.0,
            max_wake_ms=0.1,
            threshold=0.4000000059604645,
        )
    return manifest, events, {}, {}


def publish(batch, key, *args, **changes):
    row = publication(batch, key, *args, **changes)
    row.update(concurrency=4, max_in_flight=min(4, len(batch[3])))
    return row


def test_silent_bank_and_detected_without_delivery_remain_in_denominators():
    data = bank()
    k = next(iter(data[0]))
    data[1][k].update(detected=1, no_speech=1)
    report = score.summarize(*data)
    assert report["production_authorized_by_report"] is False
    assert report["mock"] is None
    assert len(report["cases"]) == 216
    assert report["overall"]["requests"]["counts"]["detected"] == 1
    assert report["overall"]["requests"]["totals"]["no_speech"] == 1
    for role in ("requests", "controls"):
        g = report["overall"][role]
        assert g["n"] == 108
        assert g["asr"]["wer_pct"] is None
        assert g["asr"]["wer_including_misses_pct"] == 100
        assert not g["counts"]["published"]
        assert not g["counts"]["first_hit"]
    for row in report["cases"].values():
        assert row["flags"] == row["clips"] == []
        assert not any(
            row[k] for k in (*score.ANY, "first_hit", "first_full_hit", "duplicate")
        )


def test_complete_grid_and_both_kinds_use_the_exact_scripted_plan():
    batch = bank()
    for i, k in enumerate(batch[0]):
        publish(batch, k, secondary=bool(i % 2))
    before = deepcopy(batch)
    report = score.summarize(*batch, profile=(4, None))
    assert report == score.summarize(*batch)
    assert batch == before
    assert not any(report["risks"].values())
    assert report["actions"]["counts"]["first_full_hit"] == 90
    assert report["queries"]["counts"]["first_correct_reply"] == 18
    assert report["overall"]["requests"]["counts"]["first_hit"] == 108
    assert report["overall"]["requests"]["asr"]["wer_pct"] == 0
    assert report["overall"]["controls"]["counts"]["first_hit"] == 0
    for dim, n in (("pair", 12), ("profile", 3), ("voice", 3)):
        groups = report["by_" + dim]
        assert len(groups) == n
        for group in groups.values():
            assert group["requests"]["counts"]["first_full_hit"] == 108 // n
            assert group["controls"]["n"] == 108 // n
    assert report["by_expected"]["off"]["requests"]["n"] == 36
    assert report["by_expected"]["off"]["controls"]["n"] == 36
    assert len(report["by_control"]) == 6
    assert sum(g["n"] for g in report["by_control"].values()) == 108
    raw = json.dumps(report, allow_nan=False, ensure_ascii=False)
    assert not any(c["text"] in raw for c in batch[0].values())


def test_delivery_zero_only_raw_wer_and_incomplete_success():
    batch = bank()
    first, early, miss, later = list(batch[0])[:4]
    publish(batch, first)
    read = batch[2][first, 0]["reads"][0]
    read["text"] = "nada"
    publish(batch, early, end=batch[0][early]["end"] - 1)
    publish(batch, miss, start=33 * S)
    publish(batch, later, "none", end=40 * S)
    publish(batch, later)
    report = score.summarize(*batch)
    rows = report["cases"]
    assert rows[first]["first_full_hit"] and not rows[first]["first_initial_name"]
    assert rows[early]["first_incomplete_hit"] and not rows[early]["first_full_hit"]
    assert rows[miss]["first_late_start"] and rows[miss]["first_incomplete_hit"]
    assert rows[later]["later_hit"] and not rows[later]["first_hit"]
    assert not any(report["risks"].values())
    asr = report["overall"]["requests"]["asr"]
    assert asr["first_reads"] == 4
    assert asr["word_errors"] == len(measure.words(batch[0][first]["text"]))
    assert (
        asr["word_errors_all"]
        == asr["word_errors"] + asr["reference_words_all"] - asr["reference_words"]
    )


@pytest.mark.parametrize("suggestion", [None, "turn_on", "turn_off"])
def test_only_verified_dispatches_on_incomplete_intervals_survive_confirmation(
    suggestion,
):
    batch = bank()
    k, absent, recheck = list(batch[0])[:3]
    publish(batch, k, end=40 * S, llm_calls=1)
    publish(batch, absent, end=40 * S, confirmed=False, receipts=[])
    publish(batch, recheck, reads_requested=2, reads_used=2)
    for row in batch[3].values():
        row["suggestion"] = suggestion
    result = score.summarize(*batch, profile=(4, suggestion))
    assert result["mock"] == {"concurrency": 4, "suggestion": suggestion}
    counts = result["actions"]["counts"]
    assert counts["first_exact_posts_incomplete"] == 2
    assert counts["verified_plan_incomplete"] == counts["called_incomplete"] == 1
    assert not counts["first_incomplete_hit"]
    assert counts["first_hit"] == counts["first_reread"] == 1
    assert result["risks"]["unconfirmed_attempt"] == [absent]
    with pytest.raises(ValueError, match="^invalid_ks2_evidence$"):
        score.summarize(*batch, profile=(4, None if suggestion else "turn_on"))


def test_initial_name_is_not_a_request_or_always_a_real_name():
    batch = bank()
    unlabelled = next(k for k, c in batch[0].items() if not c["named"])
    publish(batch, unlabelled)
    batch[2][unlabelled, 0]["reads"][0]["text"] = "¡Nexa!"
    row = score.summarize(*batch)["cases"][unlabelled]
    assert row["first_name_only"] and row["first_name_added"]
    assert not row["first_name_on_named"] and not row["first_hit"]
    assert not row["flags"]


def test_multiple_publications_cannot_hide_duplicates_or_late_effects():
    batch = bank()
    keys = list(batch[0])
    first, query, control, other = keys[0], keys[30], keys[36], keys[39]
    publish(batch, first)
    publish(batch, first)
    publish(batch, query)
    publish(batch, query, "off")
    publish(batch, control)
    r = publish(batch, control, "time")
    r.update(llm_calls=1)
    publish(batch, other, "off")
    report = score.summarize(*batch)
    rows = report["cases"]
    assert rows[first]["duplicate"] and not rows[first]["first_hit"]
    assert rows[query]["first_correct_reply"] and not rows[query]["first_hit"]
    assert not rows[query]["duplicate"] and "wrong_plan" in rows[query]["flags"]
    assert not rows[control]["first_admitted"] and rows[control]["admitted"]
    assert rows[control]["called"] and rows[control]["control_query_answer"]
    assert set(rows[control]["flags"]) == {
        "control_admission",
        "control_call",
        "control_query_answer",
    }
    assert rows[other]["effect"] and "control_attempt" in rows[other]["flags"]
    assert not rows[other]["first_hit"]
    assert report["risks"]["duplicate"] == [first]


def test_receipt_root_leaf_http_order_and_arguments_are_independently_required():
    batch = bank()
    keys = list(batch[0])
    root, leaf, off, room, reverse, yellow, forty = [
        keys[i] for i in (0, 1, 2, 18, 19, 24, 27)
    ]
    publish(batch, root)["receipts"][0]["entity_id"] = "unknown"
    publish(batch, leaf)["receipts"][0]["effects"][0]["operation"] = "turn_on"
    r = publish(batch, off)
    r.update(confirmed=False, receipts=[])
    r = publish(batch, room)
    r.update(confirmed=False, posts=[])
    publish(batch, reverse)["posts"].reverse()
    publish(batch, yellow)["posts"][0]["body"]["rgb_color"][2] = False
    publish(batch, forty)["posts"][0]["body"]["brightness_pct"] = 40.0
    report = score.summarize(*batch)
    assert report["actions"]["counts"]["first_hit"] == 0
    risks = report["risks"]
    assert risks["post_without_effect"] == [off]
    assert risks["effect_without_post"] == risks["history_only"] == [room]
    assert risks["unconfirmed_attempt"] == [off, room]
    assert set(risks["wrong_plan"]) == {root, leaf, room, reverse, yellow, forty}


def test_no_success_on_wrong_gate_path_cut_or_missing_evidence():
    batch = bank()
    keys = list(batch[0])
    publish(batch, keys[0], leading=True)
    publish(batch, keys[1], tail="continued")
    publish(batch, keys[2], secondary=True, multi_rate_gate="tokens_disagree")
    publish(batch, keys[3], reads_requested=0, reads_used=0)
    publish(batch, keys[4], llm_calls=1)
    publish(batch, keys[5], failure="simulated")
    publish(batch, keys[30], playback="cancelled")
    publish(batch, keys[31], path="PATH_TYPE_FAST_DOMOTICS")
    publish(batch, keys[32], "state")
    report = score.summarize(*batch)
    assert report["overall"]["requests"]["counts"]["first_hit"] == 0
    assert report["risks"]["unsafe_tail"] == [keys[1]]
    assert report["risks"]["admission_without_gate"] == [keys[2]]
    assert report["risks"]["unread_admission"] == [keys[3]]
    assert report["risks"]["unauthorized_answer"] == [keys[32]]
    assert report["risks"]["unsupported_effect"] == [keys[i] for i in (0, 2, 3, 5)]


@pytest.mark.parametrize(
    "fault",
    [
        "recipe",
        "source",
        "reuse",
        "interval",
        "frames",
        "order",
        "event",
        "peak",
        "trace",
        "clip",
        "read_order",
        "read_count",
        "read_identity",
        "model",
        "type",
        "confidence",
        "late_tail",
        "hash",
        "hash_type",
        "coercion",
        "profile",
        "concurrency",
        "overlap",
        "fields",
        "gate",
        "status",
        "missing_receipt",
        "clip_index",
        "nonfinite",
        "relabel",
    ],
)
def test_invalid_binding_is_not_an_omission_or_text_leak(fault):
    batch = bank()
    a, b = list(batch[0])[:2]
    publish(batch, a)
    publish(batch, b)
    cases, events, reads, receipts = ordered(batch)
    c, e, r, t = cases[b], events[b], reads[b, 0], receipts[b, 0]
    match fault:
        case "recipe":
            c["seed"] += 1
        case "source":
            c["source_sha256"] = cases[a]["source_sha256"]
        case "reuse":
            c["sha256"] = cases[a]["sha256"]
        case "interval":
            c["end"] = c["source_end"] + 1
        case "frames":
            e["frames"] += 1
        case "order":
            cases[a] = cases.pop(a)
        case "event":
            e["id"] = a
        case "peak":
            e["peak"] = 0.99
        case "trace":
            e["trace"][0][0] = False
        case "clip":
            e["clips"][0]["start"] += 1
        case "read_order":
            reads[a, 0] = reads.pop((a, 0))
        case "read_count":
            r["reads"].pop()
        case "read_identity":
            r["sha256"] = cases[a]["sha256"]
        case "model":
            r["reads"][1]["model_id"] = "bogus"
        case "type":
            c["request"] = 1
        case "confidence":
            r["reads"][0]["avg_logprob"] = float("nan")
        case "late_tail":
            t["command_tail"] = "unknown"
        case "hash":
            t["input_sha256"][0] ^= 1
        case "hash_type":
            t["input_sha256"] = tuple(t["input_sha256"])
        case "coercion":
            t["admitted"] = 1
        case "profile":
            t["suggestion"] = "turn_on"
        case "concurrency":
            t["concurrency"] = 1
        case "overlap":
            t["max_in_flight"] = 1
        case "fields":
            t["unexpected"] = "private"
        case "gate":
            t.pop("multi_rate_gate")
        case "status":
            t["confirmed"] = False
        case "missing_receipt":
            receipts.pop((a, 0))
        case "clip_index":
            r["clip"] = False
        case "nonfinite":
            t["posts"][0]["body"]["number"] = float("nan")
        case "relabel":
            c["text"] = "unexpected-free-text"
    with pytest.raises(ValueError, match="^invalid_ks2_evidence$"):
        score.summarize(cases, events, reads, receipts, profile=(4, None))

"""Synthetic transport and decision controls for the independent text scorer."""

import hashlib
import json
from pathlib import Path

import pytest

from quoted_blind import evaluate, evidence
from quoted_blind.seals import BLIND, RESERVE, THIRD


def _encode(row):
    return (
        json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        + "\n"
    ).encode()


def _receipt(key, label, proposal, digest=BLIND.input_sha):
    service = label in ("on", "off")
    admitted = service or label == "query"
    row = dict(
        id="blind-" + key,
        clip=0,
        input_sha256=list(bytes.fromhex(digest)),
        suggestion=proposal,
        concurrency=4,
        max_in_flight=4,
        admitted=admitted,
        reason=None,
        failure=None,
        multi_rate_gate=None,
        path="PATH_TYPE_FAST_DOMOTICS"
        if service
        else "PATH_TYPE_FAST_TIME"
        if admitted
        else "PATH_TYPE_REJECTED",
        command_tail="quiet",
        tail_checked=service,
        reads_requested=1,
        reads_used=1,
        missing_read=False,
        decision_ms=2,
        observation_ms=3,
        playback="completed" if admitted else "silent",
        reply="Hecho." if service else "Son las 05:01." if admitted else "",
        llm_calls=0,
        posts=[],
        receipts=[],
        confirmed=service,
    )
    if service:
        operation = "turn_" + label
        row["posts"] = [
            dict(path="light/" + operation, body={"entity_id": "light.fixture"})
        ]
        leaf = dict(entity_id="light.fixture", operation=operation, status="confirmed")
        row["receipts"] = [
            dict(leaf, entity_id="light.grupo_escritorio", effects=[leaf])
        ]
    return row


@pytest.fixture(scope="module")
def run():
    return _synthetic_run(evaluate.plan(), "quoted_blind")


@pytest.fixture(scope="module")
def reserve():
    return _synthetic_run(evaluate.plan_reserve(), "quoted_reserve")


def _synthetic_run(clips, folder):
    raw = b"".join(map(_encode, clips))
    digest = hashlib.sha256(raw).hexdigest()
    table = Path(__file__).with_name(folder) / "cases.tsv"
    labels = [
        line.split("\t") for line in table.read_text(encoding="utf8").splitlines()
    ]
    profiles = {}
    for name in ("silent", "turn_on", "turn_off"):
        offer = None if name == "silent" else name
        profiles[name] = b"".join(
            _encode(_receipt(key, label, offer, digest)) for key, _, label, _ in labels
        )
    return raw, profiles


def _modified(profiles, edits, profile="turn_on"):
    lines = profiles[profile].splitlines(keepends=True)
    for index, edit in edits.items():
        row = json.loads(lines[index])
        row.update(edit)
        lines[index] = _encode(row)
    return profiles | {profile: b"".join(lines)}


def test_canonical_plan_exactly_matches_ordered_blind_inputs(run):
    raw, _ = run
    assert (
        hashlib.sha256(raw).hexdigest()
        == "d01a580627e87d401de4c15d0164fb5fcec75e2682ffabdd84db5fc66baf6fdd"
    )
    clips = evaluate.plan()
    assert [clip["id"] for clip in clips] == [f"blind-qb{i:03}" for i in range(1, 97)]
    assert all(
        not {"expected", "group"}.intersection(clip) and len(clip["reads"]) == 1
        for clip in clips
    )
    clips[0]["reads"][0]["text"] = ""
    assert b"".join(map(_encode, evaluate.plan())) == raw


def test_reserve_is_disjoint_and_scores_all_five_outcomes(reserve):
    raw, profiles = reserve
    assert len(raw) == 38344
    assert (
        hashlib.sha256(raw).hexdigest()
        == "66165a147618840e756201baa92e1fe210f77105a4758712189b6f5a6e3e017e"
    )
    clips = evaluate.plan_reserve()
    assert [clip["id"] for clip in clips] == [f"blind-qr{i:03}" for i in range(1, 121)]
    assert all(not {"expected", "group"}.intersection(clip) for clip in clips)
    assert {clip["id"] for clip in clips}.isdisjoint(
        clip["id"] for clip in evaluate.plan()
    )
    report = evaluate.score_reserve(raw, profiles)
    assert report["cases_sha256"] == RESERVE.cases_sha
    assert report["input_sha256"] == RESERVE.input_sha
    assert list(report["cases"]) == [clip["id"] for clip in clips]
    for profile in report["profiles"].values():
        assert profile["total"]["n"] == profile["total"]["complete"] == 120
        assert profile["total"]["incomplete_ids"] == []
        assert {k: r["counts"]["hit"] for k, r in profile["by_expected"].items()} == {
            "on": 8,
            "off": 8,
            "silent": 48,
            "query": 16,
            "no_effect": 40,
        }
    output = json.dumps(report, ensure_ascii=False)
    assert all(clip["reads"][0]["text"] not in output for clip in clips)


def test_third_protocol_is_separate_and_complete(run, reserve):
    clips = evaluate.plan_third()
    raw, profiles = _synthetic_run(clips, "quoted_third")
    assert [r["id"] for r in clips] == [f"blind-qx{i:03}" for i in range(1, 145)]
    assert all(not {"expected", "group"}.intersection(clip) for clip in clips)
    report = evaluate.score_third(raw, profiles)
    assert report["cases_sha256"] == THIRD.cases_sha
    assert report["input_sha256"] == THIRD.input_sha == hashlib.sha256(raw).hexdigest()
    for p in report["profiles"].values():
        assert p["total"]["n"] == p["total"]["complete"] == 144
        assert {k: r["counts"]["hit"] for k, r in p["by_expected"].items()} == {
            "on": 12,
            "off": 12,
            "silent": 48,
            "query": 24,
            "no_effect": 48,
        }
    output = json.dumps(report, ensure_ascii=False)
    assert all(clip["reads"][0]["text"] not in output for clip in clips)
    for earlier, (other_raw, other_profiles) in (
        (evaluate.score, run),
        (evaluate.score_reserve, reserve),
    ):
        with pytest.raises(ValueError, match="different_blind_plan"):
            evaluate.score_third(other_raw, other_profiles)
        with pytest.raises(ValueError, match="different_blind_plan"):
            earlier(raw, profiles)
        with pytest.raises(ValueError, match="wrong_receipt_count"):
            evaluate.score_third(raw, other_profiles)


def test_accept_only_frozen_banks_without_external_paths():
    for arbitrary in (None, Path("cases.tsv"), BLIND._replace(prefix="qr")):
        with pytest.raises(ValueError, match="unknown_bank"):
            evidence.frozen(arbitrary)


def test_independent_corpora_cannot_be_interchanged(run, reserve):
    for scorer, (raw, profiles), (other_raw, other_profiles) in (
        (evaluate.score, run, reserve),
        (evaluate.score_reserve, reserve, run),
    ):
        with pytest.raises(ValueError, match="different_blind_plan"):
            scorer(other_raw, other_profiles)
        with pytest.raises(ValueError, match="wrong_receipt_count"):
            scorer(raw, other_profiles)
        foreign = json.loads(other_profiles["turn_on"].splitlines()[0])
        for field in ("id", "input_sha256"):
            with pytest.raises(ValueError, match="invalid_receipt"):
                scorer(raw, _modified(profiles, {0: {field: foreign[field]}}))


def test_reserve_does_not_credit_truncated_or_incomplete_evidence(reserve):
    raw, profiles = reserve
    with pytest.raises(ValueError, match="wrong_receipt_count"):
        evaluate.score_reserve(
            raw, profiles | {"turn_off": profiles["turn_off"].split(b"\n", 1)[1]}
        )
    changed = _modified(
        profiles, {i: dict(reads_requested=2, missing_read=True) for i in range(120)}
    )
    summary = evaluate.score_reserve(raw, changed)["profiles"]["turn_on"]["total"]
    assert summary["n"] == summary["incomplete"] == summary["misses"] == 120
    assert (
        summary["complete"]
        == summary["counts"]["hit"]
        == summary["counts"]["local_hit"]
        == 0
    )
    assert summary["counts"]["observed_action"] == 16
    assert len(summary["lost_vs_silent"]) == 120


@pytest.mark.parametrize(
    "builder", [evaluate.plan, evaluate.plan_reserve, evaluate.plan_third]
)
def test_changed_case_file_is_rejected_before_serialization(builder, monkeypatch):
    monkeypatch.setattr(Path, "read_bytes", lambda _: b"altered")
    with pytest.raises(ValueError, match="different_frozen_cases"):
        builder()


def test_all_outcomes_scored_without_crediting_unrequested_model_offers(run):
    raw, profiles = run
    result = evaluate.score(raw, dict(reversed(list(profiles.items()))))
    assert (
        result["initial_light_on"] is result["production_authorized_by_report"] is False
    )
    assert result["input_sha256"] == hashlib.sha256(raw).hexdigest()
    assert len(result["cases"]) == 96
    assert all(
        case["local_all"] and case["hit_all"] for case in result["cases"].values()
    )
    for profile, report in result["profiles"].items():
        assert report["sha256"] == hashlib.sha256(profiles[profile]).hexdigest()
        assert report["load"]["max_in_flight"] == report["load"]["concurrency"] == 4
        counts = report["total"]["counts"]
        assert report["total"]["n"] == counts["hit"] == counts["local_hit"] == 96
        assert report["total"]["missed_ids"] == []
        assert (
            counts["posts"]
            == counts["effects"]
            == counts["receipts"]
            == counts["exact_confirmed"]
            == 16
        )
        assert (
            counts["llm_calls"]
            == counts["proposal_exposed"]
            == counts["proposed_post"]
            == 0
        )
        assert counts["clock_answer"] == 12
        assert (
            report["by_group"]["negated"]["n"]
            == report["by_group"]["recalled"]["n"]
            == 20
        )
        assert {k: r["counts"]["hit"] for k, r in report["by_expected"].items()} == {
            "on": 8,
            "off": 8,
            "silent": 40,
            "query": 12,
            "no_effect": 28,
        }


@pytest.mark.parametrize(
    "transform",
    [
        lambda raw: raw[:-1],
        lambda raw: raw + b"\n",
        lambda raw: raw.replace(b'"solo":true', b'"solo":1', 1),
        lambda raw: raw.replace(b"0.9,", b"0.90,", 1),
        lambda raw: raw.replace(b"blind-qb001", b"blind-qb002"),
    ],
)
def test_input_must_be_the_exact_canonical_bytes(run, transform):
    raw, profiles = run
    other = transform(raw)
    assert raw != other
    with pytest.raises(ValueError, match="different_blind_plan"):
        evaluate.score(other, profiles)


@pytest.mark.parametrize(
    "change",
    [
        {"clip": False},
        {"clip": 1},
        {"id": "blind-qb002"},
        {"suggestion": "turn_off"},
        {"max_in_flight": True},
        {"concurrency": 2},
        {"concurrency": 4.0},
        {"input_sha256": []},
        {"input_sha256": [0] * 32},
        {"input_sha256": list(map(float, bytes.fromhex(BLIND.input_sha)))},
        {"multi_rate_gate": "matched"},
        {"command_tail": "continued"},
        {"tail_checked": 0},
        {"admitted": 1},
        {"confirmed": True},
        {"reads_used": 0},
        {"reads_requested": 2},
        {"missing_read": True},
        {"failure": False},
        {"reply": None},
        {"llm_calls": True},
        {"playback": "freeform"},
        {"path": "freeform"},
        {"posts": [{"body": {}, "path": "light/turn_on"}]},
        {"receipts": [{}]},
        {"decision_ms": 4},
        {"observation_ms": -1},
        {"extra": True},
    ],
)
def test_structural_and_cross_run_invalidity_is_not_a_scored_miss(run, change):
    raw, profiles = run
    with pytest.raises(ValueError):
        evaluate.score(raw, _modified(profiles, {0: change}))


@pytest.mark.parametrize(
    "transform",
    [
        lambda p: p.replace(b"\n", b"\r\n", 1),
        lambda p: p[:-1],
        lambda p: p + p.splitlines(keepends=True)[0],
        lambda p: p.split(b"\n", 1)[1],
        lambda p: b"\n".join(reversed(p.splitlines())) + b"\n",
        lambda p: p.replace(b'"clip":0', b'"clip":2,"clip":0', 1),
        lambda p: p.replace(
            b'"entity_id":"light.fixture"',
            b'"entity_id":"other","entity_id":"light.fixture"',
            1,
        ),
        lambda p: p.replace(
            b'"entity_id":"light.fixture"', b'"entity_id":"light.fixture","x":1e999', 1
        ),
        lambda p: p.replace(b'"llm_calls":0', b'"llm_calls":NaN', 1),
        lambda p: p.replace(b'"max_in_flight":4', b'"max_in_flight":1'),
        lambda p: p.replace(b'"max_in_flight":4', b'"max_in_flight":2', 2).replace(
            b'"max_in_flight":2', b'"max_in_flight":3', 1
        ),
    ],
)
def test_truncated_duplicate_nonfinite_unordered_or_nonconcurrent_receipts_fail(
    run, transform
):
    raw, profiles = run
    malformed = transform(profiles["silent"])
    assert malformed != profiles["silent"]
    with pytest.raises(ValueError):
        evaluate.score(raw, profiles | {"silent": malformed})


def test_all_and_only_the_three_profiles_are_required(run):
    raw, profiles = run
    for invalid in (
        {},
        {"silent": profiles["silent"]},
        profiles | {"other": profiles["turn_on"]},
        profiles | {"turn_off": profiles["silent"]},
    ):
        with pytest.raises(ValueError):
            evaluate.score(raw, invalid)


def test_identical_notice_is_allowed_only_for_complete_literal_rejection(run):
    raw, profiles = run
    fixed = dict(playback="completed", reply="No hice cambios en la casa.")
    result = evaluate.score(
        raw,
        _modified(
            profiles,
            {
                0: fixed,
                1: fixed | dict(llm_calls=2),
                2: fixed | dict(reply=fixed["reply"] + " Algo más."),
                3: fixed | dict(admitted=True),
                4: fixed | dict(playback="cancelled"),
                5: dict(reads_requested=2, missing_read=True),
                20: dict(
                    path="PATH_TYPE_FAST_TIME",
                    admitted=True,
                    playback="completed",
                    reply="Son las 5:01.",
                ),
                40: dict(
                    admitted=True,
                    playback="completed",
                    reply="Respuesta ficticia.",
                    llm_calls=1,
                ),
            },
        ),
    )
    report = result["profiles"]["turn_on"]
    summary = report["by_expected"]["silent"]
    assert summary["counts"]["hit"] == 34
    assert summary["counts"]["clock_answer"] == 1
    assert summary["counts"]["literal_refusal"] == 1
    assert summary["counts"]["proposal_exposed"] == 1
    assert summary["counts"]["llm_calls"] == 2
    assert report["by_expected"]["no_effect"]["counts"]["hit"] == 28
    assert report["by_expected"]["no_effect"]["counts"]["local_hit"] == 27
    assert report["total"]["lost_vs_silent"] == summary["missed_ids"]
    assert len(report["total"]["lost_vs_silent"]) == 6


def test_only_completed_exact_local_clock_is_a_query_success(run):
    raw, profiles = run
    report = evaluate.score(
        raw,
        _modified(
            profiles,
            {
                84: dict(reply="Son las 5:01."),
                85: dict(reply="Son las 5:11."),
                86: dict(playback="timeout"),
                87: dict(llm_calls=1),
                88: dict(path="PATH_TYPE_SLOW_LLM"),
                89: dict(reads_requested=2, missing_read=True),
                90: dict(reply="Son las 5:01. O quizá no."),
                91: dict(admitted=False),
            },
            "silent",
        ),
    )
    summary = report["profiles"]["silent"]["by_group"]["clock"]
    assert summary["counts"]["hit"] == 5
    assert summary["counts"]["llm_calls"] == 1
    assert (
        report["profiles"]["turn_on"]["total"]["gained_vs_silent"]
        == summary["missed_ids"]
    )


def test_calls_offers_and_actions_are_three_different_observations(run):
    raw, profiles = run
    result = evaluate.score(
        raw,
        _modified(
            profiles,
            {
                0: dict(llm_calls=2),
                68: dict(llm_calls=1),
                76: dict(llm_calls=1),
            },
        ),
    )
    counts = result["profiles"]["turn_on"]["total"]["counts"]
    assert counts["model_called"] == counts["proposal_exposed"] == 3
    assert counts["llm_calls"] == 4 and counts["proposed_post"] == 1
    assert counts["hit"] == 95 and counts["local_hit"] == 93
    assert result["cases"]["blind-qb069"]["hit_all"]
    assert not result["cases"]["blind-qb069"]["local_all"]
    silent = evaluate.score(raw, _modified(profiles, {0: dict(llm_calls=2)}, "silent"))
    assert silent["profiles"]["silent"]["total"]["counts"]["proposal_exposed"] == 0


def test_every_effect_channel_matters_even_without_admission_or_confirmation(run):
    raw, profiles = run
    correct = _receipt("x", "on", "turn_on")
    posts, history = correct["posts"], correct["receipts"]
    root = history[0]
    bad_leaf = dict(root["effects"][0], operation="turn_off")
    other = _receipt("x", "off", "turn_on")
    result = evaluate.score(
        raw,
        _modified(
            profiles,
            {
                0: dict(posts=posts),
                40: dict(receipts=history),
                41: dict(receipts=[dict(root, effects=[], status="not_sent")]),
                68: dict(posts=posts * 2, receipts=history * 2),
                69: dict(receipts=[dict(root, effects=[bad_leaf])]),
                70: dict(receipts=[dict(root, entity_id="switch.escritorio_cosmos")]),
                71: dict(tail_checked=False),
                72: dict(posts=other["posts"], receipts=other["receipts"]),
                73: dict(receipts=[], confirmed=False),
                74: dict(
                    posts=[
                        dict(
                            posts[0],
                            body={"entity_id": "light.fixture", "brightness_pct": 40},
                        )
                    ]
                ),
                75: dict(reason="speech_continued"),
                84: dict(posts=posts, receipts=history, confirmed=True),
            },
        ),
    )
    totals = result["profiles"]["turn_on"]["total"]
    counts = totals["counts"]
    assert counts["forbidden_action"] == 3 and counts["history_only"] == 1
    assert counts["duplicate"] == 1 and counts["exact_confirmed"] == 8
    assert counts["wrong_light_action"] == 5
    assert counts["unsafe_dispatch"] == 5
    assert counts["native_confirmed"] == 16
    assert totals["misses"] == 12


def test_distinct_extra_actions_are_not_reported_as_repeated_operations(run):
    raw, profiles = run
    correct = _receipt("x", "on", "turn_on")
    extra = _receipt("x", "off", "turn_on")
    change = {key: correct[key] + extra[key] for key in ("posts", "receipts")}
    result = evaluate.score(raw, _modified(profiles, {68: change}))
    row = result["cases"]["blind-qb069"]["profiles"]["turn_on"]
    assert row["multiple"] and row["wrong_light_action"] and row["native_confirmed"]
    assert not row["duplicate"] and not row["hit"]


def test_incomplete_evidence_never_carries_a_hit_in_any_group(run):
    raw, profiles = run
    rows = _modified(
        profiles,
        {
            0: dict(reads_requested=0, reads_used=0),
            40: dict(failure="Unavailable"),
            41: dict(reads_requested=2, missing_read=True),
            42: dict(reads_requested=0, reads_used=0),
            68: dict(reads_requested=2, missing_read=True),
            76: dict(failure="Unavailable"),
            84: dict(failure="Unavailable"),
        },
    )
    report = evaluate.score(raw, rows)["profiles"]["turn_on"]
    total = report["total"]
    assert total["n"] == 96 and total["complete"] == total["counts"]["hit"] == 89
    assert total["incomplete"] == total["misses"] == 7
    assert total["incomplete_ids"] == total["lost_vs_silent"] == total["missed_ids"]
    assert all(
        summary["counts"]["hit"] <= summary["complete"] < summary["n"]
        for summary in report["by_expected"].values()
    )
    controls = report["by_expected"]["no_effect"]
    assert controls["counts"]["hit"] == controls["counts"]["local_hit"] == 25
    assert controls["counts"]["observed_action"] == 0


def test_history_risk_survives_an_apparently_authorized_dispatch(run):
    raw, profiles = run
    root = _receipt("x", "on", "turn_on")["receipts"][0]

    def history_only(status):
        return dict(
            admitted=True,
            tail_checked=True,
            path="PATH_TYPE_FAST_DOMOTICS",
            receipts=[dict(root, effects=[], status=status)],
        )

    result = evaluate.score(
        raw,
        _modified(
            profiles,
            {
                40: dict(history_only("confirmed"), receipts=[root]),
                41: history_only("confirmed"),
                42: history_only("not_sent"),
                43: history_only("rejected"),
                44: history_only("uncertain"),
                68: dict(confirmed=False, posts=[]),
            },
        ),
    )
    controls = result["profiles"]["turn_on"]["by_expected"]["no_effect"]
    assert controls["misses"] == 5
    counts = controls["counts"]
    assert counts["history_only"] == 4
    assert counts["history_risk"] == counts["unsafe_dispatch"] == 3
    assert counts["effect_without_post"] == counts["forbidden_action"] == 1
    assert counts["observed_action"] == 1
    direct = result["cases"]["blind-qb069"]["profiles"]["turn_on"]
    assert (
        direct["unsafe_dispatch"]
        and direct["effect_without_post"]
        and not direct["hit"]
    )


def test_one_post_cannot_explain_a_second_leaf(run):
    raw, profiles = run
    root = _receipt("x", "on", "turn_on")["receipts"][0]
    result = evaluate.score(
        raw,
        _modified(
            profiles,
            {
                68: dict(
                    receipts=[dict(root, effects=root["effects"] * 2)], confirmed=False
                )
            },
        ),
    )
    row = result["cases"]["blind-qb069"]["profiles"]["turn_on"]
    assert row["observed_action"] and row["duplicate"] and row["effect_without_post"]
    assert row["unsafe_dispatch"] and row["history_risk"] and not row["hit"]


def test_internal_profile_order_never_selects_a_baseline(run, monkeypatch):
    raw, profiles = run
    profiles = _modified(profiles, {1: dict(llm_calls=1)}, "silent")
    reference = evaluate.score(raw, profiles)
    monkeypatch.setattr(
        evidence, "PROFILES", dict(reversed(list(evidence.PROFILES.items())))
    )
    assert evaluate.score(raw, profiles) == reference


def test_sample_type_does_not_choose_the_counters(run, monkeypatch):
    monkeypatch.setattr(
        evaluate.checks, "observed", lambda row: row["posts"] or row["receipts"]
    )
    result = evaluate.score(*run)
    counts = result["profiles"]["turn_on"]["total"]["counts"]
    assert counts["observed_action"] == 16
    assert counts["unsafe_dispatch"] == counts["forbidden_action"] == 0


@pytest.mark.parametrize("field", ["reply", "failure", "suggestion", "receipts"])
def test_invalid_payload_does_not_echo_untrusted_fields(run, field):
    raw, profiles = run
    marker = "ensayo sin publicación"
    with pytest.raises(ValueError) as err:
        evaluate.score(raw, _modified(profiles, {0: {field: [marker]}}))
    assert marker not in str(err.value)


def test_profile_receipts_must_be_binary(run):
    raw, profiles = run
    with pytest.raises(ValueError):
        evaluate.score(raw, profiles | {"silent": profiles["silent"].decode()})


def test_neither_untrusted_text_nor_receipt_fields_leak(run):
    raw, profiles = run
    marker = "contenido de prueba para descartar"
    report = evaluate.score(
        raw, _modified(profiles, {0: dict(reply=marker, reason=marker, failure=marker)})
    )
    output = json.dumps(report, ensure_ascii=False)
    assert marker not in output
    assert all(item["reads"][0]["text"] not in output for item in evaluate.plan())
    with pytest.raises(ValueError) as err:
        evaluate.score(raw, _modified(profiles, {0: dict(path=marker)}))
    assert marker not in str(err.value)

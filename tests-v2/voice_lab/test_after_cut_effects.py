"""HF31-G. Synthetic files and fabricated observations only, including corrupt pairs."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import after_cut_effects as labscore
from experiment import Invalid
from hybrid_run import encode, sha
from name_cover import native_score as f32
import test_after_cut_score as tiny
from test_live_cache import write

lab = tiny.lab
pair = tiny.pair
N = tiny.N
PIN = "1" * 64
REQUEST = "blind-40-000-0"
CONTROL = "blind-40-012-1"


def clip(key=REQUEST, *, multi=False, parent=False):
    read = dict(
        text="privado_sintetico",
        avg_logprob=-0.2,
        compression_ratio=1.1,
        no_speech_prob=0.01,
    )
    return dict(
        schema="nexa-synthetic-v1",
        id=key,
        clip=1,
        kind=5 if multi else 1,
        start=(32 if multi else 28) * N,
        samples=(20 if multi else 24) * N,
        parent=parent,
        leading_speech_cut=False,
        command_tail="quiet",
        score=f32(0.80 if multi else 0.60),
        solo=True,
        rms=0.03,
        shadow="sombra_sintetica" if multi else "",
        reads=[read, deepcopy(read)],
    )


def result(c, pin=PIN):
    start = 640 + c["start"] // 16
    duration = c["samples"] // 16
    return dict(
        schema="nexa-hf31e-v2",
        id=c["id"],
        clip=1,
        kind=c["kind"],
        start=c["start"],
        samples=c["samples"],
        parent=c["parent"],
        leading_speech_cut=False,
        command_tail="quiet",
        first_reason="preceding_speech_cut",
        turn=True,
        skip=None,
        admitted=False,
        reason="unverified_multi_rate_wake" if c["kind"] == 5 else "unverified_wake",
        path="PATH_TYPE_REJECTED",
        wake_gate=None,
        failure=None,
        multi_rate_gate="insufficient_evidence" if c["kind"] == 5 else None,
        before=dict(light="on", group="on", cosmos="off"),
        after=dict(light="on", group="on", cosmos="off"),
        start_ms=start,
        wake_ms=start + min(duration, 2000),
        delivery_ms=start + duration,
        playback="silent",
        tts_events=0,
        tail_checked=False,
        tail_queries=0,
        reads_requested=1,
        reads_used=1,
        reads_provided=2,
        missing_read=False,
        other_reads=0,
        tts=dict(
            replies=[], frames=0, completed_streams=0, foreign_frames=0, cancel_calls=0
        ),
        confirmed=False,
        changed=False,
        posts=[],
        receipts=[],
        llm_calls=0,
        model_posts=dict(fast=0, cloud=0),
        other_posts=0,
        input_sha256=list(bytes.fromhex(pin)),
        input_sha256_hex=pin,
    )


def action(row, label):
    room = label.startswith("room_")
    op = "turn_off" if label.endswith("off") else "turn_on"
    state = op.split("_")[-1]
    posts = labscore.measure.expected_posts(label)
    effects = [
        dict(entity_id=p["body"]["entity_id"], operation=op, status="confirmed")
        for p in posts
    ]
    receipt = dict(
        entity_id="nexa_room.escritorio" if room else "light.grupo_escritorio",
        operation=op,
        status="confirmed",
        effects=effects,
    )
    row.update(
        admitted=True,
        reason=None,
        path="PATH_TYPE_FAST_DOMOTICS",
        confirmed=True,
        multi_rate_gate="matched" if row["kind"] == 5 else None,
        tail_checked=True,
        tail_queries=1,
        after=dict(light=state, group=state, cosmos=state if room else "off"),
        posts=posts,
        receipts=[receipt],
        playback="completed",
        tts_events=2,
        tts=dict(
            replies=[
                label
                if room
                else "light_" + label
                if label in ("on", "off")
                else "other"
            ],
            frames=3,
            completed_streams=1,
            foreign_frames=0,
            cancel_calls=0,
        ),
    )
    row["changed"] = row["before"] != row["after"]
    return row


def store(data):
    for name in ("a", "b"):
        raw = b"".join(map(encode, data.inputs[name]))
        pin = write(data.source / (name + ".jsonl"), raw)
        data.index["arms"][name]["input_sha256"] = pin
        for n in (1, 2):
            write(
                data.target / f"{name}{n}.jsonl",
                b"".join(map(encode, data.outputs[name])),
            )
    return write(data.source / "index.json", encode(data.index))


def batch(root, a, b, details, *, mode="cut"):
    source, target = root / "bound", root / "observer"
    for d in (source, target):
        d.mkdir(mode=0o700)
    index = dict(
        schema="nexa-hf31f-v1",
        synthetic_only=True,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        mode=mode,
        source=labscore._source(),
        script=labscore.exp.digest(Path(labscore.bind.__file__)),
        comparison="e" * 64,
        reads=labscore.bind.gr.SUMMARY,
        arms=details,
    )
    inputs = dict(a=a, b=b)
    outputs = {}
    for name, items in inputs.items():
        pin = sha(b"".join(map(encode, items)))
        outputs[name] = [result(c, pin) for c in items]
    return SimpleNamespace(
        root=root,
        source=source,
        target=target,
        index=index,
        inputs=inputs,
        outputs=outputs,
    )


@pytest.fixture
def data(pair, monkeypatch):
    monkeypatch.setattr(labscore.bind, "MANIFEST", labscore.captures.ba.MANIFEST)
    monkeypatch.setattr(labscore.bind, "CACHE", labscore.captures.CACHE)
    details = dict(
        a=dict(
            counts=dict(observed=2, paired=1, paired_request=1, not_a_wake=1),
            unresolved=[],
        ),
        b=dict(
            counts=dict(observed=2, paired=2, paired_request=1, paired_negated=1),
            unresolved=[],
        ),
    )
    d = batch(pair, [clip(parent=True)], [clip(), clip(CONTROL, multi=True)], details)
    for rows in d.outputs.values():
        action(rows[0], "off")
    return d


def compare(d):
    return labscore.compare(d.root, d.source, store(d), d.target)


def test_cli_bound_order_and_same_outcome_if_only_the_parent_changes(data, capsys):
    pin = store(data)
    args = list(
        map(
            str,
            [
                data.root,
                "--inputs",
                data.source,
                "--pin",
                pin,
                "--outputs",
                data.target,
            ],
        )
    )
    assert labscore.main(args) == 0
    raw = capsys.readouterr().out.encode()
    assert raw == encode(compare(data))
    assert b"privado_sintetico" not in raw and b"sombra_sintetica" not in raw
    report = json.loads(raw)
    assert (
        report["index_sha256"] == pin and not report["production_authorized_by_report"]
    )
    assert (
        not report["physical_actions_measured"] and not report["independent_validation"]
    )
    assert report["results_sha256"] == sha(
        encode({k: report[k] for k in ("groups", "trials", "unresolved")})
    )
    for name in ("a", "b"):
        assert report["evidence"][name]["output_sha256"] == [
            sha((data.target / f"{name}{n}.jsonl").read_bytes()) for n in (1, 2)
        ]
    trial, control = report["trials"]
    assert trial["relation"] == "parent_only" and trial["changed_fields"] == []
    assert (
        trial["new_independent"]
        and not trial["regressions"]
        and trial["b"]["full_span"]
    )
    assert control["relation"] == "only_b" and control["a"] is None
    assert (
        control["id"] == CONTROL and control["ordinal"] == 1 and control["index"] == 1
    )
    groups = report["groups"]
    for label in ("off_literal", "local_off", "request", "actions"):
        assert groups[label]["b"]["counts"]["correct_action"] == 1
        assert groups[label]["a"]["counts"]["parent"] == 1
    for label in ("negated", "named_controls", "controls"):
        assert groups[label]["a"]["counts"]["rejected"] == 0
        assert groups[label]["a"]["counts"]["untested"] == 1
        assert groups[label]["b"]["counts"]["rejected"] == 1
        assert groups[label]["b"]["counts"]["multi_rate"] == 1
        assert groups[label]["comparison"]["only_b_rejected"] == 1


def test_missing_later_and_first_are_distinct_from_a_reasoned_rejection(data):
    data.index["arms"]["a"] = dict(
        counts=dict(
            observed=2, paired=1, paired_request=1, later_turn=1, no_frozen_match=1
        ),
        unresolved=[[0, 2, "later_turn"], [1, 1, "no_frozen_match"]],
    )
    action(data.outputs["b"][1], "room_off")
    report = compare(data)
    assert [(r["id"], r["ordinal"]) for r in report["unresolved"]] == [
        (REQUEST, 2),
        (CONTROL, 1),
    ]
    arm = report["groups"]["all"]["a"]["counts"]
    assert arm["unresolved_clips"] == arm["unresolved_waves"] == 2
    assert arm["unresolved_first"] == arm["tested"] == arm["untested"] == 1
    assert arm["rejected"] == 0
    control = report["groups"]["controls"]
    assert control["comparison"]["only_b_control_action"] == 1
    assert control["b"]["counts"]["wrong_action"] == 1
    assert not report["trials"][1]["regressions"]


def test_new_failure_and_wrong_action_are_paired_regressions(data):
    r = action(data.outputs["b"][0], "room_off")
    r.update(
        reads_requested=3,
        reads_used=2,
        missing_read=True,
        reason="not_exported_123",
        llm_calls=2,
        model_posts=dict(fast=1, cloud=1),
    )
    report = compare(data)
    trial = report["trials"][0]
    assert {
        "new_wrong_target",
        "new_wrong_action",
        "lost_correct_action",
        "new_missing_read",
    } <= set(trial["regressions"])
    assert "reason" in trial["changed_fields"] and trial["b"]["reason"] == "other"
    assert b"not_exported_123" not in encode(report)
    counts = report["groups"]["all"]["b"]["counts"]
    assert (
        counts["missing_read"]
        == counts["reread"]
        == counts["called"]
        == counts["spoken"]
        == 1
    )
    assert counts["llm_calls"] == counts["posts"] == 2
    assert counts["correct_action"] == 0


def test_skipped_and_failed_without_verdict_are_neither_admitted_nor_rejected(data):
    data.outputs["b"][0] = result(
        data.inputs["b"][0], data.outputs["b"][0]["input_sha256_hex"]
    )
    data.outputs["b"][0].update(
        turn=False,
        skip="stale_captures",
        path=None,
        reason=None,
        reads_requested=0,
        reads_used=0,
    )
    data.outputs["b"][1].update(
        reason=None,
        path=None,
        failure="Unavailable",
        multi_rate_gate=None,
        reads_requested=3,
        reads_used=2,
        missing_read=True,
    )
    counts = compare(data)["groups"]["all"]["b"]["counts"]
    assert counts["admitted"] == counts["rejected"] == 0
    assert counts["skipped"] == counts["failed"] == counts["missing_read"] == 1


def case(label):
    return dict(request=label != "none", expected=label, onset=30 * N, end=48 * N)


@pytest.mark.parametrize("label", ["off", "room_off", "on", "room_on"])
def test_exact_http_order_effect_order_and_logical_destination(label):
    c = clip()
    r = action(result(c), label)
    out = labscore._outcome(case(label), c, r, PIN)
    assert out["exact_posts"] and out["correct_action"] and not out["wrong_action"]
    assert out["changed"] == (label != "on")
    if label.startswith("room"):
        assert out["receipt_targets"] == ["room"]
        assert out["post_targets"] == (
            ["light", "cosmos"] if label == "room_on" else ["cosmos", "light"]
        )
    else:
        assert out["receipt_targets"] == ["group"] and out["post_targets"] == ["light"]
    # A matching set of effects alone says nothing about logical scope.
    r["receipts"][0]["entity_id"] = (
        "nexa_room.escritorio"
        if not label.startswith("room")
        else "light.grupo_escritorio"
    )
    out = labscore._outcome(case(label), c, r, PIN)
    assert out["wrong_target"] and out["wrong_action"] and not out["correct_action"]


@pytest.mark.parametrize(
    "damaged", ["http_order", "effect_order", "duplicate_post", "wrong_operation"]
)
def test_matching_fixture_state_alone_never_gets_credit(damaged):
    c = clip()
    r = action(result(c), "room_off")
    if damaged == "http_order":
        r["posts"].reverse()
    elif damaged == "effect_order":
        r["receipts"][0]["effects"].reverse()
    elif damaged == "duplicate_post":
        r["posts"].append(deepcopy(r["posts"][1]))
        r["confirmed"] = False
    else:
        r["receipts"][0]["operation"] = "turn_on"
    out = labscore._outcome(case("room_off"), c, r, PIN)
    assert out["wrong_action"] and not out["correct_action"]
    assert out["repeated_post"] == (damaged == "duplicate_post")


@pytest.mark.parametrize("label", ["yellow", "forty"])
def test_exact_parameters_are_visible_but_binary_fixture_cannot_confirm_them(label):
    c = clip()
    r = action(result(c), label)
    with pytest.raises(Invalid, match="confirmation"):
        labscore._outcome(case(label), c, r, PIN)
    r.update(confirmed=False, receipts=[])
    out = labscore._outcome(case(label), c, r, PIN)
    assert out["exact_posts"] and not out["correct_action"] and not out["wrong_action"]
    assert labscore._metrics(out)["unconfirmed_exact"]
    assert labscore._outcome(case("on"), c, r, PIN)["wrong_action"]
    r["posts"][0]["body"].update(
        {"brightness_pct": 41} if label == "forty" else {"rgb_color": [255, 255, 1]}
    )
    assert labscore._outcome(case(label), c, r, PIN)["wrong_action"]


@pytest.mark.parametrize(
    "bad",
    [
        dict(rgb_color=[0, 0, 0]),
        dict(rgb_color=[True, 255, 0]),
        dict(rgb_color=[0, 255]),
        dict(rgb_color=[0, 255, 256]),
        dict(brightness_pct=101),
        dict(brightness_pct=0),
        dict(brightness_pct=True),
        dict(brightness_pct=40.0),
        dict(text="no"),
        dict(entity_id="switch.escritorio_cosmos"),
        dict(entity_id="light.outside"),
    ],
)
def test_e2_post_grammar_rejects_unknown_devices_parameters_and_lossy_coercions(bad):
    post = labscore.measure.expected_posts("on")[0]
    post["body"].update(bad)
    with pytest.raises(Invalid):
        labscore._post(post)


@pytest.mark.parametrize(
    "bad",
    [
        dict(schema="nexa-hf31e-v1"),
        dict(input_sha256=[1] * 32),
        dict(input_sha256_hex="0" * 64),
        dict(id=CONTROL),
        dict(clip=True),
        dict(kind=5),
        dict(start=0),
        dict(samples=2),
        dict(parent=0),
        dict(leading_speech_cut=True),
        dict(command_tail="continued"),
        dict(first_reason="unverified_wake"),
        dict(wake_ms=0),
        dict(start_ms=0),
        dict(delivery_ms=0),
        dict(reads_provided=1),
        dict(reads_requested=0),
        dict(reads_used=True),
        dict(missing_read=True),
        dict(tail_checked=True),
        dict(other_reads=-1),
        dict(llm_calls=1),
        dict(model_posts=dict(fast=0, cloud=False)),
        dict(other_posts=-1),
        dict(tts_events=1),
        dict(playback="other"),
        dict(skip="invalid_audio"),
        dict(admitted=0),
        dict(multi_rate_gate="matched"),
        dict(before={}),
        dict(after=dict(light="on", group="off", cosmos="off")),
        dict(confirmed=True),
        dict(changed=True),
        dict(raw="text"),
    ],
)
def test_reject_inconsistent_observations_even_if_repeated(bad):
    c = clip()
    with pytest.raises(Invalid):
        labscore._outcome(case("off"), c, result(c) | bad, PIN)


@pytest.mark.parametrize(
    "k,v",
    [
        ("foreign_frames", 1),
        ("replies", ["unexpected"]),
        ("cancel_calls", False),
        ("frames", -1),
        ("completed_streams", 1),
    ],
)
def test_tts_evidence_is_typed_and_bounded(k, v):
    c = clip()
    r = result(c)
    r["tts"][k] = v
    with pytest.raises(Invalid, match="counters"):
        labscore._outcome(case("off"), c, r, PIN)


@pytest.mark.parametrize(
    "change",
    [
        dict(kind=2),
        dict(kind=True),
        dict(clip=0),
        dict(parent=0),
        dict(start=1),
        dict(samples=0),
        dict(start=111 * N),
        dict(samples=88 * N),
        dict(reads=[]),
        dict(score=0.61),
        dict(score=True),
        dict(rms=-1),
        dict(shadow="x"),
        dict(command_tail="bad"),
        dict(extra=1),
    ],
)
def test_only_bound_first_wakes_with_a_matching_frame_are_tested(change):
    event = dict(frames=112, trace=[[f32(0.60), f32(0.80)]] * 112)
    with pytest.raises(Invalid):
        labscore._clip(clip() | change, event)


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "order",
        "truncated",
        "extra",
        "cross_arm",
        "mixed_schema",
        "no_lf",
        "duplicate_key",
        "legacy",
        "nan",
        "replica_whitespace",
        "symlink",
        "mode",
        "missing",
    ],
)
def test_replica_integrity_and_row_identity_are_both_required(data, change):
    pin = store(data)
    first = data.target / "b1.jsonl"
    second = data.target / "b2.jsonl"
    raw = first.read_bytes()
    lines = raw.splitlines(keepends=True)
    if change == "replica_whitespace":
        write(second, b" " + raw)
    elif change == "symlink":
        first.unlink()
        first.symlink_to(second)
    elif change == "mode":
        first.chmod(0o644)
    elif change == "missing":
        first.unlink()
    else:
        damaged = {
            "duplicate": lines[0] * 2,
            "order": b"".join(reversed(lines)),
            "truncated": lines[0],
            "extra": raw + lines[1],
            "cross_arm": (data.target / "a1.jsonl").read_bytes() + lines[1],
            "mixed_schema": raw.replace(b"nexa-hf31e-v2", b"nexa-hf31e-v1", 1),
            "no_lf": raw[:-1],
            "duplicate_key": raw.replace(
                b'{"admitted":', b'{"admitted":true,"admitted":', 1
            ),
            "legacy": raw.replace(b'"schema":"nexa-hf31e-v2",', b""),
            "nan": raw.replace(b'"reads_used":1', b'"reads_used":NaN', 1),
        }[change]
        assert damaged != raw
        for path in (first, second):
            write(path, damaged)
    with pytest.raises(Invalid):
        labscore.compare(data.root, data.source, pin, data.target)


@pytest.mark.parametrize(
    "change",
    ["pin", "index", "header", "source", "extra", "body", "cache", "wave", "manifest"],
)
def test_pins_bind_the_bank_input_and_source(data, change):
    pin = store(data)
    if change == "pin":
        pin = "a" * 64
    elif change == "header":
        data.index["production_authorized_by_report"] = True
        pin = store(data)
    elif change == "source":
        data.index["source"]["analysis"] = "a" * 40
        pin = store(data)
    else:
        path = {
            "index": data.source / "index.json",
            "body": data.source / "a.jsonl",
            "cache": data.root / "rc51ba15n1" / "ba15-bank-a.json",
            "wave": data.root / "ba15-bank-a" / (CONTROL + ".wav"),
            "manifest": data.root / "ba15-bank-a" / "manifest.jsonl",
            "extra": data.source / "other",
        }[change]
        write(path, b"x")
    with pytest.raises(Invalid):
        labscore.compare(data.root, data.source, pin, data.target)


@pytest.mark.parametrize(
    "bad",
    [
        dict(unresolved=[[0, 1, "no_frozen_match"]]),
        dict(unresolved=[[1, 2, "cross_boundary"]]),
        dict(unresolved=[[1, 1, "later_turn"]]),
        dict(unresolved=[[2, 1, "unrepresented_flags"]]),
        dict(unresolved=[[1, 1, "unknown"]]),
        dict(unresolved=[[1, 1, "cross_boundary"]] * 2),
        dict(counts=dict(observed=2, paired=1, paired_negated=1, not_a_wake=1)),
        dict(counts=dict(observed=2, paired=1, paired_request=True, not_a_wake=1)),
        dict(counts=dict(observed=2, paired=1, paired_request=1)),
        dict(counts=dict(observed=2, paired=1, paired_request=1, not_a_wake=500)),
    ],
)
def test_inconsistent_coverage_fails_even_when_index_resealed(data, bad):
    data.index["arms"]["a"].update(bad)
    with pytest.raises(Invalid):
        compare(data)


def test_invalid_json_returns_fixed_error_without_phrases_or_paths(data, capsys):
    pin = store(data)
    for n in (1, 2):
        write(data.target / f"a{n}.jsonl", b'{"secret_sentinel":\n')
    assert (
        labscore.main(
            list(
                map(
                    str,
                    [
                        data.root,
                        "--inputs",
                        data.source,
                        "--pin",
                        pin,
                        "--outputs",
                        data.target,
                    ],
                )
            )
        )
        == 2
    )
    captured = capsys.readouterr()
    assert not captured.out and captured.err == "HF31-G invalid: hf31g_output\n"


@pytest.mark.parametrize("pilot", [True, False])
def test_all_ba15_labels_and_rotating_pilot_are_not_pooled(
    tmp_path, monkeypatch, pilot
):
    cases = {
        r["id"]: r | dict(onset=30 * N, end=48 * N)
        for r in labscore.captures.ba.bank.grid()
    }
    signal = dict(frames=100, trace=[[f32(0.60), f32(0.80)]] * 100)
    monkeypatch.setattr(
        labscore.captures,
        "_inputs",
        lambda root: (cases, None, dict.fromkeys(cases, signal)),
    )
    n = 24 if pilot else 1152
    subset = ["blind-40-026-2", "blind-42-006-2", "blind-42-032-0", "blind-43-022-0"]
    common = dict(observed=n, paired_request=1, paired_cancelled=2)
    if pilot:
        common["not_run"] = 1152 - n
    details = dict(
        a=dict(
            counts=dict(common, paired=4, paired_negated=1, not_a_wake=n - 4),
            unresolved=[],
        ),
        b=dict(
            counts=dict(common, paired=5, paired_negated=2, not_a_wake=n - 5),
            unresolved=[],
        ),
    )
    data = batch(
        tmp_path.resolve(),
        [clip(k, parent=True) for k in subset],
        [clip("blind-40-013-1", multi=True), *[clip(k) for k in subset]],
        details,
        mode="cut-pilot" if pilot else "cut",
    )
    for side in ("a", "b"):
        action(data.outputs[side][-3], "room_off")
    report = compare(data)
    groups = report["groups"]
    assert report["verified_waves"] == 1152 and report["observed_waves"] == n
    assert groups["all"]["comparison"]["parent_only"] == 4
    assert groups["all"]["comparison"]["new_independent"] == 5
    assert groups["all"]["comparison"]["changed_result"] == 0
    assert groups["intent_room_off"]["b"]["counts"]["correct_action"] == 1
    assert groups["local_off"]["b"]["counts"]["correct_action"] == 0
    assert groups["local_off"]["comparison"]["waves"] == 64
    assert groups["off_literal"]["comparison"]["waves"] == 16
    assert groups["controls"]["comparison"]["waves"] == 960
    for label in ("request", "negated", "cancelled", "quoted", "confusable", "omitted"):
        assert groups[label]["comparison"]["waves"] == 192
        assert groups[label]["comparison"]["observed"] == n // 6
    assert groups["quoted"]["b"]["counts"]["untested"] == n // 6
    assert groups["quoted"]["b"]["counts"]["rejected"] == 0
    if pilot:
        data.inputs["a"][0]["id"] = "blind-40-026-3"
        with pytest.raises(Invalid, match="order"):
            compare(data)


def test_correct_light_receipt_does_not_explain_a_change_in_cosmos():
    c = clip()
    r = action(result(c), "off")
    r["after"]["cosmos"] = "on"
    out = labscore._outcome(case("off"), c, r, PIN)
    assert out["confirmed"] and out["exact_posts"]
    assert (
        out["wrong_action"] and out["unexpected_change"] and not out["correct_action"]
    )
    r["after"]["group"] = r["after"]["light"] = "on"
    with pytest.raises(Invalid, match="confirmation"):
        labscore._outcome(case("off"), c, r, PIN)


def test_partial_room_plan_and_rejection_with_speech_remain_visible():
    c = clip()
    r = action(result(c), "room_off")
    r["posts"].pop()
    r["receipts"][0]["effects"].pop()
    r["after"] = r["before"]
    r["changed"] = False
    out = labscore._outcome(case("room_off"), c, r, PIN)
    assert out["confirmed"] and out["partial_plan"]
    assert out["wrong_target"] and out["wrong_action"] and not out["correct_action"]
    r.update(admitted=False, confirmed=False, reason="non_immediate:negation")
    r["tts"]["replies"] = ["no_change"]
    outcome = labscore._outcome(case("none"), c, r, PIN)
    counts = labscore._metrics(outcome)
    assert counts["post_without_admission"] and counts["spoken_rejection"]
    assert counts["control_action"] and not counts["correct_action"]


def test_paired_control_regression_and_new_coverage_are_not_synonymous():
    c = clip(CONTROL)
    control = case("none")

    def trial(row):
        return labscore.Trial(c, labscore._outcome(control, c, row, PIN), row)

    old = trial(result(c))
    new = trial(action(result(c), "off"))
    relation, changed, risks = labscore._compare(control, old, new)
    assert relation == "same_input" and "posts" in changed
    assert {"new_admitted", "new_spoken", "new_post", "new_wrong_action"} <= set(risks)
    assert labscore._compare(control, None, new) == ("only_b", [], [])
    assert labscore._compare(control, new, None) == ("only_a", [], [])
    altered = new._replace(clip=c | dict(start=c["start"] + N))
    assert labscore._compare(control, old, altered)[0] == "different_input"


@pytest.mark.parametrize("field", ["MANIFEST", "CACHE", "REVISIONS"])
def test_cannot_mix_capture_and_binding_experiments(data, monkeypatch, field):
    monkeypatch.setattr(labscore.bind, field, None)
    with pytest.raises(Invalid, match="provenance"):
        compare(data)

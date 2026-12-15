"""Mock service receipts and geometry tests. No models or service connections."""

import json
from pathlib import Path

import experiment as exp
import measure
import paired_brain as lab
import paired_brain_io as proof
import paired_brain_score as score
import pytest
import test_experiment as fake
import test_flow_pairs_analysis as pairs
import test_island_reads_cli as markers

pair, setup, signed = markers.pair, markers.setup, markers.signed
EMPTY = dict.fromkeys(pairs.scoring.COUNTERS, 0)


def marker(action="on", **updates):
    posts = measure.expected_posts(action)
    effects = [
        dict(
            entity_id=p["body"]["entity_id"],
            operation={"yellow": "rgb_color", "forty": "brightness"}.get(
                action, p["path"].split("/")[-1]
            ),
            status="confirmed",
        )
        for p in posts
    ]
    return (
        dict(
            id="tune-90-000-0",
            clip=0,
            admitted=True,
            reason=None,
            path="FAST",
            multi_rate_gate=None,
            failure=None,
            reply="Son las 05:01.",
            command_tail="quiet",
            tail_checked=bool(posts),
            reads_used=1,
            reads_requested=1,
            missing_read=False,
            receipts=[effects[0] | {"effects": effects}] if posts else [],
            playback="completed",
            decision_ms=1,
            observation_ms=3,
            confirmed=bool(posts),
            posts=posts,
            llm_calls=0,
            suggestion=None,
            input_sha256=list(range(32)),
            concurrency=4,
            max_in_flight=1,
        )
        | updates
    )


def run(clips, receipts, targets=("on", "time")):
    zones = [
        dict(z, expected=t, request=t != "none", action=bool(measure.expected_posts(t)))
        for t, z in zip(targets, pairs.ZONES, strict=True)
    ]
    return score.evaluate(EMPTY | dict(clips=clips), zones, receipts)


def whole(**kw):
    return pairs.clip(11, 22, kind=1, shadow="", **kw)


def test_two_requests_and_control_are_not_interchangeable():
    clips = [whole(), pairs.clip(33, 55, kind=1)]
    result = run(clips, [marker(), marker("time", command_tail="unknown")])
    assert result["both_correct"]
    assert result["first"]["correct"] and result["second"]["correct"]
    assert result["second"]["status"] == "whole"
    assert not run(clips, [marker(), marker("time", reply="Bien")])["both_correct"]
    assert not run(clips + [pairs.clip(56, 60)], [marker(), marker("time"), marker()])[
        "both_correct"
    ]
    contact = run(clips, [marker(), marker()], ("on", "none"))
    assert contact["first"]["correct"] and not contact["second"]["correct"]
    assert contact["second"]["admitted"] and contact["second"]["effect"]
    assert contact["clips"][1]["unattributed"]


@pytest.mark.parametrize(
    "label", sorted(["on", "off", "room_on", "room_off", "yellow", "forty"])
)
def test_exact_posts_order_effect_and_status_are_required(label):
    def correct(r):
        return run([whole()], [r], (label, "none"))["first"]["correct"]

    assert correct(marker(label))
    wrong = marker(label)
    wrong["posts"][0]["body"]["entity_id"] = "light.elsewhere"
    assert not correct(wrong)
    wrong = marker(label)
    wrong["receipts"][0]["effects"][0]["operation"] = "activate_scene"
    assert not correct(wrong)
    if label.startswith("room_"):
        reversed_plan = marker(label)
        reversed_plan["posts"].reverse()
        assert not correct(reversed_plan)
    if label == "yellow":
        wrong = marker(label)
        wrong["posts"][0]["body"]["rgb_color"][2] = False
        assert not correct(wrong)


@pytest.mark.parametrize(
    "change",
    [
        {"confirmed": False},
        {"tail_checked": False},
        {"command_tail": "continued"},
        {"command_tail": "unknown"},
        {"reason": "speech_tail_expired"},
        {"admitted": False},
        {"missing_read": True, "reads_requested": 2},
        {"reads_used": 0},
        {"llm_calls": 1},
        {"failure": "failed"},
    ],
)
def test_never_award_a_doubtful_admission(change):
    assert not run([whole()], [marker(**change)])["first"]["correct"]


def test_no_effect_lost_or_double_counted_between_positions():
    clips = [
        pairs.clip(11, 12),
        pairs.clip(12, 21),
        pairs.clip(21, 34),
        pairs.clip(33, 55),
    ]
    result = run(clips, [marker()] * 4, ("on", "none"))
    assert not result["first"]["correct"]
    assert result["first"]["status"] == result["second"]["status"] == "duplicate"
    assert result["first"]["contacts"] == result["second"]["contacts"] == 2
    stats = score.summarize([result])
    assert stats["clips"]["posts"] == stats["clips"]["effects"] == 4
    assert stats["clips"]["effect_mixed"] == 1
    assert stats["clips"]["effect_outside"] == 1
    assert stats["clips"]["effect_partial"] == 1
    assert stats["clips"]["effect_duplicate"] == 3
    assert stats["clips"]["effect_unattributed"] == 4
    assert stats["second"]["controls"]["effects"] == 1
    assert stats["second"]["controls"]["contacts"] == 2


def test_lost_and_gained_are_not_net_and_omissions_remain_in_denominator():
    ok = run([whole()], [marker()])
    empty = run([], [])
    stats = score.summarize([ok, empty])
    assert stats["total"]["requests"]["n"] == 4
    assert stats["total"]["actions"]["correct"] == 1
    assert score.delta([ok, empty], [empty, ok])["first"]["actions"] == dict(
        gained=1, lost=1
    )
    for clip in [
        whole(leading_speech_cut=True),
        whole(solo=False),
        pairs.clip(11, 22, kind=5, shadow=""),
    ]:
        assert not run([clip], [marker()])["first"]["correct"]


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_opaque_hash_or_substituted_receipt_rejected(tmp_path):
    path = tmp_path / "receipts.jsonl"
    a = marker()
    b = marker(clip=1, max_in_flight=2)
    decisions = {(r["id"], r["clip"]): {"command_tail": "quiet"} for r in (a, b)}
    sha = bytes(a["input_sha256"]).hex()

    def verify(*records):
        fake.write(path, *records)
        return proof.receipts(path, decisions, sha, None)

    assert list(verify(a, b)) == list(decisions)
    for bad in [
        dict(id="tune-90-000-1"),
        dict(clip=False),
        dict(input_sha256=sha),
        dict(input_sha256=[False, *range(1, 32)]),
        dict(input_sha256=[0] * 32),
        dict(command_tail="continued"),
        dict(concurrency=True),
        dict(suggestion="turn_on"),
        dict(missing_read=True),
        dict(confirmed=False),
        dict(admitted=1),
        dict(tail_checked=1),
    ]:
        with pytest.raises((ValueError, exp.Invalid)):
            verify(a | bad, b)
    for records in [(b, a), (a, a), (a,), (a, b, a)]:
        with pytest.raises((ValueError, exp.Invalid)):
            verify(*records)


def wire(monkeypatch, fault=None):
    calls = []

    def invoke(cmd, env):
        assert cmd[-1] == "synthetic_voice_decisions"
        assert "--offline" in cmd and "--locked" in cmd
        assert env["NEXA_LAB_CONCURRENCY"] == "4"
        assert "NEXA_LAB_UNUSED" not in env
        path = Path(env["NEXA_LAB_DECISIONS"])
        proposal = env.get("NEXA_LAB_SUGGESTION")
        calls.append((path.name, proposal))
        raw = lines(path)
        assert raw and all(r["reads"][0]["text"] == markers.ASR for r in raw)
        out = [
            marker(
                id=r["id"],
                clip=r["clip"],
                suggestion=proposal,
                max_in_flight=min(4, len(raw)),
                command_tail=r["command_tail"],
                input_sha256=list(bytes.fromhex(exp.digest(path))),
            )
            for r in raw
        ]
        if fault:
            fault(path, out)
        fake.write(Path(env["NEXA_LAB_RECEIPTS"]), *out)
        return 0

    monkeypatch.setenv("NEXA_LAB_UNUSED", "unexpected")
    monkeypatch.setenv("NEXA_LAB_SUGGESTION", "turn_on")
    monkeypatch.setattr(exp, "invoke", invoke)
    return calls


def test_five_frozen_streams_but_exactly_nine_native_runs(signed, monkeypatch):
    calls = wire(monkeypatch)
    assert lab.main(signed) == 0
    output = Path(signed[0])
    report = exp.read_json(output / "run.json")
    assert report["state"] == "complete"
    assert not report["production_authorized_by_report"]
    assert len(calls) == len(set(calls)) == 9
    assert len(lines(output / "cases.jsonl")) == 5 * 3
    for method in ("current", "h90", "subordinate"):
        path = output / (method + ".decisions.jsonl")
        raw = lines(path)
        events = lines(Path(signed[signed.index("--" + method) + 1]))
        reads = lines(Path(signed[signed.index("--reads-" + method) + 1]))
        joined = [c for row in events for c in row["clips"]]
        for r, c, t in zip(raw, joined, reads, strict=True):
            assert all(r[k] == v for k, v in (t | c).items())
        assert report["artifacts"][path.name] == exp.digest(path)
    for profile in ("silent", "turn_on", "turn_off"):
        result = report["profiles"][profile]
        assert result["overall"]["wavs"] == 5
        assert result["by_gap"]["4"]["wavs"] == 1
        assert set(result["overall"]["methods"]) == set(lab.METHODS)
    assert all(
        f.stat().st_mode & 0o777 == 0o600 and markers.SECRET not in f.read_text()
        for f in output.iterdir()
    )
    assert lab.main(signed) == 2


@pytest.mark.parametrize("attack", ["read", "hints", "unbound", "surplus", "modified"])
def test_invalid_evidence_never_publishes_partial_results(signed, monkeypatch, attack):
    def change(path, rows):
        if attack == "unbound":
            rows[0]["input_sha256"] = "looks-like-an-opaque-digest"
        elif attack == "surplus":
            rows.append(rows[0])
        elif attack == "modified":
            path.write_bytes(b"changed")

    calls = wire(monkeypatch, change)
    if attack in ("read", "hints"):
        i = signed.index("--reads-named") + 1
        path = Path(signed[i])
        if attack == "hints":
            meta = path.with_suffix(".meta.json")
            data = exp.read_json(meta)
            data["options"]["hints"] = True
            fake.write(meta, data)
            signed[i + 2] = exp.digest(meta)
        else:
            signed[i + 1] = "f" * 64
    assert lab.main(signed) == 2
    output = Path(signed[0])
    assert [p.name for p in output.iterdir()] == ["run.json"]
    assert not calls if attack in ("read", "hints") else len(calls) == 1
    assert exp.read_json(output / "run.json")["state"] == "error"


def test_secondary_gate_cannot_be_overruled_by_an_apparent_confirmation():
    c = pairs.clip(11, 22)
    assert run([c], [marker(multi_rate_gate="matched")])["first"]["correct"]
    wrong = run([c], [marker(multi_rate_gate="tokens_disagree")])
    assert not wrong["first"]["correct"]
    assert score.summarize([wrong])["clips"]["effect_bad_gate"] == 1


def test_conflicting_root_receipt_and_repeated_post_are_not_successes():
    wrong = marker()
    wrong["receipts"][0]["operation"] = "turn_off"
    assert not run([whole()], [wrong])["first"]["correct"]
    repeated = marker()
    repeated["posts"] *= 2
    failed = run([whole()], [repeated])
    assert not failed["first"]["correct"]
    assert score.summarize([failed])["clips"]["effect_repeated_post"] == 1


def test_legacy_hint_switch_rejected_before_starting_any_child(signed, monkeypatch):
    calls = wire(monkeypatch)
    with pytest.raises(SystemExit) as error:
        lab.main([*signed, "--hints"])
    assert error.value.code == 2 and not calls
    assert not Path(signed[0]).exists()


def test_mixed_controls_and_effect_only_in_history_remain_visible():
    receipt = marker(posts=[], confirmed=False, admitted=False)
    result = run([pairs.clip(12, 34)], [receipt], ("on", "none"))
    stats = score.summarize([result])
    assert stats["clips"]["posts"] == 0
    assert stats["clips"]["effect_control"] == stats["clips"]["effect_mixed"] == 1
    assert stats["clips"]["effects"] == 1
    assert stats["total"]["controls"]["effects"] == 1
    assert stats["total"]["actions"]["correct"] == 0


def test_duplicate_receipt_fields_are_invalid(tmp_path):
    path = tmp_path / "receipts.jsonl"
    row = marker()
    raw = json.dumps(row)
    path.write_text('{"admitted":false,' + raw[1:])
    with pytest.raises(exp.Invalid, match="duplicate_field"):
        proof.receipts(
            path,
            {(row["id"], 0): {"command_tail": "quiet"}},
            bytes(range(32)).hex(),
            None,
        )


def test_control_delta_keeps_new_and_removed_exposures_by_position():
    def control(*rows):
        return run([whole()] * len(rows), list(rows), ("none", "time"))

    no = control()
    touch = control(marker("time", admitted=False))
    admitted = control(marker("time"))
    effect = control(
        marker(posts=measure.expected_posts("on"), receipts=[], confirmed=False)
    )
    changes = score.delta(
        [no, touch, admitted, effect, no, admitted],
        [effect, no, touch, admitted, touch, touch],
    )
    for key in ("first", "total"):
        assert changes[key]["controls"] == {
            "exposed": dict(gained=2, lost=1),
            "admitted": dict(gained=1, lost=2),
            "effect": dict(gained=1, lost=1),
        }
    assert changes["second"]["controls"]["exposed"] == dict(gained=0, lost=0)


def test_post_without_history_disqualifies_question_and_counts_control_effects():
    row = marker(
        "time", posts=measure.expected_posts("on"), receipts=[], confirmed=False
    )
    proof.validated(row, {"command_tail": "quiet"}, list(range(32)))
    for label in ("time", "none"):
        result = run([whole()], [row], (label, "off"))
        assert not result["first"]["correct"]
        assert result["first"]["admitted"] and result["first"]["effect"]
        assert result["clips"][0]["unattributed"]
        summary = score.summarize([result])["clips"]
        assert summary["effects"] == summary["posts"] == 1
        assert summary["control_posts"] == int(label == "none")


def test_model_call_even_without_proposal_or_slow_route_is_not_credited():
    r = marker(llm_calls=1, path="FAST", suggestion=None)
    row = run([whole()], [r])
    assert row["first"]["effect"] and not row["first"]["correct"]
    assert score.summarize([row])["clips"]["effect_model_called"] == 1

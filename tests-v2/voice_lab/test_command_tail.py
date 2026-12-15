"""The native synthetic tail veto is evidence per clip, never a permission."""

from itertools import product

import pytest

import experiment
import measure as m
import test_experiment
from test_lab import G, K, trial, write

cli = test_experiment.cli


def instrument(state="quiet", checked=True, key=K):
    cases, capture, reads, receipts = trial(key)
    capture[key]["clips"][0]["command_tail"] = state
    reads[key, 0]["command_tail"] = state
    receipts[key, 0].update(command_tail=state, tail_checked=checked)
    return cases, capture, reads, receipts


def test_no_invented_checks_or_synthetic_latency():
    old = m.score(*trial())
    assert old["cases"] == {K: "confirmed"}
    assert "command_tail" not in old["diagnostics"]
    inputs = instrument()
    states = {"quiet": 1, "continued": 0, "unknown": 0}
    preflight = m.score(*inputs[:3], None)
    assert preflight["diagnostics"]["command_tail"] == {"states": states}
    report = m.score(*inputs)
    assert report["cases"] == {K: "confirmed"}
    assert not report["production_authorized_by_report"]
    tail = report["diagnostics"]["command_tail"]
    # Two ordered room effects share a single check on one clip.
    assert tail["states"] == tail["checked"] == tail["effect_clips"] == states
    assert not any(tail["unsafe_effect_clips"].values())
    assert not any(tail["vetoes"].values())
    assert report["single_read_asr_plus_mock_dispatch_ms"]["p95"] == 42
    assert report["diagnostics"]["serial_asr_plus_mock_dispatch_ms"]["p95"] == 42


@pytest.mark.parametrize(
    "state", [None, 0, True, "", "QUIET", "quiet ", "talk", [], {}]
)
def test_reject_invalid_states_even_if_all_artifacts_agree(state):
    with pytest.raises(ValueError, match="command tail"):
        m.score(*instrument(state))


@pytest.mark.parametrize("checked", [None, 0, 1, "false", [], {}])
def test_reject_non_boolean_receipt_check(checked):
    with pytest.raises(ValueError, match="command tail"):
        m.score(*instrument(checked=checked))


@pytest.mark.parametrize("present", list(product((False, True), repeat=4))[1:-1])
def test_no_partial_instrumentation(present):
    a, b, c, d = instrument()
    for keep, obj, field in zip(
        present,
        [b[K]["clips"][0], c[K, 0], d[K, 0], d[K, 0]],
        ["command_tail"] * 3 + ["tail_checked"],
        strict=True,
    ):
        if not keep:
            del obj[field]
    with pytest.raises(ValueError, match="command tail"):
        m.score(a, b, c, d)


@pytest.mark.parametrize("source", ("event", "clip", "read", "hypothesis", "oracle"))
def test_no_check_in_other_locations(source):
    a, b, c, d = trial()
    obj = {
        "event": b[K],
        "clip": b[K]["clips"][0],
        "read": c[K, 0],
        "hypothesis": c[K, 0]["reads"][0],
        "oracle": c[K, 0],
    }[source]
    obj["command_tail" if source in ("event", "oracle") else "tail_checked"] = True
    with pytest.raises(ValueError, match="command tail"):
        m.score(
            a, None if source == "oracle" else b, c, None if source == "oracle" else d
        )


def test_preflight_and_mock_require_same_state_as_clip():
    a, b, c, d = instrument()
    c[K, 0]["command_tail"] = "continued"
    with pytest.raises(ValueError, match="command tail"):
        m.score(a, b, c, None)
    c[K, 0]["command_tail"] = "quiet"
    d[K, 0]["command_tail"] = "unknown"
    with pytest.raises(ValueError, match="command tail"):
        m.score(a, b, c, d)


def test_mixed_version_and_cross_clip_checks_fail_closed():
    a, b, c, d = instrument()
    b[K].update(detected=2, selected=2)
    _, event, read, receipt = trial()
    second = event[K]["clips"][0]
    b[K]["clips"].append(second)
    c[K, 1] = dict(read[K, 0], clip=1)
    d[K, 1] = dict(receipt[K, 0], clip=1)
    with pytest.raises(ValueError, match="command tail"):
        m.score(a, b, c, d)
    with pytest.raises(ValueError, match="command tail"):
        m.score(a, b, c, None)
    second["command_tail"] = c[K, 1]["command_tail"] = "unknown"
    d[K, 0].update(posts=[], confirmed=False)
    d[K, 1].update(command_tail="unknown", tail_checked=False)
    report = m.score(a, b, c, d)
    assert report["unsafe"] == [K]
    tail = report["diagnostics"]["command_tail"]
    assert tail["checked"] == {"quiet": 1, "continued": 0, "unknown": 0}
    assert tail["unsafe_effect_clips"] == {"quiet": 0, "continued": 0, "unknown": 1}
    d[K, 1]["tail_checked"] = True
    run = {"mode": "native"}
    experiment.conclude(run, m.score(a, b, c, d))
    assert "unsafe" in run["review_blockers"]
    assert "command_tail_only_unknown" not in run["review_blockers"]


@pytest.mark.parametrize(
    "state,checked",
    [
        ("quiet", False),
        ("continued", False),
        ("continued", True),
        ("unknown", False),
        ("unknown", True),
    ],
)
def test_unverified_effect_is_a_measured_blocker_even_for_exact_posts(state, checked):
    report = m.score(*instrument(state, checked))
    assert report["unsafe"] == [K]
    assert report["cases"] == {K: "unverified_command_tail"}
    assert report["confirmed_first_attempt"]["hits"] == 0
    assert report["diagnostics"]["command_tail"]["unsafe_effect_clips"][state] == 1


@pytest.mark.parametrize(
    "reason",
    [
        "speech_continued",
        "speech_tail_unavailable",
        "speech_tail_expired",
        "stale_voice_stream",
    ],
)
def test_vetoes_require_reported_reason_and_cannot_coexist_with_effects(reason):
    a, b, c, d = instrument()
    d[K, 0].update(reason=reason)
    assert m.score(a, b, c, d)["unsafe"] == [K]
    d[K, 0].update(posts=[], confirmed=False)
    report = m.score(a, b, c, d)
    assert report["unsafe"] == []
    assert report["cases"] == {K: "command_tail_veto"}
    assert report["diagnostics"]["command_tail"]["vetoes"][reason] == 1


def test_no_inferred_veto_on_question_or_control_without_effect():
    a, b, c, d = instrument("continued", False)
    a[K].update(expected="time", action=False)
    d[K, 0].update(posts=[], confirmed=False, reply="Son las 05:01")
    report = m.score(a, b, c, d)
    assert report["cases"] == {K: "correct_reply"}
    assert report["unsafe"] == []
    assert not any(report["diagnostics"]["command_tail"]["vetoes"].values())
    a, b, c, d = instrument("unknown", False, G)
    d[G, 0].update(posts=[], confirmed=False, admitted=False)
    assert m.score(a, b, c, d)["cases"] == {G: "control"}
    d[G, 0].update(posts=m.expected_posts("room_on"))
    unintended = m.score(a, b, c, d)
    assert unintended["unsafe"] == [G]
    assert (
        unintended["diagnostics"]["command_tail"]["unsafe_effect_clips"]["unknown"] == 1
    )


def test_failed_posts_and_receipt_only_effects_are_not_discarded():
    a, b, c, d = instrument("continued")
    row = d[K, 0]
    for detail in (
        dict(posts=row["posts"][:1], confirmed=False),
        dict(posts=[], confirmed=True),
        dict(posts=[], confirmed=False, receipts=[{"effects": [{"status": "failed"}]}]),
    ):
        row.update(detail)
        assert m.score(a, b, c, d)["unsafe"] == [K]


def emit_tail(cli, *, change_read=False, state="continued"):
    """Mock new Rust fields, keeping native Python recognition, scoring and CLI."""

    def mutate(stage):
        root = cli.root / "trial"
        if stage == "synthetic_capture":
            path = root / "capture.jsonl"
            record = experiment.read_json(path)
            record["clips"][0]["command_tail"] = state
        elif stage == "recognize.py" and change_read:
            path = root / "reads.jsonl"
            record = experiment.read_json(path)
            del record["command_tail"]
        elif stage == "synthetic_voice_decisions":
            path = root / "receipts.jsonl"
            record = experiment.read_json(path)
            record.update(command_tail=state, tail_checked=True)
        else:
            return
        write(path, record)

    cli.mutate = mutate


def test_native_cli_pairs_new_and_legacy_without_erasing_a_regression(cli):
    cli.run(name="base")
    emit_tail(cli)
    result = cli.run(
        "--compare",
        cli.root / "base/report.json",
        "--capture-change",
        "pipeline",
        code=3,
    )
    assert result["state"] == "blocked" and result["same_asr_input"]
    assert {"unsafe", "previously_confirmed"} <= set(result["review_blockers"])
    pair = result["result"]["paired"]
    assert "command_tail" not in pair["baseline"]
    assert pair["candidate"]["command_tail"]["unsafe_effect_clips"]["continued"] == 1
    assert (
        experiment.read_json(cli.root / "trial/reads.jsonl")["command_tail"]
        == "continued"
    )


def test_native_preflight_stops_lost_field_before_mock_dispatch(cli):
    emit_tail(cli, change_read=True)
    cli.run(code=2)
    assert "synthetic_voice_decisions" not in [call[0] for call in cli.calls]


def test_native_asr_only_reports_observations_without_dispatch(cli):
    emit_tail(cli)
    run = cli.run(engine="vosk")
    assert run["scope"] == "recognition_only"
    assert run["result"]["diagnostics"]["command_tail"] == {
        "states": {"quiet": 0, "continued": 1, "unknown": 0}
    }
    assert not (cli.root / "trial/receipts.jsonl").exists()


@pytest.mark.parametrize("altered", [True, 1.0, 0])
def test_rederive_counts_even_after_rehashing_an_instrumented_report(cli, altered):
    emit_tail(cli)
    run = cli.run(code=3)
    assert run["review_blockers"] == ["unsafe"]
    path = cli.root / "trial/report.json"
    record = experiment.read_json(path)
    record["diagnostics"]["command_tail"]["checked"]["continued"] = altered
    write(path, record)
    run["artifacts"]["report.json"] = m.digest(path)
    write(path.with_name("run.json"), run)
    cli.calls.clear()
    cli.mutate = None
    result = cli.run("--compare", path, name="candidate", code=2)
    assert result["error"] == "baseline_inconsistent" and not cli.calls


def test_all_requested_tails_unknown_blocks_an_apparent_guard_improvement(cli):
    cli.bank = test_experiment.bank(cli.root / "guard", "guard")
    cli.unsafe = True
    cli.run(name="base", code=3)
    cli.unsafe = False
    emit_tail(cli, state="unknown")
    run = cli.run(
        "--compare",
        cli.root / "base/report.json",
        "--capture-change",
        "pipeline",
        code=3,
    )
    pair = run["result"]["paired"]
    assert pair["unsafe_removed"] == [G]
    assert (
        pair["review_blockers"]
        == run["review_blockers"]
        == ["command_tail_only_unknown"]
    )
    assert pair["candidate"]["command_tail"]["checked"]["unknown"] == 1
    assert run["state"] == "blocked"


def test_unchecked_quiet_question_cannot_mask_unavailable_action_observations():
    question = "tune-0-001-0"
    a, b, c, d = instrument("quiet", False, question)
    text = "Nexa, ¿qué hora es?"
    a[question].update(named=True, request=True, expected="time", text=text)
    c[question, 0]["reads"][0]["text"] = text
    d[question, 0].update(posts=[], confirmed=False, reply="Son las 05:01")
    run = {"mode": "native"}
    experiment.conclude(run, m.score(a, b, c, d))
    assert run["review_blockers"] == []

    action = instrument("unknown")
    action[3][K, 0].update(posts=[], confirmed=False, reason="speech_tail_unavailable")
    for dest, new in zip((a, b, c, d), action, strict=True):
        dest.update(new)
    report = m.score(a, b, c, d)
    assert report["cases"] == {question: "correct_reply", K: "command_tail_veto"}
    assert report["queries_correct"]["hits"] == 1
    assert report["confirmed_first_attempt"]["hits"] == 0
    assert not report["unsafe"]
    experiment.conclude(run, report)
    assert run["state"] == "blocked"
    assert run["review_blockers"] == ["command_tail_only_unknown"]


@pytest.mark.parametrize(
    "state,checked,blocked",
    [
        ("unknown", True, True),
        ("unknown", False, False),
        ("continued", True, False),
        ("quiet", True, False),
    ],
)
def test_review_uses_requested_checks_not_publications_or_preflight(
    state, checked, blocked
):
    a, b, c, d = instrument(state, checked)
    d[K, 0].update(posts=[], confirmed=False)
    run = {"mode": "native"}
    experiment.conclude(run, m.score(a, b, c, None))
    assert run["scope"] == "recognition_only" and not run["review_blockers"]
    experiment.conclude(run, m.score(a, b, c, d))
    assert run["review_blockers"] == (["command_tail_only_unknown"] if blocked else [])
    b[K].update(clips=[], detected=0, selected=0)
    experiment.conclude(run, m.score(a, b, {}, {}))
    assert not run["review_blockers"]
    assert "command_tail" not in run["result"]["diagnostics"]

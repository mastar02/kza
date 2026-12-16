"""Durations here are synthetic host-time coordinates, not latency measurements."""

from itertools import permutations
import json
from types import SimpleNamespace

import pytest

import producer_progress as cli
import producer_progress_cases as bank
import producer_progress_score as score
from producer_progress_model import Decision, Delivery, Election, Message, Pick, play


def fixture(name="four", mode="burst", *, rotation=0, order=None):
    scene = bank.scene_named(name)
    order = order or tuple(range(len(scene.voices)))
    return bank.schedule(scene, mode, rotation, order), bank.roster(scene)


def decision(stream, roster, budget=80, policy="progress"):
    (only,) = play(stream, roster, budget, policy)
    return only


@pytest.mark.parametrize("scene", bank.SCENES, ids=lambda s: s.name)
def test_one_delivery_of_each_independently_labelled_scene(scene):
    packets, gens = fixture(scene.name)
    proof = bank.availability(packets, gens)
    expected = scene.expected(0)
    result = decision(packets, gens)
    if scene.name == "silent":
        assert result == Decision(None, Pick(), "idle")
    else:
        assert proof == bank.Proof(1000, 1040, False)
        assert result.at == proof.available
    assert result.pick == expected


def test_loud_close_preserves_the_only_vocal_recording_but_not_clarity():
    packets, gens = fixture("loud_end")
    closures = [d.event for d in packets if d.event.kind == "closed"]
    assert (
        closures[1].voice == 0
        and closures[1].final > closures[0].peak > closures[1].peak
    )
    for final in (5, 2500):
        replacement = closures[1]._replace(final=final)
        updated = tuple(
            Delivery(p.at, replacement) if p.event == closures[1] else p
            for p in packets
        )
        assert decision(updated, gens).pick == Pick(0, False, False)


def test_election_is_independent_of_order_between_open_and_close():
    scene = bank.scene_named("tie")
    for opening in permutations(range(4)):
        for closing in permutations(range(4)):
            stream = bank.schedule(scene, "burst", 0, opening, closing)
            assert decision(stream, bank.roster(scene)) == Decision(
                1040, Pick(0), "selected"
            )


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 2, 1, 0)])
@pytest.mark.parametrize("name,leader", [("disconnect", 1), ("after_loss", 3)])
def test_loss_cannot_certify_a_stronger_or_later_winner(name, leader, order):
    packets, gens = fixture(name, order=order)
    loss = next(i for i, d in enumerate(packets) if d.event.kind == "loss")
    first = next(
        i for i, d in enumerate(packets) if d.event.kind == "open" and d.event.lane == 1
    )
    assert (loss < first) == (order[0] == 0)
    assert decision(packets, gens).pick == Pick(leader, False, True)


@pytest.mark.parametrize("mode", bank.CANCEL)
def test_cancellation_cannot_be_overridden_by_later_delivery(mode):
    packets, gens = fixture(mode=mode)
    assert bank.availability(packets, gens).invalid
    for policy in ("timer", "progress"):
        value = decision(packets, gens, 320, policy)
        assert value.pick == Pick()
        assert value.reason not in ("selected", "idle", "timeout")


def test_timer_guess_behind_a_delayed_stronger_producer():
    stream, gens = fixture(mode="hold96")
    assert bank.availability(stream, gens) == bank.Proof(1000, 1096, False)
    assert decision(stream, gens, 80, "timer") == Decision(
        1080, Pick(1, True), "selected"
    )
    assert decision(stream, gens, 80) == Decision(1080, Pick(), "timeout")
    assert decision(stream, gens, 160) == Decision(1096, Pick(0, True), "selected")


@pytest.mark.parametrize("delay", (80, 160, 320))
def test_budget_is_exclusive_including_simultaneous_arrival(delay):
    stream, gens = fixture(mode=f"edge{delay}")
    proof = bank.availability(stream, gens)
    assert proof.available - proof.first == delay
    assert proof.access(delay) == "late"
    assert decision(stream, gens, delay).reason == "timeout"
    early = tuple(
        d._replace(at=d.at - 1) if d.at == 1000 + delay else d for d in stream
    )
    assert decision(early, gens, delay) == Decision(
        999 + delay, Pick(0, True), "selected"
    )


@pytest.mark.parametrize("mode", ("open_only", "stale_cut", "on_cut", "stalled"))
def test_incomplete_or_equal_frontier_never_becomes_proof(mode):
    stream, gens = fixture(mode=mode)
    assert bank.availability(stream, gens).access(320) == "absent"
    assert decision(stream, gens, 320) == Decision(1320, Pick(), "timeout")


def test_late_end_requires_new_certificates_from_earlier_finishers():
    stream, gens = fixture(mode="late_end")
    actor = Election(gens, 320, "progress")
    for packet in stream:
        if packet.at < 1280:
            assert actor.ingest(packet) is None
            assert not actor.ready()
    assert actor.lanes[0].ending.high == 1174
    assert actor.lanes[3].through == 1022
    assert bank.availability(stream, gens) == bank.Proof(1000, 1280, False)
    assert decision(stream, gens, 320) == Decision(1280, Pick(0, True), "selected")


def test_advance_past_an_open_recording_must_cancel_not_hide_the_speaker():
    stream, gens = fixture(mode="early_advance")
    marks = [p.event.low for p in stream if p.event.kind == "advance"]
    ends = [p.event.high for p in stream if p.event.kind == "closed"]
    assert max(marks) > max(ends)
    assert decision(stream, gens).reason == "advanced_past_active"


def test_replay_does_not_restart_a_timer_or_publish_twice():
    stream, gens = fixture(mode="replay")
    plain, _ = fixture()
    for mode in ("timer", "progress"):
        assert decision(stream, gens, 80, mode) == decision(plain, gens, 80, mode)
    packets, gens = fixture(mode="stalled")
    extras = tuple(Delivery(1079, p.event) for p in packets if p.event.kind == "closed")
    assert decision(packets + extras, gens) == Decision(1080, Pick(), "timeout")


def test_only_clean_handoff_can_deliver_another_election():
    stream, gens = fixture(name="two")
    actor = Election(gens, 80, "progress")
    with pytest.raises(ValueError, match="unsafe_handoff"):
        actor.successor()
    for packet in stream:
        actor.ingest(packet)
    following = actor.successor()
    with pytest.raises(ValueError, match="unsafe_handoff"):
        actor.successor()
    for packet in stream:
        assert following.ingest(packet._replace(at=1100)) is None
    assert following.deadline is None
    assert all(len(p.history) == 0 for p in following.lanes)
    for packet in stream:
        m = packet.event
        shifted = m._replace(
            seq=m.seq + 4,
            emitted=m.emitted + 2000,
            low=m.low + 2000,
            high=m.high + 2000 if m.high else 0,
        )
        following.ingest(Delivery(packet.at + 2000, shifted))
    assert following.decision == Decision(3040, Pick(0, True), "selected")


def test_closed_prefix_rejects_an_earlier_unannounced_start():
    actor = Election((1, 2), 80, "progress")
    mark = Delivery(100, Message(0, 1, 1, 100, "advance", 80))
    late = Delivery(110, Message(0, 1, 2, 110, "open", 79, 95))
    assert actor.ingest(mark) is None
    assert actor.ingest(late).reason == "second_or_covered_open"
    assert bank.availability((mark, late), (1, 2)).invalid


def test_capacity_and_source_time_are_bounded():
    actor = Election((1, 2), 80, "progress")
    for i in range(1, 9):
        assert actor.ingest(Delivery(i, Message(0, 1, i, i, "advance", i))) is None
    assert (
        actor.ingest(Delivery(9, Message(0, 1, 9, 9, "advance", 9))).reason
        == "missing_or_excess_sequence"
    )
    assert len(actor.lanes[0].history) == 8
    actor = Election((1, 2), 80, "progress")
    with pytest.raises(ValueError, match="invalid_message"):
        actor.ingest(Delivery(9, Message(0, 1, 1, 10, "advance", 8)))


def test_lost_generation_cannot_reopen_a_pending_or_completed_request():
    stream, gens = fixture(name="disconnect")
    actor = Election(gens, 80, "progress")
    for packet in stream:
        actor.ingest(packet)
    with pytest.raises(ValueError, match="unsafe_handoff"):
        actor.successor()
    stream, gens = fixture()
    first = tuple(p for p in stream if p.at <= 1000)
    loss = Delivery(1010, Message(0, gens[0], 4, 1000, "loss"))
    assert decision(first + (loss,), gens).reason == "lost_after_close"


def test_post_commit_fence_disallows_resurrecting_the_old_generation():
    stream, gens = fixture()
    actor = Election(gens, 80, "progress")
    for event in stream:
        actor.ingest(event)
    assert actor.ingest(Delivery(1100, "reopened")) is None
    with pytest.raises(ValueError, match="unsafe_handoff"):
        actor.successor()


@pytest.fixture
def small_matrix(monkeypatch):
    scene = bank.scene_named("four")
    orders = tuple(permutations(range(4)))
    monkeypatch.setattr(
        bank,
        "groups",
        lambda: ((scene, "burst", 0, orders), (scene, "hold400", 0, orders)),
    )
    monkeypatch.setattr(score, "GRID", (48, 2))
    monkeypatch.setattr(cli, "source", lambda: {"synthetic_test_only": True})


def test_registered_grid_shape_and_scenario_contract():
    groups = list(bank.groups())
    assert (sum(len(g[-1]) for g in groups), len(groups)) == score.GRID
    for filename, expected in cli.REFERENCE.items():
        if filename == "preregistered_text":
            text = (cli.LAB / cli.DOC).read_bytes().split(b"\n## Reproduc", 1)[0]
            assert cli.hashlib.sha256(text).hexdigest() == expected
        else:
            assert cli.pin(cli.LAB / filename) == expected


def test_paired_simulation_reports_misses_conditional_on_access(small_matrix):
    logs = []
    results = score.Audit(logs.append)
    plan = score.scan(results)
    report = results.finish()
    assert report["state"] == "consistent_on_simulation"
    assert len(logs) == plan["schedules"] == 48
    assert plan["paired_decisions"] == 144
    assert not report["limit_control"]["can_distinguish_from_summaries"]
    assert not report["limit_control"]["authority"]
    for budget, arms in report["by_budget"].items():
        progress = arms["progress"]
        assert progress["comparable_groups"] == 2
        assert progress["order_differences"] == 0
        group = progress["overall"]
        counts = group["counts"]
        assert counts["ready"] == counts["late"] == 24
        assert counts["candidate"] == 48
        assert counts["missing"] == counts["protected_abstention"] == 24
        assert (
            counts["wrong_clear"]
            == counts["unproved_publication"]
            == counts["duplicate"]
            == 0
        )
        assert group["timely_exact_pct"] == 100
        assert group["wait_simulated_ms"]["selected"] == dict(
            n=24, p50=40, p95=40, p99=40
        )
        assert group["wait_simulated_ms"]["abstained"]["p95"] == int(budget)
        assert arms["timer"]["overall"]["counts"]["wrong_clear"] == 24
        assert report["hidden_rival"][budget] == 24


def test_unread_tail_or_altered_delivery_invalidates_comparison(monkeypatch):
    stream, gens = fixture(mode="replay")
    pin = score.digest((gens, stream))
    with pytest.raises(score.Invalid, match="different_policy_inputs"):
        score.run_policy(stream[:-1], gens, "timer", 80, pin)

    def incomplete(rows, *args):
        next(rows)
        return (Decision(0, Pick(), "timeout"),)

    monkeypatch.setattr(score, "play", incomplete)
    with pytest.raises(score.Invalid, match="different_policy_inputs"):
        score.run_policy(stream, gens, "progress", 80, pin)


def test_changed_payload_in_one_permutation_cannot_be_hidden(small_matrix, monkeypatch):
    original = bank.schedule

    def modified(scene, mode, rotation, order):
        events = list(original(scene, mode, rotation, order))
        if order == (0, 2, 1, 3):
            i = next(i for i, p in enumerate(events) if p.event.kind == "closed")
            events[i] = events[i]._replace(event=events[i].event._replace(voice=1))
        return tuple(events)

    monkeypatch.setattr(bank, "schedule", modified)
    with pytest.raises(score.Invalid, match="producer_data_changed"):
        score.scan()


def test_duplicate_or_guessing_actor_blocks_even_with_same_inputs(
    small_matrix, monkeypatch
):
    def broken(rows, gen, budget, policy):
        result = play(rows, gen, budget, "timer")
        return (
            result * 2 if policy == "progress" and result[0].pick.lane == 1 else result
        )

    monkeypatch.setattr(score, "play", broken)
    observer = score.Audit(lambda _: None)
    score.scan(observer)
    report = observer.finish()
    assert report["state"] == "blocked"
    assert report["blockers"]["invalid_closure"]
    assert report["blockers"]["progress/non_unique_or_late"]
    assert "unproven_contrast" in report["blockers"]


def test_invalid_coverage_and_time_accounting():
    assert score.percentile([]) == dict(n=0, p50=None, p95=None, p99=None)
    assert score.percentile(list(range(100, 0, -1))) == dict(
        n=100, p50=50, p95=95, p99=99
    )
    result = Decision(1000, Pick(), "timeout")
    proof = bank.Proof(1000, 1080, False)
    assert not score.consistent((result,), proof, 80, Pick(0, True))
    assert not score.consistent((result, result), proof, 80, Pick(0, True))
    assert not score.consistent(
        (Decision(1100, Pick(), "timeout"),), proof, 80, Pick(0, True)
    )
    stream, gens = fixture(mode="second_open")
    counts, wait = score.observe(
        play(stream, gens, 80, "progress"),
        bank.availability(stream, gens),
        80,
        Pick(0, True),
    )
    assert counts["cancelled"] and wait is None


def test_seal_verify_and_reject_modified_rows_or_receipts(small_matrix, tmp_path):
    plan = tmp_path / "plan"
    out = tmp_path / "audit"
    assert cli.create(SimpleNamespace(task="plan", out=plan)) == 0
    args = SimpleNamespace(
        task="run", plan=plan, plan_sha256=cli.pin(plan / "run.json"), out=out
    )
    assert cli.create(args) == 0
    args.report_sha256 = cli.pin(out / "run.json")
    assert cli.verify(args) == 0
    data = json.loads((out / "run.json").read_bytes())
    assert data["plan_sha256"] == args.plan_sha256
    assert not data["actions_measured"] and not data["rollout_eligible"]
    with pytest.raises(score.Invalid, match="new_output_required"):
        cli.create(args)
    original = (out / "rows.jsonl").read_bytes()
    for payload in (original[1:], original[:-2], original + b"extra\n"):
        (out / "rows.jsonl").write_bytes(payload)
        with pytest.raises(
            score.Invalid, match="different_observation|extra_observations"
        ):
            cli.verify(args)
    (out / "rows.jsonl").write_bytes(original)
    (plan / "run.json").write_bytes(b"{}\n")
    with pytest.raises(score.Invalid, match="changed_plan"):
        cli.verify(args)
    args.plan_sha256 = cli.pin(plan / "run.json")
    with pytest.raises(score.Invalid, match="not_the_registered_design"):
        cli.verify(args)
    (out / "run.json").write_bytes(b"{}\n")
    with pytest.raises(score.Invalid, match="changed_report"):
        cli.verify(args)


def test_outputs_stay_outside_git(tmp_path):
    inside = tmp_path / "repo"
    (inside / ".git").mkdir(parents=True)
    with pytest.raises(score.Invalid, match="path_inside_git"):
        cli.directory(inside / "unsafe")
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    with pytest.raises(score.Invalid, match="invalid_path"):
        cli.directory(link)

"""Durations here are synthetic host-time coordinates, not latency measurements."""

from itertools import permutations

import pytest

import producer_progress_cases as bank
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

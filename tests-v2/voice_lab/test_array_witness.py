"""Evidence and safety invariants for the synthetic array veto."""

import copy
import struct

import pytest

import array_witness as w


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def clip():
    return dict(
        start=10, limit=20, present=[True] * 4, peaks=[[12, bits(2)], None, None, None]
    )


def read(span, winner="escritorio", **frames):
    return w.evidence(span, winner, dict.fromkeys(w.lab.ROOMS, 21) | frames)


@pytest.mark.parametrize(
    ("value", "reason"),
    [(1, "lead"), (1.5, "close"), (2, "close"), (2.8, "close"), (2.9, "contradiction")],
)
def test_same_evidence_across_room_rotations(value, reason):
    for i, winner in enumerate(w.lab.ROOMS):
        span = clip()
        span["peaks"][1] = [14, bits(value)]
        span["peaks"] = span["peaks"][-i:] + span["peaks"][:-i]
        assert read(span, winner) == reason


def test_missing_channel_distinct_from_silence_or_missing_winner_voice():
    span = clip()
    assert read(span, living=20) == "lead"
    span["present"][1] = False
    assert read(span, living=19) == "missing_channel"
    span["peaks"][0] = None
    assert read(span, living=19) == "missing_channel"
    span["present"][1] = True
    assert read(span) == "no_sustained_voice"


@pytest.mark.parametrize(
    "change",
    [
        dict(start=12.0),
        dict(start=13),
        dict(limit=21),
        dict(limit=14),
        dict(present=[1, True, True, True]),
        dict(present=[True, True, True, False]),
        dict(peaks=[[12, bits(2)], [15, bits(4)], None, None]),
        dict(peaks=[[12, bits(2)], [9, bits(4)], None, None]),
        dict(peaks=[None, [12, bits(4)], None, None]),
        dict(peaks=[[12, bits(0.5)], None, None, None]),
        dict(peaks=[[12, bits(float("nan"))], None, None, None]),
        dict(peaks=[[12, bits(float("inf"))], None, None, None]),
        dict(peaks=[[12, True], None, None, None]),
        dict(winner=0),
    ],
)
def test_incomplete_or_noncausal_evidence_fails_closed(change):
    with pytest.raises(w.exp.Invalid):
        read(clip() | change)


def event(room="escritorio", ambiguous=False):
    return dict(room=room, ambiguous=ambiguous, solo=True, recovered=False)


def row(events, result="correct", kind="source"):
    return dict(
        observed=dict(publications=events),
        result=result,
        kind=kind,
        origin="escritorio",
    )


def test_collect_requires_measured_evidence_and_does_not_change_event():
    signals = {room: {"frames": 21} for room in w.lab.ROOMS}
    raw = dict(
        observed={
            "arms": {
                arm: dict(
                    signals=signals, publications=[event() | dict(witness=clip())]
                )
                for arm in w.probe.ARMS
            }
        }
    )
    archive = []
    result = w.collect(archive, raw)
    for arm in w.probe.ARMS:
        assert result["observed"]["arms"][arm]["publications"] == [event()]
        assert archive[0][arm][0] == dict(**clip(), event=event(), reason="lead")
    with pytest.raises(KeyError):
        w.collect(archive, raw)


@pytest.mark.parametrize(
    "reason",
    ["lead", "close", "contradiction", "missing_channel", "no_sustained_voice"],
)
def test_no_transition_ever_grants_new_authority_or_changes_recording(reason):
    for reserve in [True, False]:
        message = event(ambiguous=reserve)
        original = copy.deepcopy(message)
        r = row([message])
        attached = [dict(event=message, reason=reason)]
        before, after = w.transition(r, attached)
        if reserve:
            assert set(after.values()) == {before} == {"correct_ambiguous"}
        else:
            assert before == "correct_clear"
            assert after["margin"] == (
                "correct_clear" if reason == "lead" else "correct_vetoed"
            )
            assert after["contradiction"] == (
                "correct_clear" if reason in ("lead", "close") else "correct_vetoed"
            )
        assert r == row([original])
        with pytest.raises(w.exp.Invalid, match="detached_event"):
            w.transition(r, [dict(event=event("hall"), reason=reason)])


def report(events):
    return dict(
        plan_sha256="a",
        trace_sha256="b",
        trace_summary={"calls": 1},
        results=[dict(index=0, arms={a: row(events) for a in w.probe.ARMS})],
    )


def test_only_concurrent_order_is_immaterial():
    a, b = event(), event("living")
    old = report([a, b])
    w.verify_replay(old, report([b, a]))
    for changed in (
        report([a]),
        report([a, a]),
        report([a, b | dict(solo=1)]),
        old | dict(trace_summary={"calls": True}),
        old | dict(trace_sha256="x"),
    ):
        with pytest.raises(w.exp.Invalid):
            w.verify_replay(old, changed)


def trial(scenes, full=True):
    plan = dict(trials=[dict(profile=kind) for kind, _, _ in scenes])
    rows = []
    archive = []
    for i, (kind, label, reasons) in enumerate(scenes):
        messages = [event() for reason in reasons]
        arms = {a: row(messages, label, kind) for a in w.probe.ARMS}
        rows.append(dict(index=i, arms=arms))
        archive.append(
            {a: [dict(event=event(), reason=r) for r in reasons] for a in arms}
        )
    return w.summarize(plan, rows, archive, full)


def test_candidate_requires_every_arm_and_control_and_counts_omissions():
    good = [
        ("source", "correct", ["lead"]),
        ("source", "wrong", ["contradiction"]),
        ("fallback", "correct", ["missing_channel"]),
        ("tie", "single", ["contradiction"]),
        ("quiet", "rejected", []),
    ]
    result = trial(good)
    assert all(result["candidate_for_native_test"].values())
    assert not any(trial(good, False)["candidate_for_native_test"].values())
    for extra in [
        ("source", "wrong", ["lead"]),
        ("source", "correct", ["no_sustained_voice"]),
        ("source", "duplicate", ["lead", "lead"]),
        ("fallback", "correct", ["lead"]),
        ("tie", "single", ["lead"]),
        ("quiet", "unexpected", ["contradiction"]),
    ]:
        assert not any(trial(good + [extra])["candidate_for_native_test"].values())
    close = trial(good + [("source", "wrong", ["close"])])
    assert close["candidate_for_native_test"] == dict(contradiction=False, margin=True)
    assert close["by_arm"]["all_p12"]["overall"]["margin"] == dict(
        correct_clear=1, wrong_vetoed=2, correct_vetoed=1, single_vetoed=1, missing=1
    )

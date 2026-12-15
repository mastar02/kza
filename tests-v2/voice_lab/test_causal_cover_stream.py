"""Frame-prefix tests independent of caches, WAV manifests or receipt scoring."""

from dataclasses import replace

import causal_cover_stream as live
import experiment as exp
import pytest
import rebind_reads as binder
import test_name_cover as fixture

END = 54
LAST = END + 24
V = (live.VAD, live.MIN_RMS)
QUIET = (0.0, 0.0008)
S = live.FRAME


def stream(*, cached=True, delay=8, onset=14):
    cur, h90 = fixture.event(), fixture.event(True, delay)
    signal = [V if onset <= i <= 41 else QUIET for i in range(fixture.N)]
    return list(live.project(cur, h90, signal if cached else None))


def test_stop_on_the_last_tail_frame_even_if_a_rival_is_about_to_start():
    prefix = stream()[: LAST + 1]

    def stop():
        yield from prefix
        raise AssertionError("read beyond the acoustic resolution")

    expected = live.Resolution("quiet_prefix", LAST, 24, END)
    assert live.decide(stop()) == expected
    assert live.decide(prefix) == expected
    rival = replace(prefix[-1], primary=0.9, bank=0.95, merged=0.95, signal=V)
    assert live.decide(prefix + [rival] * 1000) == expected


@pytest.mark.parametrize("cached", [False, True])
def test_the_terminal_certificate_and_final_status_are_not_selector_inputs(cached):
    cur, h90 = fixture.event(), fixture.event(True)
    signal = (
        [V if 14 <= i <= 41 else QUIET for i in range(fixture.N)] if cached else None
    )
    before = live.decide(live.project(cur, h90, signal))
    for event in (cur, h90):
        for k in (
            "frames",
            "detected",
            "guard",
            "selected",
            "dropped",
            "incomplete",
            "no_speech",
            "peak",
            "secondary",
        ):
            del event[k]
        del event["trace"][LAST + 1 :]
        event["trace"].append([1, 1, 1000])
    h90["clips"][0].update(solo=False, shadow="different", command_tail="unknown")
    h90["clips"].append({"end": (LAST + 2) * S})
    assert live.decide(live.project(cur, h90, signal)) == before
    assert before.reason == ("quiet_prefix" if cached else "needs_terminal_certificate")


@pytest.mark.parametrize("i", [0, 23, 24, 32, 54, 55, LAST - 1, LAST])
@pytest.mark.parametrize("lane,score", [("bank", 0.55), ("primary", 0.4)])
def test_priority_until_inclusive_limit(i, lane, score):
    frames = stream()
    frames[i] = replace(frames[i], **{lane: score}, merged=max(frames[i].merged, score))
    result = live.decide(iter(frames))
    assert (result.reason, result.frame) == (lane + "_crossing", i)


@pytest.mark.parametrize(
    "stop,reason",
    [
        (8, "no_probe"),
        (25, "no_endpoint"),
        (55, "insufficient_tail"),
        (78, "insufficient_tail"),
        (79, "quiet_prefix"),
    ],
)
def test_insufficient_tail_is_never_padded(stop, reason):
    assert live.decide(stream()[:stop]).reason == reason


@pytest.mark.parametrize(
    "positions,state,reason",
    [
        ([55, 56], V, "continued"),
        ([77, 78], V, "continued"),
        ([78], V, "final_voice"),
        ([77], V, "quiet_prefix"),
        ([55, 57], V, "quiet_prefix"),
        ([55], (0, 0), "digital_blank"),
        ([78], (0.9, 0), "digital_blank"),
        ([56, 57], (0.9, 0.001), "quiet_prefix"),
        ([56, 57], (0.349, 0.1), "quiet_prefix"),
        ([54, 55], V, "quiet_prefix"),
    ],
)
def test_the_tail_is_exactly_the_subsequent_24_frames(positions, state, reason):
    frames = stream()
    for i in positions:
        frames[i] = replace(frames[i], signal=state)
    assert live.decide(frames).reason == reason


@pytest.mark.parametrize(
    "delay,onset,reason",
    [
        (2, 14, "unanchored_probe"),
        (3, 14, "quiet_prefix"),
        (8, 14, "quiet_prefix"),
        (10, 14, "quiet_prefix"),
        (11, 14, "unanchored_probe"),
        (8, 30, "no_prior_vad"),
        (8, 10, "unanchored_probe"),
    ],
)
def test_secondary_delay_uses_only_the_preceding_vad(delay, onset, reason):
    assert live.decide(stream(delay=delay, onset=onset)).reason == reason


@pytest.mark.parametrize(
    "field,value",
    [
        ("cut", True),
        ("start", 0),
        ("start", S + 2),
        ("end", 55 * S - 1),
        ("kind", 1),
        ("score", 0.98),
    ],
)
def test_clipped_or_unanchored_utterance_never_gets_a_second_chance(field, value):
    frames = stream()
    event = frames[END].ends[0]
    frames[END] = replace(frames[END], ends=(replace(event, **{field: value}),))
    frames[END + 1] = replace(frames[END + 1], merged=0.99)
    assert live.decide(frames).reason == "unanchored_probe"


@pytest.mark.parametrize("i", [END, END + 1, LAST, LAST + 1])
def test_only_one_eligible_closure_per_reservation(i):
    frames = stream()
    event = replace(frames[END].ends[0], end=(i + 1) * S)
    frames[i] = replace(frames[i], ends=frames[i].ends + (event,))
    assert live.decide(frames).reason == ("overlap" if i <= LAST else "quiet_prefix")


def test_a_stronger_probe_after_the_opening_cannot_upgrade_the_active_score():
    frames = stream()
    frames[33] = replace(frames[33], merged=0.999)
    assert live.decide(frames).reason == "quiet_prefix"
    frames[32] = replace(frames[32], merged=0.999)
    assert live.decide(frames).reason == "unanchored_probe"


def test_an_absent_endpoint_expires_and_a_later_probe_is_not_retried():
    frames = stream()
    frames[END] = replace(frames[END], ends=())
    frames[END + 1] = replace(frames[END + 1], merged=0.99)
    assert live.decide(frames + [frames[-1]] * 50) == live.Resolution(
        "no_endpoint_in_window", 97, 24, None
    )


def test_partial_vad_or_subthreshold_probe_never_invents_evidence():
    frames = stream()
    frames[LAST] = replace(frames[LAST], signal=None)
    with pytest.raises(exp.Invalid, match="partial_vad"):
        live.decide(frames)
    cur, h90 = fixture.event(), fixture.event(True)
    h90["trace"][24][1] = binder.PROBE_MIN - 0.01
    with pytest.raises(exp.Invalid, match="incompatible_trace"):
        live.decide(live.project(cur, h90))


def test_exact_f32_scores_are_preserved_without_repairing_rounded_crops():
    # Both fields of the native event use the same promoted f32. A different
    # decimal in just one of them is insufficient evidence of an exact match.
    frames = stream()
    clip = frames[END].ends[0]
    assert (live.HISTORY, live.TAIL) == (24, 24)
    assert live.base.native_score(0.90) == binder.PROBE_MIN == clip.score
    assert live.base.native_score(0.40) == binder.THRESHOLD
    assert live.base.native_score(0.55) == live.base.BANK_MIN
    for peak, claimed, expected in [
        (binder.PROBE_MIN, binder.PROBE_MIN, "quiet_prefix"),
        (0.90, 0.90, "quiet_prefix"),
        (binder.PROBE_MIN, 0.90, "unanchored_probe"),
        (0.90, binder.PROBE_MIN, "unanchored_probe"),
        (binder.PROBE_MIN, binder.PROBE_MIN + 2**-24, "unanchored_probe"),
    ]:
        frames[24] = replace(frames[24], merged=peak)
        frames[END] = replace(frames[END], ends=(replace(clip, score=claimed),))
        assert live.decide(frames).reason == expected

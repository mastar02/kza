"""Synthetic snapshots, using HX895's consumed-frame clock throughout."""

from copy import deepcopy

import pytest

from experiment import Invalid
from temporal_diagnostics_probe import validate

IDLE = dict(
    pulse=None,
    prior=None,
    armed=None,
    due=None,
    expired=None,
    onset=None,
    opened=None,
    preroll_votes=None,
    decision_at=None,
    endpoint=None,
    voice_ms=None,
    tail=None,
    submitted=None,
    enqueued=None,
    terminal="unknown",
    terminal_at=None,
    revocation=None,
    revoked_at=None,
)
PENDING = IDLE | dict(pulse=44, prior=31, armed=44, due=49)
EXPIRED = PENDING | dict(expired=49, onset=True)
LISTENING = EXPIRED | dict(opened=49, preroll_votes=3)
NO_SPEECH = LISTENING | dict(
    preroll_votes=2,
    decision_at=81,
    endpoint="no_speech",
    voice_ms=0,
    terminal="no_speech",
    terminal_at=81,
)
CLOSING = LISTENING | dict(decision_at=64, endpoint="complete", voice_ms=0)
UNPROVEN = CLOSING | dict(tail="unproven", terminal="tail_unproven", terminal_at=88)
SUBMITTED = CLOSING | dict(
    tail="quiet", submitted=88, terminal="submitted", terminal_at=88
)
ENQUEUED = SUBMITTED | dict(enqueued=88, terminal="enqueued")


def _ok(p, tick=44, frames=110):
    before = deepcopy(p)
    assert validate(p, tick, frames) is None
    assert p == before


def _bad(p, tick=44, frames=110):
    with pytest.raises(Invalid, match=r"^hx902_[a-z_]+$"):
        validate(p, tick, frames)


@pytest.mark.parametrize("tick", [43, 44, 45])
def test_hx895_one_vote_and_three_pulse_times(tick):
    for p in [NO_SPEECH, UNPROVEN, SUBMITTED, ENQUEUED]:
        _ok(p | dict(pulse=tick, armed=tick), tick)
    # The weaker preroll can complete with three new voiced frames.
    _ok(
        ENQUEUED
        | dict(
            pulse=tick,
            armed=tick,
            preroll_votes=2,
            decision_at=62,
            voice_ms=240,
            submitted=86,
            enqueued=86,
            terminal_at=86,
        ),
        tick,
        86,
    )


def test_absent_late_unstamped_and_preempted_pulses():
    _ok(IDLE, None, 1)
    _ok(IDLE | dict(terminal="bank", terminal_at=1), None, 1)
    _ok(IDLE | dict(pulse=1, terminal="no_prior_vote", terminal_at=1), 1, 1)
    for reason in ("external_veto", "missing_origin"):
        _ok(IDLE | dict(terminal=reason))
        _ok(IDLE | dict(terminal=reason, pulse=44))
    # No usable stamp at tick 44 after an earlier veto. Do not fabricate one.
    _ok(IDLE | dict(terminal="bank", terminal_at=43))
    _bad(IDLE | dict(terminal="bank", terminal_at=44))
    for reason in ("bank", "unavailable_primary", "unavailable"):
        for hit in (20, 44):
            _ok(IDLE | dict(pulse=44, terminal=reason, terminal_at=hit))
        _ok(PENDING | dict(terminal=reason, terminal_at=49))
        _ok(CLOSING | dict(terminal=reason, terminal_at=88))


def test_eof_at_every_live_stage_and_a_veto_on_the_boundary():
    for p, last in [(PENDING, 48), (LISTENING, 111), (CLOSING, 87)]:
        _ok(p, frames=last)
        _bad(p, frames=last + 1)
        _ok(p | dict(terminal="bank", terminal_at=last + 1), frames=last + 1)
        _ok(p | dict(terminal="external_veto"), frames=last + 1)
        _ok(p | dict(terminal="missing_origin"), frames=last + 1)
        _bad(p | dict(terminal="bank", terminal_at=last + 2), frames=last + 2)
    # Only the planned expiration may exceed the physical frame count.
    _ok(PENDING, frames=44)
    _bad(PENDING | dict(terminal="missing_origin"), frames=44)
    _bad(ENQUEUED, frames=87)


def test_first_vote_bounds_are_inclusive_and_the_oldest_vote_can_slide_out():
    # At the early boundary the delay is capped at ten.
    p = PENDING | dict(
        armed=15,
        pulse=15,
        prior=14,
        due=25,
        expired=25,
        terminal="left_margin",
        terminal_at=25,
    )
    _ok(p, 15, 25)
    _bad(p | dict(onset=False), 15, 25)
    _bad(p | dict(terminal="onset_rejected", onset=False), 15, 25)
    # Expiry 26 gives an actual sample to the left. Eleven frames from
    # the first possible vote bound how many of the last 15 can be voiced.
    early = LISTENING | dict(
        pulse=16, armed=16, prior=15, due=26, expired=26, opened=26
    )
    for votes in (4, 11):
        _ok(early | dict(preroll_votes=votes), 16, 26)
    for votes in (3, 12):
        _bad(early | dict(preroll_votes=votes), 16, 26)

    late = LISTENING | dict(armed=49, pulse=49, due=52, expired=52, opened=52)
    _ok(late | dict(prior=32), 49, 52)  # Four clear frames.
    for prior in (31, 28):
        _bad(late | dict(prior=prior), 49, 52)
        _ok(
            late
            | dict(
                prior=prior,
                onset=False,
                opened=None,
                preroll_votes=None,
                terminal="onset_rejected",
                terminal_at=52,
            ),
            49,
            52,
        )
    for prior in (27, 25):
        _ok(late | dict(prior=prior), 49, 52)
    _bad(late | dict(prior=24), 49, 52)


def test_arbitration_and_budget_are_separate_from_endpoint_decisions():
    for reason in ("history_clock", "no_quiet_proof", "leading_cut", "invalid_span"):
        _ok(EXPIRED | dict(terminal=reason, terminal_at=49))
    for at in (50, 64, 65, 88):
        p = LISTENING if at <= 64 else CLOSING
        _ok(p | dict(terminal="stale_proof", terminal_at=at))
    _ok(CLOSING | dict(terminal="tail_clock", terminal_at=65))
    _ok(LISTENING | dict(terminal="budget", terminal_at=112), frames=112)
    _bad(LISTENING | dict(terminal="budget", terminal_at=111), frames=112)
    # The 63rd complete 80 ms frame never reaches endpoint.observe.
    _bad(
        LISTENING
        | dict(
            endpoint="incomplete_at_max",
            voice_ms=4960,
            decision_at=112,
            terminal="incomplete_at_max",
            terminal_at=112,
        ),
        frames=112,
    )
    _bad(
        LISTENING
        | dict(
            endpoint="incomplete_at_max",
            voice_ms=4960,
            decision_at=111,
            terminal="incomplete_at_max",
            terminal_at=111,
        ),
        frames=111,
    )
    # Fifty-three voiced frames and nine quiet frames can close on the
    # last full frame, without requiring a partial one.
    _ok(CLOSING | dict(voice_ms=4240, decision_at=111), frames=111)
    # A loud, VAD-negative sequence can still end with NoSpeech.
    _ok(NO_SPEECH | dict(voice_ms=2560), frames=81)


@pytest.mark.parametrize("p", [SUBMITTED, ENQUEUED])
def test_explicit_revocation_does_not_rewrite_the_submission(p):
    _ok(p, frames=88)
    _ok(p | dict(revocation="external_veto"), frames=88)
    _ok(p | dict(revocation="missing_origin"), frames=89)
    _bad(p | dict(revocation="missing_origin"), frames=88)
    for reason in ("bank", "unavailable_primary", "missing_bank", "invalid_signal"):
        _ok(p | dict(revocation=reason, revoked_at=89), frames=89)
        _bad(p | dict(revocation=reason, revoked_at=88))
        _bad(p | dict(revocation=reason))
    for reason in ("external_veto", "tail_clock", "no_prior_vote", "stale_proof", None):
        _bad(p | dict(revocation=reason, revoked_at=89))


@pytest.mark.parametrize(
    "p,change",
    [
        (IDLE, {}),
        (IDLE, dict(pulse=44, terminal="no_prior_vote", terminal_at=43)),
        (IDLE, dict(pulse=44, terminal="unavailable", terminal_at=45)),
        (IDLE, dict(pulse=44, terminal="invalid_score", terminal_at=44)),
        (PENDING, dict(terminal="bank", terminal_at=44)),
        (PENDING, dict(terminal="no_prior_vote", terminal_at=44)),
        (PENDING, dict(terminal="unknown", terminal_at=45)),
        (PENDING, dict(terminal="external_veto", terminal_at=45)),
        (EXPIRED, dict(terminal="no_quiet_proof", terminal_at=48)),
        (EXPIRED, dict(terminal="pressure", terminal_at=49)),
        (EXPIRED, dict(terminal="left_margin", terminal_at=49, onset=None)),
        (EXPIRED, dict(terminal="onset_rejected", terminal_at=49)),
        (LISTENING, dict(terminal="stale_proof", terminal_at=49)),
        (LISTENING, dict(terminal="tail_clock", terminal_at=52)),
        (LISTENING, dict(terminal="no_speech", terminal_at=81)),
        (LISTENING, dict(terminal="no_quiet_proof", terminal_at=49)),
        (LISTENING, dict(terminal="onset_rejected", terminal_at=49, onset=False)),
        (NO_SPEECH, dict(preroll_votes=3)),
        (NO_SPEECH, dict(terminal="complete")),
        (NO_SPEECH, dict(terminal_at=82)),
        (NO_SPEECH, dict(terminal_at=80, decision_at=80)),
        (NO_SPEECH, dict(terminal_at=82, decision_at=82)),
        (NO_SPEECH, dict(revocation="bank", revoked_at=82)),
        (CLOSING, dict(terminal="tail_unproven", terminal_at=88)),
        (CLOSING, dict(terminal="stale_proof", terminal_at=64)),
        (UNPROVEN, dict(terminal_at=87)),
        (UNPROVEN, dict(tail="quiet")),
        (ENQUEUED, dict(pulse=43)),
        (ENQUEUED, dict(armed=45)),
        (ENQUEUED, dict(prior=44)),
        (ENQUEUED, dict(prior=30)),
        (ENQUEUED, dict(due=48)),
        (ENQUEUED, dict(expired=50)),
        (ENQUEUED, dict(onset=False)),
        (ENQUEUED, dict(opened=48)),
        (ENQUEUED, dict(preroll_votes=0)),
        (ENQUEUED, dict(preroll_votes=16)),
        (
            ENQUEUED,
            dict(
                decision_at=61, voice_ms=80, submitted=85, enqueued=85, terminal_at=85
            ),
        ),
        (ENQUEUED, dict(endpoint="no_speech")),
        (ENQUEUED, dict(decision_at=63, submitted=87, enqueued=87, terminal_at=87)),
        (ENQUEUED, dict(preroll_votes=2, voice_ms=160)),
        (ENQUEUED, dict(voice_ms=81)),
        (ENQUEUED, dict(voice_ms=-80)),
        (ENQUEUED, dict(voice_ms=1280)),
        (ENQUEUED, dict(tail="unproven")),
        (ENQUEUED, dict(submitted=87)),
        (ENQUEUED, dict(enqueued=89)),
        (ENQUEUED, dict(terminal="submitted")),
        (ENQUEUED, dict(terminal_at=89)),
        (ENQUEUED, dict(terminal="arbitrary")),
        (SUBMITTED, dict(terminal="enqueued")),
    ],
)
def test_impossible_paths_and_mismatched_clocks_are_rejected(p, change):
    _bad(p | change)


def test_strict_snapshot_shape_and_labels():
    for key in ENQUEUED:
        _bad({k: v for k, v in ENQUEUED.items() if k != key})
        for value in ([], {}, False, 1.0):
            _bad(ENQUEUED | {key: value})
        if ENQUEUED[key] is not None:
            _bad(ENQUEUED | {key: None})
    _bad(ENQUEUED | dict(extra=None))
    _bad(ENQUEUED | dict(onset=1))
    _bad(ENQUEUED | dict(voice_ms=False))
    _bad(ENQUEUED | dict(revocation="unlisted", revoked_at=89))
    _bad(ENQUEUED | dict(revocation="bank", revoked_at=111))
    _bad([])
    _bad(ENQUEUED, None)
    for frames in (0, True, 1.0, None, [], "1"):
        _bad(IDLE, None, frames)
    for tick in (0, True, 1.0, 111, [], "44"):
        _bad(ENQUEUED, tick)


def test_a_first_stamped_pulse_cannot_be_preceded_by_a_missing_stamp():
    # At tick 2 a veto in frame 1 is possible. At tick 1 the same
    # frame could not have been both stamped and unstamped.
    _ok(IDLE | dict(pulse=2, terminal="missing_origin"), 2, 2)
    _ok(IDLE | dict(terminal="missing_origin"), 1, 1)
    _bad(IDLE | dict(pulse=1, terminal="missing_origin"), 1, 1)
    _bad(IDLE | dict(pulse=1, terminal="missing_origin"), 1, 17)

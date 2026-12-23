"""HX902. Check the capture-side receipt of one HX856 geometry opportunity.

The caller authenticates the effective tick and full frame count, checks the
trace, and reconciles the worker and delivery. Clocks count consumed frames
from one. Only the scheduled expiry may be beyond the end of the wave.
"""

from experiment import require


_CLOCKS = {
    "pulse",
    "prior",
    "armed",
    "expired",
    "opened",
    "decision_at",
    "submitted",
    "enqueued",
    "terminal_at",
    "revoked_at",
}
_FIELDS = _CLOCKS | {
    "due",
    "onset",
    "preroll_votes",
    "endpoint",
    "voice_ms",
    "tail",
    "terminal",
    "revocation",
}
# The same input vetoes can revoke an already submitted permit. Neither
# explicit veto() nor a missing FrameOrigin carries a usable stamp.
_UNSTAMPED = {"external_veto", "missing_origin"}
_INPUT = {
    "missing_score",
    "unavailable_primary",
    "unavailable",
    "missing_bank",
    "invalid_bank",
    "bank",
    "invalid_score",
    "invalid_signal",
}
_START = {"history_clock", "no_quiet_proof", "leading_cut", "invalid_span"}
_HISTORY = 24
_TAIL = 24
_FRAME_MS = 80
# lab_probe.rs checks remaining() before observe. At 62 x 80 ms only 40 ms
# remain of MAX_CAPTURE, so the next frame cannot produce IncompleteAtMax.
_MAX_POST = 62


def _shape(p, tick, frames):
    require(type(frames) is int and frames >= 1, "hx902_frames")
    require(tick is None or type(tick) is int and 1 <= tick <= frames, "hx902_tick")
    require(
        type(p) is dict and all(type(k) is str for k in p) and p.keys() == _FIELDS,
        "hx902_keys",
    )
    require(
        all(p[k] is None or type(p[k]) is int and 1 <= p[k] <= frames for k in _CLOCKS)
        and all(
            p[k] is None or type(p[k]) is int
            for k in ("due", "preroll_votes", "voice_ms")
        ),
        "hx902_clock",
    )
    require(
        type(p["terminal"]) is str
        and all(
            p[k] is None or type(p[k]) is str
            for k in ("endpoint", "tail", "revocation")
        )
        and (p["onset"] is None or type(p["onset"]) is bool),
        "hx902_type",
    )
    require(
        (p["terminal_at"] is None) == (p["terminal"] in _UNSTAMPED | {"unknown"}),
        "hx902_terminal",
    )
    # A marker may be absent only if all later stages are absent too.
    path = (
        "armed",
        "expired",
        "onset",
        "opened",
        "decision_at",
        "tail",
        "submitted",
        "enqueued",
    )
    require(
        all(p[a] is not None or p[b] is None for a, b in zip(path, path[1:]))
        and all(
            (p[a] is None) == (p[b] is None)
            for a, b in (
                ("armed", "prior"),
                ("armed", "due"),
                ("opened", "preroll_votes"),
                ("decision_at", "endpoint"),
                ("decision_at", "voice_ms"),
            )
        ),
        "hx902_stages",
    )


def _stopped(p, frames, after, deadline, extra=()):
    """A frame veto wins even at the deadline. EOF can leave a wait open."""
    why = p["terminal"]
    if why == "unknown":
        require(frames < deadline, "hx902_pending")
    elif why == "missing_origin":
        require(frames > after, "hx902_origin")
    elif why != "external_veto":
        require(
            (why in _INPUT or why in extra) and after < p["terminal_at"] <= deadline,
            "hx902_stop",
        )


def _revocation(p, frames):
    sent, why, at = p["submitted"], p["revocation"], p["revoked_at"]
    if why is None:
        require(at is None, "hx902_revocation")
        return
    require(sent is not None, "hx902_revocation")
    if why in _UNSTAMPED:
        require(
            at is None and (why != "missing_origin" or sent < frames),
            "hx902_revocation",
        )
    else:
        require(why in _INPUT and at is not None and at > sent, "hx902_revocation")


def _opening(p, tick, frames):
    pulse, why, at = p["pulse"], p["terminal"], p["terminal_at"]
    # Meter sees the score before Probe::step. input() records a pulse even
    # after Stopped but needs an origin. A later missing stamp after a veto
    # is unobservable. Never fill in that stamp from the scheduled tick.
    if pulse != tick:
        require(
            pulse is None
            and tick is not None
            and p["armed"] is None
            and (why in _UNSTAMPED or at is not None and at < tick),
            "hx902_pulse",
        )
    if p["armed"] is None:
        if why == "no_prior_vote":
            require(pulse is not None and at == pulse, "hx902_vote")
        else:
            _stopped(p, frames, 0, tick if tick is not None else frames + 1)
            # A recorded first-frame pulse proves that frame had an
            # origin. There is no earlier frame on which it could be absent.
            require(why != "missing_origin" or pulse != 1, "hx902_origin")
            require(
                pulse is None
                or at != pulse
                or why not in {"missing_score", "invalid_score"},
                "hx902_pulse",
            )
        return

    armed, prior, due = p["armed"], p["prior"], p["due"]
    require(armed == pulse and 1 <= armed - prior <= _HISTORY, "hx902_arm")
    # SecondaryWake::update sees the history before the current frame.
    delay = max(3, min(10, 18 - (armed - prior)))
    require(due == armed + delay, "hx902_due")
    if p["expired"] is None:
        _stopped(p, frames, armed, due)
        return

    require(p["expired"] == due, "hx902_expired")
    if due <= _HISTORY + 1:
        require(
            why == "left_margin" and at == due and p["onset"] is None, "hx902_margin"
        )
        return
    if p["onset"] is not True:
        require(
            p["onset"] is False
            and why == "onset_rejected"
            and at == due
            and p["opened"] is None,
            "hx902_onset",
        )
        return

    # A still-retained first vote must leave four clean frames on the left.
    # An older vote can slide out entirely, exposing a different valid start.
    age = due - prior
    require(age <= _HISTORY - 4 or age > _HISTORY, "hx902_margin")
    if p["opened"] is None:
        # A 0.90 pulse exceeds every AmbientGuard floor (even cooldown 0.85).
        require(why in _START and at == due, "hx902_start")
        return
    require(p["opened"] == due, "hx902_opened")
    # independent_onset needs four votes including one in the last five.
    # At most age - 15 of those can precede the endpoint's retained suffix.
    require(
        max(1, 4 - max(age - 15, 0)) <= p["preroll_votes"] <= min(15, age),
        "hx902_preroll",
    )


def _tail(p, frames):
    close = p["decision_at"] + _TAIL
    if p["tail"] is None:
        _stopped(
            p,
            frames,
            p["decision_at"],
            close,
            ("invalid_span", "stale_proof", "tail_clock"),
        )
        return
    require(p["terminal_at"] == close, "hx902_tail")
    if p["tail"] == "unproven":
        require(
            p["terminal"] == "tail_unproven" and p["submitted"] is None, "hx902_tail"
        )
        return
    require(p["tail"] == "quiet" and p["submitted"] == close, "hx902_submission")
    if p["enqueued"] is None:
        require(p["terminal"] == "submitted", "hx902_submission")
    else:
        require(p["enqueued"] == close and p["terminal"] == "enqueued", "hx902_enqueue")


def _endpoint(p, frames):
    opened, decision = p["opened"], p["decision_at"]
    if decision is None:
        limit = opened + _MAX_POST + 1
        if p["terminal"] == "budget":
            require(p["terminal_at"] == limit, "hx902_budget")
        elif p["terminal"] == "invalid_span":
            require(opened < p["terminal_at"] < limit, "hx902_span")
        else:
            _stopped(p, frames, opened, limit, ("stale_proof",))
        return

    post = decision - opened
    ms = p["voice_ms"]
    require(
        13 <= post <= _MAX_POST and 0 <= ms <= post * _FRAME_MS and ms % _FRAME_MS == 0,
        "hx902_decision",
    )
    voiced = p["preroll_votes"] >= 3
    if p["endpoint"] == "no_speech":
        # No late-onset extension here. At 32 frames the first 2.5 s
        # timeout is reached. Speech evidence and duration cannot decrease
        # on later frames, even when the floor is lowered and PCM replayed.
        require(
            not voiced
            and post == 32
            and p["terminal"] == "no_speech"
            and p["terminal_at"] == decision
            and p["tail"] is None,
            "hx902_no_speech",
        )
        return
    require(
        p["endpoint"] == "complete"
        and (ms >= (80 if voiced else 240) or voiced and ms == 0 and post == 15),
        "hx902_complete",
    )
    _tail(p, frames)


def validate(probe, tick, frames):
    """Reject inconsistent snapshots. A successful validation grants no credit."""
    _shape(probe, tick, frames)
    _revocation(probe, frames)
    _opening(probe, tick, frames)
    if probe["opened"] is not None:
        _endpoint(probe, frames)

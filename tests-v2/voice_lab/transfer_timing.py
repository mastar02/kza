"""FT58-T. Locate acoustic evidence causally, before joining any transcript.

Only the first published FT57-B interval of each BA1 wave is eligible.
An onset here is the first Silero hit in the earliest qualifying pair
(at most two frames apart). Inspect the available pre-roll and the next
20 frames including that hit (1.6 s), never wait for evidence past the
retained audio or take evidence from the next interval. A pulse in the
pre-roll cannot be used before the second hit is available. The horizon
is a diagnostic, fixed for both segmenters. Also count crossings anywhere
in the interval to measure the cost of that horizon. No time or level
derived from an oracle label participates in the decision.

A raw OWW crossing is NOT a production wake. A bank peak is NOT a second
microphone. P12 is diagnostic only. Neither this screen nor a VAD closure
authorizes a command. Absolute latencies include algorithmic lookahead but
no computation, device queues, transport or model time. Each original wave
starts with reset state, not a concatenation or a session simulation.
"""

from typing import NamedTuple

from causal_inputs import PRESETS
import causal_voice as voice
from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
from rebind_reads import PROBE_MIN
from transfer_acoustics import Frame, PRIMARY_MIN, BANK_MIN
import transfer_score as transcripts
from voice_design_capture import BAD
from voice_design_pass import PINS

MS = 80
WINDOW = 20
F = voice.FRAME


class Evidence(NamedTuple):
    # All indices are absolute in the wave. Boundary times are exclusive.
    onset: int
    open_at: int
    until: int
    primary: int | None
    bank: int | None
    probe: int | None
    closed_at: int | None

    def pulse_at(self) -> int | None:
        # A combined primary + bank pulse (OR), with P12 explicitly excluded.
        hits = [
            x for x in (self.primary, self.bank) if x is not None and x < self.until
        ]
        return max(self.open_at, min(hits) + 1) if hits else None


def _trigger(seq, start, stop):
    first = None
    for i in range(start, stop):
        if seq[i].vad >= 0.5:
            if first is not None and i - first <= 2:
                return first, i + 1
            first = i
    raise Invalid("ft58t_open")


def _observe(seq, part, lookahead):
    lo, hi = part["start"] // F, part["end"] // F
    onset, opened = _trigger(seq, lo, hi)
    until = min(hi, onset + WINDOW)

    def first(key, minimum):
        return next((i for i in range(lo, hi) if getattr(seq[i], key) >= minimum), None)

    return Evidence(
        onset,
        opened,
        until,
        first("primary", PRIMARY_MIN),
        first("bank", BANK_MIN),
        first("probe", PROBE_MIN),
        hi + lookahead if part["closed"] else None,
    )


def _timeline(seq, samples, parts, preset):
    # Reconstruct every interval even though only the first can contribute.
    require(
        type(samples) is int
        and samples == len(seq) * F
        and type(parts) is list
        and type(seq) is tuple
        and all(
            type(x) is Frame and all(type(v) is float and 0 <= v <= 1 for v in x)
            for x in seq
        ),
        "ft58t_channels",
    )
    lead, quiet, keep = PRESETS[preset]
    spans = voice.intervals(
        (f.vad for f in seq), lead=lead, quiet_frames=quiet, keep=keep
    )
    require(
        len(spans) == len(parts)
        and all(
            type(p) is dict
            and p.keys() == {"start", "end", "closed", "key"}
            and type(p["start"]) is type(p["end"]) is int
            and type(p["closed"]) is bool
            and type(p["key"]) is str
            and PINS.fullmatch(p["key"])
            and (p["start"], p["end"], p["closed"]) == span
            for p, span in zip(parts, spans, strict=True)
        ),
        "ft58t_geometry",
    )
    return _observe(seq, parts[0], quiet - keep) if parts else None


def align(cases, views, frames):
    """Keys and samples are already cryptographically bound by both loaders."""
    try:
        rows = transcripts._cases(cases)
        require(
            type(frames) is dict
            and [row["id"] for row in rows] == list(cases) == list(frames)
            and type(views) is dict
            and views.keys() == PRESETS.keys(),
            "ft58t_identity",
        )
        result = {}
        for name in PRESETS:
            require(
                type(views[name]) is list and len(views[name]) == len(rows),
                "ft58t_grid",
            )
            result[name] = [
                _timeline(frames[c["id"]], c["samples"], parts, name)
                for c, parts in zip(rows, views[name], strict=True)
            ]
        return result
    except BAD:
        raise Invalid("ft58t_input") from None


def _ms(samples):
    # Nearest rank, in milliseconds. Preserve sign for premature boundaries.
    seq = sorted(samples)

    def value(p):
        return seq[(len(seq) * p - 1) // 100] / 16 if seq else None

    return dict(
        n=len(seq),
        negative=sum(x < 0 for x in seq),
        p50=value(50),
        p95=value(95),
        p99=value(99),
    )


def _stats(rows, column, observations):
    def group(ids):
        ids = list(ids)
        found = {i: observations[i] for i in ids if observations[i] is not None}

        def early(e, key):
            frame = getattr(e, key)
            return frame is not None and frame < e.until

        primary = {i for i, e in found.items() if early(e, "primary")}
        bank = {i for i, e in found.items() if early(e, "bank")}
        probe = {i for i, e in found.items() if early(e, "probe")}
        pulse = primary | bank
        anywhere = {
            i for i, e in found.items() if e.primary is not None or e.bank is not None
        }
        closed = {i for i, e in found.items() if e.closed_at is not None}
        complete = {
            i
            for i in closed
            if column[i][0]["start"] <= rows[i]["onset"]
            and column[i][0]["end"] >= rows[i]["end"]
        }
        require(
            pulse == {i for i, e in found.items() if e.pulse_at() is not None},
            "ft58t_vote",
        )
        return dict(
            n=len(ids),
            first=len(found),
            closed=len(closed),
            complete_closed=len(complete),
            early_primary=len(primary),
            early_bank=len(bank),
            early_both=len(primary & bank),
            bank_extra=len(bank - primary),
            probe_only=len(probe - pulse),
            pulse=len(pulse),
            pulse_closed=len(pulse & closed),
            pulse_complete_closed=len(pulse & complete),
            late_only=len(anywhere - pulse),
            no_crossing=len(found) - len(anywhere),
            pulse_after_onset_ms=_ms(
                found[i].pulse_at() * F - rows[i]["onset"] for i in pulse
            ),
            close_after_end_ms=_ms(
                found[i].closed_at * F - rows[i]["end"] for i in closed
            ),
            pulse_close_after_end_ms=_ms(
                found[i].closed_at * F - rows[i]["end"] for i in pulse & closed
            ),
        )

    def select(fn):
        return group(i for i, c in enumerate(rows) if fn(c))

    def stratify(field):
        labels = sorted({r[field] for r in rows if r[field] is not None})
        return {k: select(lambda r: r[field] == k) for k in labels}

    def named(c):
        return measure.words(c["text"])[:1] == ["nexa"]

    return dict(
        all=group(range(len(rows))),
        request=select(lambda c: c["request"]),
        off_literal=select(lambda c: c["goal"] == "f02" and c["cohort"] == "reference"),
        addressed_control=select(lambda c: not c["request"] and named(c)),
        unaddressed_control=select(lambda c: not c["request"] and not named(c)),
        by_cohort=stratify("cohort"),
        by_split=stratify("split"),
        by_control=stratify("control"),
        by_goal=stratify("goal"),
    )


def report(cases, views, frames):
    evidence = align(cases, views, frames)
    rows = list(cases.values())
    return dict(
        schema="nexa-synthetic-ft58t-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        prediction="raw_crossings_only",
        frame_ms=MS,
        window_frames=WINDOW,
        settings=PRESETS,
        primary=PRIMARY_MIN,
        bank=BANK_MIN,
        probe_diagnostic=PROBE_MIN,
        columns=sha(encode(views)),
        timing=sha(encode(evidence)),
        views={k: _stats(rows, views[k], v) for k, v in evidence.items()},
    )

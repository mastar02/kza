"""FT58-V. Shadow the acoustic command tail on sealed synthetic FT57-B cuts.

Only interval zero may contribute, and only after a confirmed closure. The
original rule in nexa-audiod/src/command_tail.rs consumes one previous voice
bit and up to 24 *new* frames from that decision. The retained end is earlier.
Report evidence between those boundaries separately. Never append, pad, or
join intervals. A later vote may veto but cannot authorize another reading.

Two-of-three adds a pair separated by one frame at the native thresholds.
Persistent adds three consecutive new votes with VAD >= 0.90 and RMS in
[32/32768, 0.002). Combined takes the earliest veto from either extension.
An unresolved EOF reports only how many subsequent frames were observed.

This is an uninterrupted single-wave audio clock. It has no playback, gaps,
wall-clock expiry, lookup, speech recognition or simulated effects. A label
bounds a synthetic render and cannot establish the location of speech.
"""

from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np

from causal_cover_stream import MIN_RMS, TAIL, VAD
import causal_transfer as bank
from experiment import Invalid, require
from hybrid_run import encode, sha
from name_cover import native_score
from transfer_pass import INVENTORY
import transfer_timing as timing
from transfer_window import risk_prefix
from voice_design_capture import BAD


SOFT_VAD = native_score(0.90)
SOFT_RMS = 32 / 32768
POLICIES = ("original", "two_of_three", "persistent", "combined")


class Verdict(NamedTuple):
    state: str  # quiet, continued, unknown
    frames: int  # subsequent frames consumed, including the decisive frame
    reason: str


class Between(NamedTuple):
    # Strictly within the already observed [retained end, decision) gap.
    voiced: int
    adjacent: bool
    two_of_three: bool


class Tail(NamedTuple):
    closed_at: int  # absolute exclusive frame index
    available: int  # subsequent frames physically available, capped at 24
    original: Verdict
    two_of_three: Verdict
    persistent: Verdict
    combined: Verdict
    between: Between


def _voiced(vad, rms):
    return vad >= VAD and rms >= MIN_RMS


def _observe(signal, end, closed_at):
    """Signal contains (VAD, RMS) pairs in native precision on the wave clock."""
    require(0 < end <= closed_at <= len(signal), "ft58v_clock")
    gap = [_voiced(*f) for f in signal[end:closed_at]]
    between = Between(
        sum(gap),
        any(a and b for a, b in zip(gap, gap[1:])),
        any(a and b for a, b in zip(gap, gap[2:])),
    )
    # The closing frame can corroborate a later high vote. Neither a
    # blank nor a low-level streak carries over from the previous window.
    previous = _voiced(*signal[closed_at - 1])
    older = blank = False
    streak = 0
    original = spaced = soft = None
    window = signal[closed_at : closed_at + TAIL]
    for i, (vad, rms) in enumerate(window, 1):
        voiced = _voiced(vad, rms)
        blank |= rms == 0
        if voiced and previous:
            original = Verdict("continued", i, "adjacent")
            break
        if voiced and older and spaced is None:
            spaced = Verdict("continued", i, "two_of_three")
        streak = streak + 1 if vad >= SOFT_VAD and SOFT_RMS <= rms < MIN_RMS else 0
        if streak == 3 and soft is None:
            soft = Verdict("continued", i, "persistent")
        older, previous = previous, voiced

    n = len(window)
    if original is None:
        if n < TAIL:
            original = Verdict("unknown", n, "eof")
        elif blank or previous:
            original = Verdict(
                "unknown", n, "digital_blank" if blank else "final_voice"
            )
        else:
            original = Verdict("quiet", n, "quiet")

    # Stop at the first native veto. Each additive rule can only have
    # fired earlier or on an otherwise unresolved/quiet window.
    combined = min(
        (v for v in (spaced, soft) if v), key=lambda v: v.frames, default=original
    )
    return Tail(
        closed_at, n, original, spaced or original, soft or original, combined, between
    )


def _signal(wave, seq):
    # _wave validates exact S16. Sum of squares fits in 41 integral bits,
    # so f64 summation and a final f32 round match dsp::frame_rms.
    require(not wave.flags.writeable and wave.size == len(seq) * timing.F, "ft58v_pcm")
    require(all(v == native_score(v) for tick in seq for v in tick), "ft58v_precision")
    blocks = wave.reshape(-1, timing.F)
    levels = np.sqrt(np.square(blocks, dtype=np.float64).mean(axis=1)).astype("<f4")
    return [(tick.vad, float(rms)) for tick, rms in zip(seq, levels, strict=True)]


def _bound(root, cases, views, frames):
    # transfer_reads.load and transfer_acoustics.load authenticate the
    # archives. Rebind the actual arguments, including every unused vote.
    require(isinstance(root, Path) and root.is_absolute(), "ft58v_root")
    bank.stage.private(root, folder=True)
    evidence = timing.align(cases, views, frames)
    index, _ = bank._sealed(root / bank.FOLDER, INVENTORY)
    require(
        index["ledger"] == bank._ledger(cases)
        and index["files"]["columns.json"] == sha(encode(views))
        and index["files"]["scores.json"]
        == sha(encode(dict(scores=[[f.vad for f in seq] for seq in frames.values()]))),
        "ft58v_binding",
    )
    return evidence


def align(root: Path, cases, views, frames) -> dict[str, list[Tail | None]]:
    """One row per scheduled wave per profile. Missing and unclosed yield None."""
    try:
        evidence = _bound(root, cases, views, frames)
        result = {name: [] for name in timing.PRESETS}
        for i, (key, case) in enumerate(cases.items()):
            wave = bank._wave(root, case)
            signal = _signal(wave, frames[key])
            for name, column in result.items():
                parts = views[name][i]
                require(
                    all(sha(wave[p["start"] : p["end"]]) == p["key"] for p in parts),
                    "ft58v_interval",
                )
                event = evidence[name][i]
                row = None
                if event is not None and event.closed_at is not None:
                    row = _observe(signal, parts[0]["end"] // timing.F, event.closed_at)
                column.append(row)
        return result
    except (OSError, *BAD):
        raise Invalid("ft58v_inputs") from None


def _counts(rows, policy, complete, early):
    votes = {i: getattr(row, policy) for i, row in rows.items()}
    quiet = {i for i, v in votes.items() if v.state == "quiet"}
    continued = {i for i, v in votes.items() if v.state == "continued"}
    removed = {i for i in continued if rows[i].original.state == "quiet"}

    def hist(state):
        return dict(Counter(str(v.frames) for v in votes.values() if v.state == state))

    return dict(
        quiet=len(quiet),
        complete_quiet=len(quiet & complete),
        missing_end_quiet=len(quiet & early),
        continued=len(continued),
        unknown=len(rows) - len(continued) - len(quiet),
        reasons=dict(Counter(v.reason for v in votes.values())),
        continued_at=hist("continued"),
        unknown_at=hist("unknown"),
        quiet_to_continued=len(removed),
        complete_quiet_to_continued=len(removed & complete),
        missing_end_quiet_to_continued=len(removed & early),
        unknown_to_continued=sum(
            rows[i].original.state == "unknown" for i in continued
        ),
        earlier_continued=sum(
            rows[i].original.state == "continued"
            and votes[i].frames < rows[i].original.frames
            for i in continued
        ),
    )


def _stats(cases, column, tails):
    def group(ids):
        first = {i for i in ids if column[i]}
        closed = {i for i in first if tails[i] is not None}
        rows = {i: tails[i] for i in sorted(closed)}
        cap = sum(
            column[i][0]["end"] - column[i][0]["start"] == bank.voice._LIMIT * timing.F
            for i in first - closed
        )
        late = {i for i in closed if column[i][0]["start"] > cases[i]["onset"]}
        early = {i for i in closed if column[i][0]["end"] < cases[i]["end"]}
        complete = closed - late - early
        return dict(
            n=len(ids),
            absent=len(ids - first),
            unclosed_cap=cap,
            unclosed_eof=len(first - closed) - cap,
            closed=len(rows),
            complete_closed=len(complete),
            late_start_closed=len(late),
            missing_end_closed=len(early),
            decision_before_render_end=sum(
                tails[i].closed_at * timing.F < cases[i]["end"] for i in early
            ),
            short_tail=sum(t.available < TAIL for t in rows.values()),
            between=dict(
                any_voice=sum(t.between.voiced > 0 for t in rows.values()),
                adjacent=sum(t.between.adjacent for t in rows.values()),
                adjacent_with_quiet_tail=sum(
                    t.between.adjacent and t.original.state == "quiet"
                    for t in rows.values()
                ),
                two_of_three_only=sum(
                    t.between.two_of_three and not t.between.adjacent
                    for t in rows.values()
                ),
            ),
            **{k: _counts(rows, k, complete, early) for k in POLICIES},
        )

    ids = set(range(len(cases)))
    controls = {i for i in ids if not cases[i]["request"]}
    return dict(
        all=group(ids),
        request=group(ids - controls),
        control=group(controls),
        withdrawal=group({i for i in controls if cases[i]["control"] == "withdrawal"}),
        risk_prefix=group({i for i in controls if risk_prefix(cases[i])}),
        off_literal=group(
            {
                i
                for i in ids
                if cases[i]["cohort"] == "reference" and cases[i]["goal"] == "f02"
            }
        ),
        by_split={
            s: group({i for i in ids if cases[i]["split"] == s}) for s in bank.fj.SPLITS
        },
    )


def report(root: Path, cases, views, frames) -> dict:
    """Aggregate the scheduled waves. All quiet verdicts cost 24 new frames.

    Other histograms count new 80 ms frames. Missing and unresolved first
    clips have no monitor. Coverage of both boundaries is complete, and
    the withdrawal and risk-prefix groups overlap.
    """
    tails = align(root, cases, views, frames)
    rows = list(cases.values())
    return dict(
        schema="nexa-synthetic-ft58v-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        prediction="audio_time_only",
        inventory=INVENTORY,
        columns=sha(encode(views)),
        frames=sha(encode(frames)),
        tails=sha(encode(tails)),
        settings=dict(timing.PRESETS),
        frame_ms=timing.MS,
        tail_frames=TAIL,
        origin="closed_at",
        vad=VAD,
        min_rms=MIN_RMS,
        soft_vad=SOFT_VAD,
        soft_rms=SOFT_RMS,
        views={
            name: _stats(rows, views[name], column) for name, column in tails.items()
        },
    )

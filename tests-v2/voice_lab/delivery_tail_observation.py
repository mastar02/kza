"""FT66-T. Acoustic estimate at *native* FJ2 endpoints, never a tail RPC.

At fd2013b4 runtime.rs:2668-2712,2919-2942 the recording includes the
closing frame. For a uniquely located frame-aligned Command or MultiRateWake
the next frame is the first new observation. Replay only the original rule
on the continuous BA1 WAV and the authenticated, per-frame BA14/FT57-B VAD.
One bit from the closing frame can veto. Quiet requires 24 NEW frames.
No padding, later clips, other endpoint decisions or reader results enter it.

reply is the raw linked tail_end state, even if the FJ2 label is expired.
not_requested and unfinished have no tail_end, error has no state, and
unspecified is an actual state. No command means no estimate or query.
Neither the private endpoint timer, actual gaps, masking nor validity at a
hypothetical later lookup can be recovered. Session and frame warnings
concern a whole run, not necessarily its tail. Never feed this estimate back
to Brain. Positions are zero-based in the complete FJ1 matrix, not by batch.
"""

from collections import Counter
from pathlib import Path
from typing import NamedTuple

import causal_transfer as bank
import delivery_bank as native
import delivery_echo as echo
import delivery_reads as offline
import delivery_signals as signals
from experiment import require
from hybrid_run import encode, sha
import journey_clock as clock
import journey_inputs as journey
import journey_pair as pair
import journey_run as run
import journey_signal as signal
import transfer_acoustics as acoustic
from transfer_pass import INVENTORY
from transfer_timing import F
import transfer_veto as veto

_STATES = ("unspecified", "quiet", "continued")
_LABELS = {
    "absent": ("not_required", "missing"),
    "not_requested": ("not_required", "missing"),
    "unfinished": ("incomplete",),
    "error": ("error", "expired"),
    "unspecified": ("unknown", "expired"),
    "quiet": ("quiet", "expired"),
    "continued": ("continued", "expired"),
}
_REASONS = {
    "absent": ("absent",),
    "unknown": ("eof", "digital_blank", "final_voice"),
    "quiet": ("quiet",),
    "continued": ("adjacent",),
}


class Observation(NamedTuple):
    position: int
    cohort: str
    goal: str | None
    split: str
    kind: int | None
    leading_cut: bool | None
    estimate: str
    reason: str
    frames: int
    reply: str
    label: str
    frames_complete: bool
    playback_blocked: bool
    session_ok: bool

    def valid(self, index):
        if not (
            type(self.position) is int
            and self.position == index
            and self.split in ("tune", "guard", "holdout")
            and self.label in _LABELS[self.reply]
            and self.reason in _REASONS[self.estimate]
            and type(self.frames) is int
            and all(
                type(v) is bool
                for v in (self.frames_complete, self.playback_blocked, self.session_ok)
            )
        ):
            return False
        if self.kind is None:
            return (
                self.reply == self.estimate == "absent"
                and self.leading_cut is None
                and self.frames == 0
            )
        if (
            type(self.kind) is not int
            or self.kind not in (1, 5)
            or type(self.leading_cut) is not bool
            or "absent" in (self.reply, self.estimate)
        ):
            return False
        if self.reason == "adjacent":
            return 1 <= self.frames <= veto.TAIL
        if self.reason == "eof":
            return 0 <= self.frames < veto.TAIL
        return self.frames == veto.TAIL


def _frames(root, cases):
    # Equivalent to the VAD binding in transfer_veto._bound, without opening
    # any ASR pass or choosing one of the short/pause segmentations.
    frames = acoustic.load(root)
    index, _ = bank._sealed(root / bank.FOLDER, INVENTORY)
    require(
        list(frames) == list(cases)
        and index["ledger"] == bank._ledger(cases)
        and index["files"]["scores.json"]
        == sha(encode(dict(scores=[[f.vad for f in seq] for seq in frames.values()]))),
        "ft66t_vad",
    )
    return frames


def _estimate(wave, seq, entry):
    begin, end = entry["begin"], entry["end"]
    require(
        type(begin) is type(end) is int
        and 0 <= begin < end <= wave.size
        and begin % F == end % F == 0
        and sha(wave[begin:end]) == entry["key"],
        "ft66t_interval",
    )
    k = end // F
    return veto._observe(veto._signal(wave, seq), k, k).original


def _reply(records):
    if not records["tail"]:
        return "not_requested"
    if not records["tail_end"]:
        return "unfinished"
    body = records["tail_end"][0][1]["body"]
    return "error" if body["error"] is not None else _STATES[body["state"]]


def _row(root, i, case, row, entry, history, item, seq):
    # Re-read the signed trace: the echo payload deliberately coalesces
    # omitted requests and Unspecified. Neither may become measured quiet.
    require(
        encode(row["case"]) == encode(history["condition"])
        and row["case"]["id"] == case["id"]
        and history["bits"]["command"] is (entry is not None)
        and (item is None) == (entry is None)
        and len(seq) * F == case["samples"],
        "ft66t_join",
    )
    signal.capture(case, row["audio"], set())
    desk = row["audio"]["rooms"][0]
    checked = clock.check(case, row)
    label = checked["tail"]
    records = clock._events(row, set(), set())
    require(
        label == history["labels"]["tail"]
        and label != "unbound"
        and len(records["publication"]) == int(entry is not None),
        "ft66t_binding",
    )
    if entry is None:
        require(not records["tail"] and not records["tail_end"], "ft66t_orphan")
        kind = cut = None
        reply = "absent"
        result = veto.Verdict("absent", 0, "absent")
    else:
        pub = records["publication"][0][1]["body"]
        kind, cut = entry["kind"], entry["leading_cut"]
        require(
            type(kind) is int
            and kind in (1, 5)
            and pub["kind"] == kind
            and pub["room"] == "escritorio"
            and pub["rate"] == 16000
            and pub["pcm_sha256"] == entry["key"]
            and type(pub["samples"]) is int
            and 0 < pub["samples"] == entry["end"] - entry["begin"] <= 112000
            and type(cut) is type(entry["ambiguous"]) is bool
            and pub["leading_speech_cut"] is cut
            and pub["ambiguous"] is entry["ambiguous"]
            and item["trace"]["tail"] == label,
            "ft66t_publication",
        )
        reply = _reply(records)
        result = _estimate(bank._wave(root, case), seq, entry)
    return Observation(
        i,
        case["cohort"],
        case["goal"],
        case["split"],
        kind,
        cut,
        result.state,
        result.reason,
        result.frames,
        reply,
        label,
        desk["frames_complete"],
        desk["playback_blocked_frames"] > 0,
        checked["session_ok"],
    )


def load(root: Path) -> tuple[Observation, ...]:
    """Bind all 16 FJ2 batches to the original 1,204-case BA1 order."""
    with run._evidence():
        cases, ledger, history, items = echo.load(root)
        require(
            len(cases) == 1204
            and list(cases) == list(ledger) == list(history) == list(items)
            and sha(encode(list(items.items()))) == signals.ITEMS,
            "ft66t_echo",
        )
        frames = _frames(root, cases)
        positions = {key: i for i, key in enumerate(cases)}
        results = {}
        for group, (arm, _, _, _) in zip(
            native._plan(offline.SPECS), native._GROUPS, strict=True
        ):
            for n, (label, pin) in enumerate(group):
                _, rows, asr, idx = run.verified(
                    root, root / ("fj1-" + label), pin, cases
                )
                origin, batch = pair._origin(idx, asr)
                options = dict(journey.DEFAULTS, arm=arm, batch=n)
                require(
                    origin["binary"] == native.BINARY
                    and batch == n
                    and idx["binary"]["test"] == journey.TEST
                    and encode(idx["options"]) == encode(options)
                    and encode([row["case"] for row in rows])
                    == encode(journey.schedule(cases, options)),
                    "ft66t_schedule",
                )
                for row in rows:
                    k = row["case"]["id"]
                    require(k not in results, "ft66t_duplicate")
                    results[k] = _row(
                        root,
                        positions[k],
                        cases[k],
                        row,
                        ledger[k],
                        history[k],
                        items[k],
                        frames[k],
                    )
        require(results.keys() == cases.keys(), "ft66t_coverage")
        return tuple(results[k] for k in cases)


def _cell(rows):
    pairs = Counter((r.reply, r.estimate) for r in rows)
    return dict(
        waves=len(rows),
        delivered=sum(r.kind is not None for r in rows),
        requested=sum(r.reply not in ("absent", "not_requested") for r in rows),
        tail_end=sum(r.reply in (*_STATES, "error") for r in rows),
        state_replies=sum(r.reply in _STATES for r in rows),
        matched_determinate=sum(pairs[s, s] for s in _STATES[1:]),
        opposite=pairs["quiet", "continued"] + pairs["continued", "quiet"],
        reply_only=sum(pairs[s, "unknown"] for s in _STATES[1:]),
        estimate_only=sum(pairs["unspecified", s] for s in _STATES[1:]),
        both_unresolved=pairs["unspecified", "unknown"],
        reply_by_estimate={s: {t: pairs[s, t] for t in _REASONS} for s in _LABELS},
        labels=dict(Counter(r.label for r in rows)),
        reasons=dict(Counter(r.reason for r in rows)),
    )


def report(inputs: tuple[Observation, ...]) -> dict:
    """Count each wave once per group. Unknown/unknown never earns agreement.

    The five comparison counts partition actual state replies. reply_only
    means the estimate lacked a definite state. estimate_only means a real
    Unspecified reply, never an omitted, broken or unfinished request.
    """
    with run._evidence():
        require(
            type(inputs) is tuple
            and len(inputs) == 1204
            and all(type(r) is Observation and r.valid(i) for i, r in enumerate(inputs))
            and Counter(r.cohort for r in inputs) == bank.COHORTS
            and Counter(r.cohort for r in inputs if r.kind is not None)
            == {arm: n for arm, _, _, n in native._GROUPS},
            "ft66t_population",
        )

        def select(fn):
            return [r.position for r in inputs if fn(r)]

        positions = dict(
            all=list(range(len(inputs))),
            request=select(lambda r: r.cohort != "control"),
            control=select(lambda r: r.cohort == "control"),
            reference=select(lambda r: r.cohort == "reference"),
            variant=select(lambda r: r.cohort == "variant"),
            f02_literal=select(lambda r: r.cohort == "reference" and r.goal == "f02"),
            f11=select(lambda r: r.goal == "f11"),
            holdout=select(lambda r: r.split == "holdout"),
            holdout_request=select(
                lambda r: r.split == "holdout" and r.cohort != "control"
            ),
            holdout_control=select(
                lambda r: r.split == "holdout" and r.cohort == "control"
            ),
            primary=select(lambda r: r.kind == 1),
            secondary=select(lambda r: r.kind == 5),
            leading_cut=select(lambda r: r.leading_cut is True),
            no_cut_flag=select(lambda r: r.leading_cut is False),
        )
        require(
            len(positions["f02_literal"]) == 6
            and len(positions["f11"]) == 8
            and len(positions["holdout"]) == 280,
            "ft66t_strata",
        )
        exceptions = dict(
            quiet_reply_continued_estimate=select(
                lambda r: r.reply == "quiet" and r.estimate == "continued"
            ),
            continued_reply_quiet_estimate=select(
                lambda r: r.reply == "continued" and r.estimate == "quiet"
            ),
            reply_only=select(
                lambda r: r.reply in _STATES[1:] and r.estimate == "unknown"
            ),
            estimate_only=select(
                lambda r: r.reply == "unspecified" and r.estimate in _STATES[1:]
            ),
            unknown_estimate=select(lambda r: r.estimate == "unknown"),
            unspecified_reply=select(lambda r: r.reply == "unspecified"),
            unfinished=select(lambda r: r.reply == "unfinished"),
            error=select(lambda r: r.reply == "error"),
            expired=select(lambda r: r.label == "expired"),
            desk_incomplete=select(lambda r: not r.frames_complete),
            playback_blocked=select(lambda r: r.playback_blocked),
            session_warning=select(lambda r: not r.session_ok),
        )
        return dict(
            synthetic_only=True,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            independent_validation=False,
            estimate_is_rpc=False,
            frame_ms=80,
            window_frames=veto.TAIL,
            groups={g: _cell([inputs[i] for i in ids]) for g, ids in positions.items()},
            positions={g: positions[g] for g in ("f02_literal", "f11", "holdout")},
            unrequested={
                s: select(lambda r: r.reply == "not_requested" and r.estimate == s)
                for s in ("unknown", "quiet", "continued")
            },
            exceptions=exceptions,
        )

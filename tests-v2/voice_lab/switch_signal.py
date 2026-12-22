"""FJ628. First command, client and server evidence for a sealed IN614 case.

The caller authenticates the complete bank and transport, preserving the order
of journey_join.join. A single joins list cannot establish global call identity.
Here rpc_paired describes that first transport attempt. read additionally binds
it to the first command PCM and requires completion before any decision. A
paired empty read incurs all deletions. Without read the WER counters contribute
nothing. name_present is anywhere, initial_name is at the start. Shadow agreement
requires two nonempty normalized readings and is independent of the reference.
shadow records raw presence, shadow_exact compares it to the script even when
the primary is unavailable.

begin, end (exclusive) and losses are samples, only defined when unique.
absent describes an unlocatable publication. No command has no crop category.
complete adds the FJ1 signal requirements, including stability of all attempts.
A complete signal can be a control. Combine separately with switch_effects.
"""

from collections import defaultdict
from pathlib import Path

import journey_crops as crops
import journey_join as rpc
import journey_signal as signal
import measure
import profile_stage as storage
import switch_challenge_bank as bank
import switch_effects as effects
import switch_journey as runner
from experiment import Invalid, require
from hybrid_run import encode


def _tracks(root, case):
    """Bind the exact marks to bank A before opening even an undelivered WAV."""
    require(isinstance(root, Path), "fj628_root")
    folder = root / runner.FOLDER
    bank._paths(root, folder)
    storage.private(folder, folder=True)
    manifest = storage.locked(folder / "manifest.jsonl", runner.BANK).splitlines(
        keepends=True
    )
    item = 24 * case["voice_index"] + case["item"]
    index = item * len(bank.PROFILES) + bank.PROFILES.index(case["profile"])
    require(len(manifest) == 384 and manifest[index] == encode(case), "fj628_slot")
    raw = storage.locked(folder / (case["id"] + ".wav"), case["sha256"])
    bank.ba._check_wav(case, raw)
    return crops._decode(raw, case["samples"], "solo")


def _links(view, joins):
    """Check local ordering and shape without guessing a server response."""
    attempts = rpc._trace(view, defaultdict(list))
    require(type(joins) is list and len(joins) == len(attempts), "fj628_calls")
    starts, completed = {}, {}
    for link, attempt in zip(joins, attempts, strict=True):
        require(
            type(link) is dict
            and link.keys() == attempt.result().keys()
            and type(link["start"]) is int
            and link["start"] == attempt.start
            and type(link["finish"]) is type(attempt.finish)
            and link["finish"] == attempt.finish,
            "fj628_order",
        )
        call, reasons = link["call"], link["reasons"]
        require(
            (call is None or rpc._uint(call))
            and type(reasons) is list
            and all(type(r) is str and r for r in reasons)
            and reasons[: len(attempt.reasons)] == attempt.reasons
            and link["paired"] is (call is not None and attempt.reply is not None)
            and link["paired"] is (not reasons),
            "fj628_pair",
        )
        if call is not None:
            starts[attempt.start] = call
        if link["paired"]:
            completed[attempt.finish] = call
    require(len(set(starts.values())) == len(starts), "fj628_pair")
    # As in journey_join._order, only a completed success gives a lower
    # bound for subsequent arrivals. Concurrent clients can arrive reversed.
    floor = -1
    for i in range(len(view["events"])):
        if i in starts:
            require(starts[i] > floor, "fj628_order")
        if i in completed:
            floor = max(floor, completed[i])


def _metrics(case, view, joins, tracks):
    events = view["events"]
    intervals = crops._intervals(case, view, tracks)
    require(
        all(
            type(events[i]["body"]["kind"]) is int
            and events[i]["body"]["kind"] in range(1, 6)
            for i in intervals
        ),
        "fj628_kind",
    )
    a = signal._check(case, view, joins, lambda: intervals, lambda: tracks)
    first = next(
        (i for i in intervals if events[i]["body"]["kind"] in signal.COMMANDS), None
    )
    decision = next(
        (
            i
            for i, e in enumerate(events)
            if e["event"] == "turn" and "admitted" in e["body"]["value"]
        ),
        len(events),
    )
    interval = intervals.get(first, {})
    status = interval.get("status")
    pub = events[first]["body"] if first is not None else {}
    sent, returned, _ = effects._client(view, (first, pub) if pub else None, decision)
    read = a["primary_read"] if returned else None
    primary = measure.words(events[joins[0]["finish"]]["body"]["text"]) if read else []
    witness = measure.words(pub.get("shadow", ""))
    comparable = bool(primary and witness)
    return dict(
        command=a["command"],
        command_n=a["command_n"],
        desk=a["desk"],
        stable=a["stable"],
        coverage=a["coverage"],
        complete=returned and a["complete"],
        ambiguous=a["ambiguous"],
        cut="leading_speech_cut" in a["reasons"],
        unique=status == "unique",
        absent=status == "absent",
        unaligned=status == "unaligned",
        ambiguous_crop=status == "ambiguous",
        begin=interval.get("begin") or 0,
        end=interval.get("end") or 0,
        leading_lost=interval.get("leading_lost") or 0,
        trailing_lost=interval.get("trailing_lost") or 0,
        onset_lost="onset_lost" in a["reasons"],
        end_lost="end_lost" in a["reasons"],
        calls=a["calls"],
        asr_request=sent,
        asr_returned=returned,
        rpc_paired=bool(joins and joins[0]["paired"]),
        read=read is not None,
        asr_ok=returned and a["asr_ok"],
        empty=read["empty"] if read else False,
        exact=read["exact"] if read else False,
        initial_name=read["initial_name"] if read else False,
        name_present="nexa" in primary,
        negation_lost=read["negation_lost"] if read else False,
        cancel_lost=read["cancel_lost"] if read else False,
        reference_words=read["words"] if read else 0,
        word_errors=read["edits"] if read else 0,
        shadow=a["shadow"],
        shadow_comparable=comparable,
        shadow_agree=comparable and witness == primary,
        shadow_exact=witness == measure.words(case["text"]),
    )


def assess(root: Path, case: dict, row: dict, joins: list) -> dict:
    """Return closed boolean and integer signal metrics without granting credit."""
    try:
        _, view = effects._bind(case, row)
        _links(view, joins)
        return _metrics(case, view, joins, _tracks(root, case))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        RuntimeError,
        OverflowError,
    ):
        raise Invalid("fj628_input") from None

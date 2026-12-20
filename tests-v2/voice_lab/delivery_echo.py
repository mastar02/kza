"""FT63-I. Reconstruct only the first synthetic FJ2 command, in sealed BA1 order.

None means no publication. A trace with nonempty unrepresentable is the whole
item, never a partial fixture. Strip trace before submitting any other item.
The original simulation's subscriber, model, timings and receipts do not grant
permission. This module neither starts a reader nor persists any hypothesis.

The bridge starts its monotonic trace immediately before sampling TestClock.
Origin plus elapsed microseconds therefore estimates reception on the shifted
civil clock, not an internal gate, wake, ASR or dispatch instant. Subtract the
translated stamp first, then floor to ms. Preserve missing stamps as None.
A negative sub-ms residue is flagged, never rounded into fresh evidence.

Use the event order of the bound turn, not transcript content. Only uniquely
joined COMMAND calls ending before that turn may supply a second reading.
The trace distinguishes ordinary and left-padded retries, exact text changes
and delayed private comparisons. These last calls never enter the script.
Tail describes the original linked RPC, not silence inferred from a clip.
"""

import math
from pathlib import Path
import struct

import delivery_bank as bank
import delivery_native as native
import delivery_reads as offline
import delivery_replay as replay
from experiment import require
from hybrid_run import encode
import journey_clock as clock
import journey_inputs as inputs
import journey_join as transport
import journey_pair as pair
import journey_reasons as reasons
import journey_run as run

_PUBLICATION = set(
    "id room kind capture_epoch rate captured_ms bound_ms test_captured_ms "
    "test_bound_ms pcm_sha256 samples wake rms solo ambiguous leading_speech_cut "
    "continues parent shadow shadow_ms".split()
)
_STATES = ("unknown", "quiet", "continued")
_PAD = {0: "same", 2560: "pad160", 5120: "pad320"}


def _f32(value, low=-math.inf, high=math.inf):
    require(
        type(value) is float and math.isfinite(value) and low <= value <= high,
        "ft63i_number",
    )
    rounded = struct.unpack("<f", struct.pack("<f", value))[0]
    require(math.isfinite(rounded), "ft63i_precision")
    return rounded


def _read(body):
    # The transport has compared the actual protobuf bits with the server.
    # Retain those bits even for a shorter decimal spelling in the Rust log.
    require(native._valid_text(body["text"]), "ft63i_text")
    return dict(
        text=body["text"],
        avg_logprob=_f32(body["avg_logprob"], high=0),
        compression_ratio=_f32(body["compression_ratio"], low=0),
        no_speech_prob=_f32(body["no_speech_prob"], 0, 1),
    )


def _age(row, event, name, issues):
    stamp = event["body"]["test_captured_ms" if name == "capture" else "test_bound_ms"]
    if stamp == 0:
        return None
    delta = 1000 * (row["origin_ms"] - stamp) + event["us"]
    require(delta > -1000 and stamp <= row["end_ms"], "ft63i_future")
    if delta < 0:
        issues.add("future_" + name + "_sub_ms")
        return None
    return delta // 1000


def _reads(row, joined, pub, turn_index, issues):
    events = row["events"]
    reads, post = [], 0
    retry = "none"
    for i, attempt in enumerate(joined):
        start, end = attempt["start"], attempt["finish"]
        read = _read(events[end]["body"])
        if i:
            # native._first checks every original byte, both legal padding
            # amounts, the post-turn delay, order and maximum attempt counts.
            if turn_index is not None and start > turn_index:
                post += 1
                continue
            # Turns arrive asynchronously. A delayed notification cannot
            # turn a later private comparison into another command result.
            if (
                turn_index is None
                or turn_index < end
                or row["origin_ms"] + events[end]["us"] // 1000
                > events[turn_index]["body"]["emitted_ms"]
            ):
                retry = "unplaced"
                issues.add("unplaced_reread")
                continue
            retry = _PAD[events[start]["body"]["samples"] - pub["samples"]]
        reads.append(read)
    require(1 <= len(reads) <= 2, "ft63i_attempts")
    return reads, retry, post


def _item(root, case, row, joined, entry, baseline, primary):
    require(
        encode(row["case"]) == encode(baseline["condition"])
        and row["case"]["id"] == case["id"]
        and baseline["bits"]["command"] is (entry is not None),
        "ft63i_case",
    )
    literal = native._first(root, case, row, joined, entry)
    events = row["events"]
    if entry is None:
        require(
            literal is None
            and not baseline["decisions"]
            and not any(e["event"] in ("tail", "tail_end") for e in events),
            "ft63i_no_command",
        )
        return None
    session, flags, issues = set(), set(), set()
    clock._session(row, session)
    records = clock._events(row, session, flags)
    require(not flags and len(records["publication"]) == 1, "ft63i_events")
    index, event = records["publication"][0]
    pub = event["body"]
    require(
        pub.keys() == _PUBLICATION
        and type(pub["parent"]) is str
        and type(pub["continues"]) is bool
        and type(pub["solo"]) is bool
        and type(pub["shadow"]) is str
        and "\0" not in pub["shadow"]
        and len(pub["shadow"].encode()) <= 8192
        and type(pub["shadow_ms"]) is int
        and 0 <= pub["shadow_ms"] < 2**32
        and 0 < pub["samples"] == entry["end"] - entry["begin"] <= 112000
        and literal == primary[entry["key"]]["text"],
        "ft63i_publication",
    )
    # Clock binding verifies BOTH native/test stamp translations, including
    # zero sentinels, and the order, room, kind and identifier of the turn.
    _, turn = clock._bind(row, records, flags, session)
    require(
        flags
        <= {"no_turn", "missing_captured_ms", "missing_bound_ms", "source_outside_run"}
        and encode([reasons._decision(turn["value"])] if turn else [])
        == encode(baseline["decisions"]),
        "ft63i_turn",
    )
    tail, _ = clock._tail(records, turn, required=False)
    observed = baseline["labels"]["tail"]
    require(
        tail != "unbound"
        and (tail == observed or (tail == "not_required" and observed == "missing")),
        "ft63i_tail",
    )
    if tail not in (*_STATES, "not_required"):
        issues.add("tail_" + tail)
    if session:
        issues.add("session")
    if "source_outside_run" in flags:
        issues.add("source_outside_run")
    if pub["continues"]:
        issues.add("continuation")
    if pub["parent"]:
        issues.add("parent")
    age = _age(row, event, "capture", issues)
    bound = _age(row, event, "bound", issues)
    turn_index = records["turn"][0][0] if turn else None
    reads, retry, post = _reads(row, joined, pub, turn_index, issues)
    trace = dict(
        tail=observed,
        prior_publications=sum(e["event"] == "publication" for e in events[:index]),
        live_reread=retry,
        post_turn_reads=post,
        reread_differs=reads[0]["text"] != reads[1]["text"]
        if len(reads) == 2
        else None,
        clock_estimated=True,
        missing_capture=pub["test_captured_ms"] == 0,
        missing_bound=pub["test_bound_ms"] == 0,
        without_turn=turn is None,
        unrepresentable=sorted(issues),
    )
    payload = dict(
        kind=pub["kind"],
        score=_f32(pub["wake"], 0, 1),
        solo=pub["solo"],
        ambiguous=pub["ambiguous"],
        leading_speech_cut=pub["leading_speech_cut"],
        rms=_f32(pub["rms"], 0, 1),
        samples=pub["samples"],
        shadow=pub["shadow"],
        command_tail=tail if tail in _STATES else "unknown",
        age_ms=age,
        bound_age_ms=bound,
        reads=reads,
    )
    return dict(trace=trace) if issues else dict(payload, trace=trace)


def _items(root, cases, ledger, baseline, primary):
    items = {}
    for group, (arm, _, _, expected) in zip(
        bank._plan(offline.SPECS), bank._GROUPS, strict=True
    ):
        count = 0
        for n, (label, pin) in enumerate(group):
            _, rows, asr, idx = run.verified(root, root / ("fj1-" + label), pin, cases)
            origin, batch = pair._origin(idx, asr)
            options = dict(inputs.DEFAULTS, arm=arm, batch=n)
            require(
                origin["binary"] == bank.BINARY
                and batch == n
                and idx["binary"]["test"] == inputs.TEST
                and encode(idx["options"]) == encode(options)
                and encode([r["case"] for r in rows])
                == encode(inputs.schedule(cases, options)),
                "ft63i_schedule",
            )
            for row, joined in zip(rows, transport.join(rows, asr), strict=True):
                key = row["case"]["id"]
                require(key not in items, "ft63i_duplicate")
                items[key] = _item(
                    root, cases[key], row, joined, ledger[key], baseline[key], primary
                )
                count += items[key] is not None
        require(count == expected, "ft63i_count")
    require(items.keys() == cases.keys(), "ft63i_ids")
    return {key: items[key] for key in cases}


def load(root: Path):
    """Return authenticated cases, ledger, baseline and ordered BA1 echoes."""
    require(isinstance(root, Path), "ft63i_root")
    with run._evidence():
        version = replay._digest(offline._source())
        # The public alternative-reader API requires at least one alternative.
        # This internal path keeps all FT59-I checks, but needs only Turbo.
        cases, ledger, baseline, readers = replay._load(root, {})
        primary = readers["turbo"][0]
        require(
            len(cases) == 1204
            and list(cases) == list(ledger) == list(baseline)
            and replay._digest(ledger) == replay.LEDGER
            and replay._digest(baseline) == offline.BASELINE
            and readers["turbo"][1] == primary
            and replay._digest({k: v["text"] for k, v in primary.items()})
            == replay.ORIGINAL,
            "ft63i_seals",
        )
        items = _items(root, cases, ledger, baseline, primary)
        require(version == replay._digest(offline._source()), "ft63i_drift")
        return cases, ledger, baseline, items

"""FT59-T. Recover the first unpadded Turbo reply from sealed synthetic FJ2 RPCs.

Every input must be from the same FT59-A campaign. The first reply stays
literal, even when empty. Later live or private padded calls are checked for
provenance only. Neither a reference, a shadow nor a retry supplies text.
"""

from pathlib import Path

import delivery_bank as bank
import delivery_reads
from experiment import require
from hybrid_run import encode, sha
import journey_crops as crops
import journey_inputs as inputs
import journey_join
import journey_pair as pair
import journey_run as run
import journey_signal as signal
import transfer_score
from voice_design_words import _valid_text

SPECS_SHA256 = sha(encode(delivery_reads.SPECS))
_READ_FLAGS = {
    "empty_asr",
    "word_errors",
    "negation_lost",
    "cancel_lost",
    "padded_reread",
    "post_turn_padding",
}


def _first(root, case, row, joins, entry):
    events = row["events"]
    commands = []
    for i, event in enumerate(events):
        if event["event"] == "publication":
            kind = event["body"]["kind"]
            require(type(kind) is int and kind in (1, 2, 3, 5), "ft59t_kind")
            if kind in (1, 5):
                commands.append(i)
    if entry is None:
        require(not commands and not joins, "ft59t_unsolicited")
        return None
    require(type(entry) is dict and len(commands) == 1 and joins, "ft59t_delivery")
    index = commands[0]
    pub = events[index]["body"]
    tracks = crops._tracks(root, case, "solo")
    intervals = crops._intervals(case, row, tracks)
    span = intervals[index]
    require(
        span["status"] == "unique"
        and pub["room"] == case["room"] == "escritorio"
        and type(pub["leading_speech_cut"]) is type(pub["ambiguous"]) is bool
        and encode(entry)
        == encode(
            dict(
                key=pub["pcm_sha256"],
                kind=pub["kind"],
                begin=span["begin"],
                end=span["end"],
                complete=span["complete"],
                leading_cut=pub["leading_speech_cut"],
                ambiguous=pub["ambiguous"],
            )
        ),
        "ft59t_interval",
    )

    # A unique pairing is required for every RPC, including the ones that
    # will never supply a text. Do not match concurrent calls by arrival time.
    previous = index
    for attempt in joins:
        start, end = attempt["start"], attempt["finish"]
        require(
            attempt["paired"]
            and previous < start < end
            and events[previous]["us"] <= events[start]["us"] <= events[end]["us"]
            and _valid_text(events[end]["body"]["text"]),
            "ft59t_rpc",
        )
        previous = end
    finish = joins[0]["finish"]
    require(
        not any(
            e["event"] == "turn"
            and e["body"]["id"] == pub["id"]
            and "admitted" in e["body"]["value"]
            for e in events[:finish]
        ),
        "ft59t_late",
    )
    # Reuse FJ1's exact identity, padding, turn boundary and retry limits.
    # A valid empty result sets asr_ok=False, as do binding failures. Only
    # lexical observations and checked extra views may accompany a first read.
    flags = set()
    first, ok = signal._reading(
        lambda: tracks, case, row, intervals, joins, index, pub, flags
    )
    require(
        first is not None and (ok or first["empty"]) and flags <= _READ_FLAGS,
        "ft59t_read",
    )
    return events[finish]["body"]["text"]


def load(root: Path, specs, cases, ledger) -> dict[str, str]:
    """Return one exact text per distinct published PCM, ordered by BA1 first use."""
    with run._evidence():
        plan = bank._plan(specs)
        require(sha(encode(specs)) == SPECS_SHA256, "ft59t_specs")
        canonical = transfer_score._cases(cases)
        require(
            encode(canonical) == encode(list(cases.values()))
            and type(ledger) is dict
            and list(ledger) == list(cases),
            "ft59t_inventory",
        )
        texts = {}
        for entries, (arm, _, _, expected) in zip(plan, bank._GROUPS, strict=True):
            count = 0
            for n, (label, pin) in enumerate(entries):
                _, rows, asr, idx = run.verified(
                    root, root / ("fj1-" + label), pin, cases
                )
                origin, batch = pair._origin(idx, asr)
                options = dict(inputs.DEFAULTS, arm=arm, batch=n)
                require(
                    origin["binary"] == bank.BINARY
                    and batch == n
                    and idx["binary"]["test"] == inputs.TEST
                    and idx["options"] == options
                    and [r["case"] for r in rows] == inputs.schedule(cases, options),
                    "ft59t_schedule",
                )
                # Server call indices start at zero again in each acquisition.
                for row, joined in zip(rows, journey_join.join(rows, asr), strict=True):
                    key = row["case"]["id"]
                    entry = ledger[key]
                    text = _first(root, cases[key], row, joined, entry)
                    if text is not None:
                        count += 1
                        require(
                            texts.setdefault(entry["key"], text) == text,
                            "ft59t_conflict",
                        )
            require(count == expected, "ft59t_count")
        return {e["key"]: texts[e["key"]] for e in ledger.values() if e is not None}

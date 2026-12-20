"""FT104-P. Match one successful synthetic_capture invocation in emission order.

Supply stderr alone or the complete, uncoloured libtest --nocapture stream
(stdout and stderr merged). The caller binds the log, build and events to the
same process. Only the launcher can establish identity for raw stderr or a
terse stream without the test name. Align before folding twins. Ordinals restart
at one per invocation. No ordinal, label or diagnostic can authorize a command.
"""

import json
import re

from experiment import require

# WakeDrop::report pairs accepted by drop_receipt.rs at 5d026945. A cause that
# occurs in multiple stages is valid only under the stages listed here.
_QUEUE = ("queue_closed", "queue_full")
_REASONS = {
    "capture": ("discontinuity",),
    "provisional": (
        "primary_active",
        "reserve_active",
        "playback_active",
        "echo_tail",
        "playback_state_error",
        "secondary_score_unavailable",
        "secondary_score_invalid",
        "interruption_active",
        "missing_frame_stamp",
        "follow_up_active",
        "primary_threshold_met",
        "primary_score_invalid",
        "missing_quiet_proof",
        "quiet_proof_invalid",
    ),
    "secondary_enqueue": _QUEUE,
    "recovery_enqueue": _QUEUE,
    "standby": ("reserve_expired",),
    "arbitration": ("claim_expired",),
    "secondary_verification": (
        "next_turn",
        "queue_closed",
        "verifier_disabled",
        "empty_text",
        "model_error",
        "missing_quiet_proof",
        "permit_closed",
        "permit_timeout",
        "worker_timeout",
        "worker_join_error",
        "model_lock_error",
    ),
    "secondary_publication": (
        "lab_secondary_yield",
        "lab_literal_veto",
        "lab_permit_expired",
        "quiet_proof_invalid",
        "playback_active",
        "playback_state_error",
    ),
    "publication": ("capture_epoch_closed", "no_subscribers"),
}
# Largest FT97 stream is VD86. Bound allocations before splitting or decoding.
_MAX_EVENTS = 1536
_MAX_DROPS = 256
_MAX_LINE = 32 * 1024
_MAX_LOG = 4 * 1024 * 1024
_START = b"test synthetic_capture ... "
_SLOW = b"test synthetic_capture has been running for over 60 seconds"
_OK = re.compile(
    rb"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; [0-9]+ filtered out"
    rb"; finished in [0-9]+(?:\.[0-9]+)?s"
)


def _lines(log, n):
    require(type(log) is bytes and 0 < len(log) <= _MAX_LOG, "ft104_size")
    require(
        log.endswith(b"\n") and n <= log.count(b"\n") <= n + 7,
        "ft104_lines",
    )
    lines = log[:-1].split(b"\n")
    require(all(len(line) <= _MAX_LINE for line in lines), "ft104_line_size")
    if lines[:2] == [b"", b"running 1 test"]:
        require(
            len(lines) >= n + 5 and lines[-1] == b"" and _OK.fullmatch(lines[-2]),
            "ft104_runner",
        )
        lines = lines[2:-2]
        # With --test-threads 1 libtest writes the test name without a newline
        # before the first receipt, then writes 'ok' alone after the last.
        if lines[0].startswith(_START):
            require(lines[-2:] == [b"ok", b""], "ft104_runner")
            lines = lines[:-2]
            require(lines, "ft104_lines")
            lines[0] = lines[0][len(_START) :]
        else:
            if lines[-1] == b".":
                lines = lines[:-1]
            else:
                require(lines[-2:] == [_START + b"ok", b""], "ft104_runner")
                lines = lines[:-2]
        if _SLOW in lines:
            lines.remove(_SLOW)
    require(len(lines) == n, "ft104_lines")
    return lines


def _unique(pairs):
    obj = dict(pairs)
    # None is invalid at every object position, including nested drops.
    return obj if len(obj) == len(pairs) else None


def _receipt(line):
    require(line.startswith(b"FT104 {") and line.endswith(b"}"), "ft104_marker")
    # The producer emits only ASCII identifiers, unsigned counts and structural
    # punctuation. Reject escapes and control characters even in valid JSON.
    require(re.fullmatch(rb'[a-z0-9_":{},\[\] ]+', line[6:]), "ft104_json")
    try:
        row = json.loads(line[6:], object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        row = None
    require(
        type(row) is dict and row.keys() == {"ordinal", "dropped", "drops"},
        "ft104_json",
    )
    return row


def parse(log: bytes, events: list[dict]) -> list[list[tuple[str, str]]]:
    """Return ordered, closed (stage, cause) pairs, including repetitions."""
    require(type(events) is list and 1 <= len(events) <= _MAX_EVENTS, "ft104_events")
    result = []
    for i, (line, event) in enumerate(
        zip(_lines(log, len(events)), events, strict=True), 1
    ):
        require(
            type(event) is dict
            and type(event.get("dropped")) is int
            and 0 <= event["dropped"] <= _MAX_DROPS,
            "ft104_event",
        )
        row = _receipt(line)
        require(type(row["ordinal"]) is int and row["ordinal"] == i, "ft104_ordinal")
        require(
            type(row["dropped"]) is int
            and type(row["drops"]) is list
            and row["dropped"] == event["dropped"] == len(row["drops"]),
            "ft104_counter",
        )
        pairs = []
        for item in row["drops"]:
            require(
                type(item) is dict
                and item.keys() == {"stage", "cause"}
                and type(item["stage"]) is str
                and type(item["cause"]) is str
                and item["cause"] in _REASONS.get(item["stage"], ()),
                "ft104_pair",
            )
            pairs.append((item["stage"], item["cause"]))
        result.append(pairs)
    return result

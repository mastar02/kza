"""FT122-V. Per-room observations in a synthetic FT68 rerun.

Drops are not linked to a specific command, nor evidence of the cause of a
historical loss. Their room is positional, so exchanging two valid lists of
equal length cannot be detected from this format alone.
"""

import delivery_tail_probe as probe
from experiment import require
from journey_signal import ROOMS, TIMINGS

# nexa-audiod/src/wake_drop.rs, without the voice-lab feature. The broader
# verification 'reason' and the lab-only causes are not counted here.
_QUEUE = {"queue_full", "queue_closed"}
_CAUSES = {
    "capture": {"discontinuity"},
    "provisional": {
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
    },
    "secondary_enqueue": _QUEUE,
    "recovery_enqueue": _QUEUE,
    "standby": {"reserve_expired"},
    "arbitration": {"claim_expired"},
    "secondary_verification": {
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
    },
    "secondary_publication": {
        "quiet_proof_invalid",
        "playback_active",
        "playback_state_error",
    },
    "publication": {"capture_epoch_closed", "no_subscribers"},
}


def _drops(items, dropped):
    require(type(items) is list and len(items) == dropped, "ft122_room_count")
    result = []
    for item in items:
        require(
            type(item) is dict and item.keys() == {"stage", "cause"},
            "ft122_drop_fields",
        )
        stage, cause = item["stage"], item["cause"]
        require(
            type(stage) is str
            and type(cause) is str
            and cause in _CAUSES.get(stage, ()),
            "ft122_drop_pair",
        )
        result.append(dict(stage=stage, cause=cause))
    return result


def _timing(values):
    """Nearest-rank p95 in integer microseconds, over all observed frames."""
    times = sorted(values)
    n = len(times)
    return dict(
        n=n, p95=times[(95 * n - 1) // 100] if n else None, max=times[-1] if n else None
    )


def _diagnostic(row, groups):
    rooms = {}
    for name, meter, items in zip(ROOMS, row["audio"]["rooms"], groups, strict=True):
        rooms[name] = dict(
            dropped=meter["dropped"],
            drops=_drops(items, meter["dropped"]),
            **{key: _timing(meter[key]) for key in TIMINGS},
        )
    # FT68's 'kind' is historical. Use first receipt here, even with multiple
    # commands or a mismatch between the publisher and subscriber counters.
    commands = row["commands"]
    first = commands[0]["kind"] if commands else None
    return dict(
        first_primary=first == 1,
        first_secondary=first == 5,
        no_delivery=first is None,
        multiple=len(commands) > 1,
        rooms=rooms,
    )


def verify(panel, keys, records):
    """Return FT68's unmodified witness map and a diagnostic per scheduled key."""
    require(
        type(panel) is tuple
        and len(panel) == 5
        and type(keys) is list
        and type(records) is list
        and 1 <= len(records) == len(keys) <= 312,
        "ft122_inputs",
    )
    rows, receipts = [], []
    for record in records:
        require(
            type(record) is dict and type(record.get("audio")) is dict, "ft122_record"
        )
        audio = record["audio"].copy()
        groups = audio.pop("ft122", None)
        require(type(groups) is list and len(groups) == len(ROOMS), "ft122_rooms")
        rows.append(dict(record, audio=audio))
        receipts.append(groups)
    # FT68 binds the complete panel and schedule and verifies canonical room
    # order, u64 counts, timing domains, sample counts and command contents.
    verified = probe.verify(*panel, keys, rows)
    return verified, {
        key: _diagnostic(row, groups)
        for key, row, groups in zip(keys, rows, receipts, strict=True)
    }

"""BA15-R. Bind two TR1 passes to a single authenticated synthetic column.

Only the run owner can prove the actual crop, completeness against the capture
and independent execution. The reverse schedule reverses combinations, never
the zero-padded wave order inside a file. A rejected turn with a POST is still
evidence for the outcome scorer, even when both passes agree.
"""

import addressed_bank as bank
import boundary_proof as proof
import bridge_admission_inputs as ba
import live_consistency as live
import measure
import rebind_reads as binder
from bridge_proof_inputs import CLIP
from experiment import Invalid, require
from ma1_score import ERRORS

_FIELDS = binder.ROW_KEYS | (CLIP - {"start", "end"})


def _column(column):
    require(
        type(column) is bytes
        and len(column) <= proof.MAX
        and 0 < column.count(b"\n") <= 1152,
        "ba15_column",
    )
    reads = proof.records(column, canonical=True)
    previous = ""
    for row in reads:
        key = row["id"]
        require(
            row.keys() == _FIELDS
            and bank.ID.fullmatch(key)
            and previous < key
            and row["schema"] == "nexa-synthetic-v1"
            and type(row["clip"]) is int
            and row["clip"] == 0
            and type(row["kind"]) is int
            and row["kind"] in (1, 5)
            and ba.HEX.fullmatch(row["sha256"])
            and type(row["samples"]) is int
            and 1 <= row["samples"] <= 1_048_576
            and all(type(row[k]) is bool for k in ("solo", "leading_speech_cut"))
            and all(binder.timing(row[k]) and row[k] <= 1 for k in ("score", "rms"))
            and type(row["shadow"]) is str
            and type(row["shadow_ms"]) is int
            and 0 <= row["shadow_ms"] < 2**32
            and row["command_tail"] in measure.TAIL_STATES
            and type(row["reread_padding_ms"]) is int
            and row["reread_padding_ms"] == binder.DECODER["reread"]
            and binder.timing(row["cpu_ms"])
            and type(row["reads"]) is list
            and len(row["reads"]) == 2,
            "ba15_slot",
        )
        previous = key
        # whisper_slot floors the internal milliseconds. Each invocation has
        # its own enclosing wall clock. Process CPU time can exceed both.
        for obs, wall in zip(row["reads"], ("latency_ms", "reread_ms"), strict=True):
            require(
                obs.keys() == binder.READ_KEYS
                and obs["model_id"] == binder.MODEL
                and type(obs["text"]) is str
                and binder.timing(row[wall])
                and type(obs["latency_ms"]) is int
                and 0 <= obs["latency_ms"] <= row[wall]
                and all(
                    type(obs[k]) in (int, float)
                    and abs(obs[k]) <= 3.4028234663852886e38
                    for k in ("avg_logprob", "compression_ratio", "no_speech_prob")
                )
                and 0 <= obs["no_speech_prob"] <= 1,
                "ba15_read",
            )
    return reads


def _checked(column, reads, raw, initial, mode):
    rows = live._checked(column, reads, raw, initial, mode)
    for row in rows:
        # voice_lab.rs observe() synthesizes only these two playback labels
        # on expiry. The TTS stream itself can also answer a rejected turn.
        elapsed = row["observation_ms"] - row["decision_ms"]
        if row["playback"] == "silent":
            require(not row["admitted"] and elapsed >= 250, "ba15_silent")
        elif row["playback"] == "timeout":
            require(row["admitted"] and elapsed >= 5000, "ba15_timeout")
    return rows


def checked(column: bytes, raw: bytes, initial: str, mode: str) -> list[dict]:
    """Return the original ordered TR1 rows, including all observed failures."""
    try:
        return _checked(column, _column(column), raw, initial, mode)
    except ERRORS:
        raise Invalid("addressed_receipt") from None


def compare(
    column: bytes, forward: bytes, reverse: bytes, initial: str, mode: str
) -> dict:
    """Count differing publications once, excluding only the BA14 clock fields."""
    try:
        reads = _column(column)
        a = _checked(column, reads, forward, initial, mode)
        b = _checked(column, reads, reverse, initial, mode)
        return dict(
            n=len(reads),
            divergent=sum(
                live._semantic(x) != live._semantic(y)
                for x, y in zip(a, b, strict=True)
            ),
            forward=live._timing(a),
            reverse=live._timing(b),
        )
    except ERRORS:
        raise Invalid("addressed_consistency") from None

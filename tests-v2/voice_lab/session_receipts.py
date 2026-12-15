"""Bind the Rust deliveries to the policy, mock profile and exact synthetic packet."""

import hashlib
import struct
from collections import Counter
from itertools import groupby

import measure
import paired_brain_io as proof
from experiment import Invalid, require
from rebind_reads import same

BASE = 1_800_000_090_000
HOUSE = dict(light="off", brightness=255, rgb=[0, 0, 255], cosmos="off", climate="off")
SKIPS = {
    "duplicate_captures",
    "expired_followups",
    "queue_full",
    "invalid_audio",
    "stale_captures",
}
WAVE = set("id policy treatment base_ms deliveries skips totals final".split())
COUNTS = set(
    "tts_events speech_parts playback_frames cancel_calls tail_queries".split()
)
FIELDS = COUNTS | set(
    "utterance_id start_ms wake_ms now_ms skip turn replay wire_sha256 request_ids before after".split()
)


def varint(n):
    require(type(n) is int and 0 <= n < 2**64, "invalid_wire_integer")
    return bytes([n]) if n < 128 else bytes([128 | (n & 127)]) + varint(n >> 7)


def wire_sha256(row, start, wake):
    """Reconstruct exactly the closed AudioUtterance subset used by synthetic_voice_decisions."""

    def integer(k, v):
        return varint(k << 3) + varint(int(v)) if v else b""

    def binary(k, v):
        return varint((k << 3) | 2) + varint(len(v)) + v if v else b""

    def scalar(k, v):
        return varint((k << 3) | 5) + struct.pack("<f", v) if v else b""

    require(1 <= row["samples"] <= 1048576, "unsafe_wire_length")
    wire = b"".join(
        (
            binary(1, f'{row["id"]}-{row["clip"]}'.encode()),
            binary(2, b"escritorio"),
            integer(3, row["kind"]),
            integer(4, 16000),
            binary(5, bytes(4 * row["samples"])),
            scalar(6, row["score"]),
            scalar(7, row["rms"]),
            binary(8, row["shadow"].encode()),
            integer(10, wake),
            integer(11, 1),
            integer(17, row["solo"]),
            integer(18, start),
            integer(21, row["leading_speech_cut"]),
        )
    )
    return list(hashlib.sha256(wire).digest())


def valid_house(h):
    return (
        type(h) is dict
        and h.keys() == HOUSE.keys()
        and h["light"] in ("on", "off")
        and h["cosmos"] in ("on", "off")
        and h["climate"] in ("off", "cool", "heat")
        and type(h["rgb"]) is list
        and len(h["rgb"]) == 3
        and all(type(c) is int and 0 <= c <= 255 for c in [h["brightness"], *h["rgb"]])
    )


def delivery(record, row, replay, clock, before, ids, sha):
    require(
        type(record) is dict
        and record.keys() == proof.RECEIPT | {"session"}
        and record["id"] == row["id"]
        and record["clip"] == row["clip"],
        "session_key",
    )
    try:
        proof.validated({k: record[k] for k in proof.RECEIPT}, row, sha)
    except (KeyError, TypeError, ValueError):
        # Invalid nested POST / history shapes must not escape as Python errors.
        raise Invalid("invalid_session_receipt") from None
    s = record["session"]
    start = BASE + row["start"] // 16
    wake = min(BASE + (row["end"] + 15) // 16, start + 2000)
    require(
        type(s) is dict
        and s.keys() == FIELDS
        and s["utterance_id"] == f'{row["id"]}-{row["clip"]}'
        and s["replay"] is replay
        and same(s["start_ms"], start)
        and same(s["wake_ms"], wake)
        and same(s["now_ms"], clock)
        and same(s["wire_sha256"], wire_sha256(row, start, wake))
        and (s["skip"] is None or type(s["skip"]) is str and s["skip"] in SKIPS)
        and s["turn"] is (s["skip"] is None)
        and (
            s["turn"]
            or (
                not record["admitted"]
                and all(
                    record[k] is None
                    for k in ("path", "reason", "multi_rate_gate", "failure")
                )
            )
        )
        and all(type(s[k]) is int and s[k] >= 0 for k in COUNTS)
        and record["tail_checked"] is bool(s["tail_queries"])
        and type(s["request_ids"]) is list
        and len(s["request_ids"]) == len(record["receipts"])
        and all(type(k) is str and 0 < len(k) <= 256 for k in s["request_ids"])
        and len(set(s["request_ids"])) == len(s["request_ids"])
        and not ids.intersection(s["request_ids"])
        and same(s["before"], before)
        and valid_house(s["after"]),
        "bad_session_evidence",
    )
    # The fixture sends one nonempty audio frame per spoken part, plus the
    # final empty frame. Completed playback also requires start and end events.
    status = record["playback"]
    require(
        status in {"silent", "timeout", "cancelled", "unconfirmed", "completed"}
        and (
            status != "completed"
            or (
                s["tts_events"] == 2
                and s["speech_parts"] > 0
                and s["playback_frames"] == s["speech_parts"] + 1
                and record["reply"].strip()
            )
        ),
        "invalid_session_playback",
    )
    ids.update(s["request_ids"])
    return s["after"]


def load(path, decisions, digest, profile, method, treatment):
    require(treatment in ("single", "repeat"), "wrong_treatment")
    sha = list(bytes.fromhex(digest))
    require(len(sha) == 32, "bad_session_hash")
    main, replays, peaks = {}, {}, {}
    batches = groupby(decisions.items(), lambda item: item[0][0])
    for (key, group), wave in zip(batches, proof.lines(path), strict=True):
        require(
            type(wave) is dict
            and wave.keys() == WAVE
            and key not in peaks
            and wave["id"] == key
            and wave["policy"] == method
            and wave["treatment"] == treatment
            and same(wave["base_ms"], BASE)
            and type(wave["deliveries"]) is list,
            "wrong_session",
        )
        expected = [
            (slot, row, replay)
            for slot, row in group
            for replay in ([False, True] if treatment == "repeat" else [False])
        ]
        require(len(wave["deliveries"]) == len(expected), "wrong_delivery_count")
        ids, clock, house = set(), BASE, HOUSE
        skips = Counter(dict.fromkeys(SKIPS, 0))
        total = dict(posts=0, llm_calls=0, receipts=0)
        for (slot, row, replay), record in zip(
            expected, wave["deliveries"], strict=True
        ):
            require(same(slot, (row["id"], row["clip"])), "wrong_decision_key")
            clock = max(clock, BASE + (row["end"] + 15) // 16)
            house = delivery(record, row, replay, clock, house, ids, sha)
            first = peaks.setdefault(key, record)
            require(
                same(record["concurrency"], proof.CONCURRENCY)
                and same(record["max_in_flight"], first["max_in_flight"])
                and record["suggestion"] == profile,
                "wrong_session_profile",
            )
            skip = record["session"]["skip"]
            if skip:
                skips[skip] += 1
            total["posts"] += len(record["posts"])
            total["llm_calls"] += record["llm_calls"]
            total["receipts"] += len(record["receipts"])
            (replays if replay else main)[slot] = record
        require(
            same(wave["skips"], skips)
            and same(wave["totals"], total)
            and same(wave["final"], house),
            "unaccounted_session_change",
        )
    measure.mock_load(peaks, (proof.CONCURRENCY, profile), require_peak=True)
    return main, replays

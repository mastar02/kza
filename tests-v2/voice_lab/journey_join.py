"""Reconcile FJ1-R client attempts with server calls, without using either clock."""

import hashlib
import math
import re
import struct
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from experiment import Invalid, require

MODEL = "whisper-v3-turbo"
EMPTY = hashlib.sha256(b"").hexdigest()
WARM = hashlib.sha256(bytes(16000 * 4)).hexdigest()
HEX = re.compile(r"[0-9a-f]{64}")
CODES = (
    "OK",
    "CANCELLED",
    "UNKNOWN",
    "INVALID_ARGUMENT",
    "DEADLINE_EXCEEDED",
    "NOT_FOUND",
    "ALREADY_EXISTS",
    "PERMISSION_DENIED",
    "RESOURCE_EXHAUSTED",
    "FAILED_PRECONDITION",
    "ABORTED",
    "OUT_OF_RANGE",
    "UNIMPLEMENTED",
    "INTERNAL",
    "UNAVAILABLE",
    "DATA_LOSS",
    "UNAUTHENTICATED",
)
SCORES = ("compression_ratio", "avg_logprob", "no_speech_prob")
START = {
    "pcm_sha256",
    "samples",
    "language",
    "rate",
    "beam",
    "prompt_sha256",
    "hotwords_sha256",
}
END = {"start", "text", "model", "latency_ms", *SCORES}
RESULT = {"text_sha256", "model_id", "worker_ms", *SCORES}
CALL = {
    "index",
    "status",
    "elapsed_ns",
    "pcm_sha256",
    "pcm_bytes",
    "sample_rate",
    "mode",
    "language",
    "beam_size",
    "initial_prompt_chars",
    "hotwords_chars",
    "initial_prompt_sha256",
    "hotwords_sha256",
    "include_wake_rates",
    "include_trial_voice",
    *RESULT,
}
SNAPSHOT = {"schema", "identity", "load_ns", "warmup", "calls", "inflight", "counts"}


def _uint(value):
    return type(value) is int and 0 <= value < 2**64


def _digest(value):
    return type(value) is str and HEX.fullmatch(value)


def _request(data, server):
    if server:
        n = data["pcm_bytes"]
        require(
            _uint(n)
            and n % 4 == 0
            and type(data["mode"]) is int
            and data["mode"] == 1
            and data["include_wake_rates"] is False
            and data["include_trial_voice"] is False
            and all(
                type(data[k]) is int and data[k] == 0
                for k in ("initial_prompt_chars", "hotwords_chars")
            ),
            "fj_rpc_options",
        )
        samples, rate, beam, prompt = (
            n // 4,
            data["sample_rate"],
            data["beam_size"],
            data["initial_prompt_sha256"],
        )
    else:
        require(type(data) is dict and data.keys() == START, "fj_rpc_start")
        samples, rate, beam, prompt = (
            data["samples"],
            data["rate"],
            data["beam"],
            data["prompt_sha256"],
        )
    # The only legal COMMAND options are identical across these two protocols.
    require(
        _digest(data["pcm_sha256"])
        and _uint(samples)
        and samples > 0
        and type(rate) is int
        and rate == 16000
        and type(beam) is int
        and beam == 5
        and data["language"] == "es"
        and prompt == data["hotwords_sha256"] == EMPTY,
        "fj_rpc_request",
    )
    return data["pcm_sha256"], samples


def _quality(data, server):
    values = [data[k] for k in SCORES]
    require(
        all(type(v) is float and math.isfinite(v) for v in values), "fj_rpc_quality"
    )
    # JSON on the Rust side can use a short decimal spelling. Match the
    # actual wire bits, including signed zeros. Python recorded pb2 floats.
    raw = struct.pack("<fff", *values)
    decoded = struct.unpack("<fff", raw)
    require(
        all(math.isfinite(v) for v in decoded)
        and (not server or tuple(values) == decoded),
        "fj_rpc_f32",
    )
    return raw


def _response(data, server):
    if server:
        model, ms, digest = data["model_id"], data["worker_ms"], data["text_sha256"]
        require(_uint(ms) and ms * 1_000_000 <= data["elapsed_ns"], "fj_rpc_duration")
    else:
        require(data.keys() == END and type(data["text"]) is str, "fj_rpc_end")
        model, ms = data["model"], data["latency_ms"]
        digest = hashlib.sha256(data["text"].encode("utf-8")).hexdigest()
    require(model == MODEL and _uint(ms) and _digest(digest), "fj_rpc_result")
    return digest, ms, _quality(data, server)


def _server_call(row, index):
    require(
        type(row) is dict
        and row.keys() == CALL
        and type(row["index"]) is int
        and row["index"] == index,
        "fj_rpc_index",
    )
    status = row["status"]
    require(
        type(status) is str
        and (
            (status == "PENDING" and row["elapsed_ns"] is None)
            or (status in CODES and _uint(row["elapsed_ns"]) and row["elapsed_ns"] > 0)
        ),
        "fj_rpc_status",
    )
    key = _request(row, True)
    if status == "OK":
        return key, _response(row, True)
    require(all(row[k] is None for k in RESULT), "fj_rpc_spurious_result")
    return key, None


def _server(asr):
    require(
        type(asr) is dict
        and asr.keys() == SNAPSHOT
        and asr["schema"] == "nexa-synthetic-journey-command-asr-v1"
        and type(asr["identity"]) is dict
        and asr["identity"].get("model_id") == MODEL
        and _uint(asr["load_ns"])
        and _uint(asr["inflight"])
        and asr["inflight"] <= 1
        and type(asr["calls"]) is list,
        "fj_rpc_snapshot",
    )
    key, result = _server_call(asr["warmup"], -1)
    require(key == (WARM, 16000) and result is not None, "fj_rpc_warmup")
    grouped = defaultdict(list)
    totals = Counter()
    for index, row in enumerate(asr["calls"]):
        key, result = _server_call(row, index)
        grouped[key].append((index, result))
        totals[row["status"]] += 1
    counts = dict(
        ok=totals["OK"], cancelled=totals["CANCELLED"], pending=totals["PENDING"]
    )
    counts["error"] = len(asr["calls"]) - sum(counts.values())
    require(
        type(asr["counts"]) is dict
        and asr["counts"] == counts
        and all(_uint(n) for n in asr["counts"].values()),
        "fj_rpc_counts",
    )
    return grouped


@dataclass
class _Attempt:
    start: int
    key: tuple
    finish: int | None = None
    reply: tuple | None = None
    call: int | None = None
    reasons: list[str] = field(default_factory=list)

    def result(self):
        return dict(
            start=self.start,
            finish=self.finish,
            call=self.call,
            paired=self.call is not None and not self.reasons,
            reasons=self.reasons,
        )


def _trace(row, grouped):
    require(
        type(row) is dict
        and row.get("schema") == "nexa-synthetic-journey-r1"
        and type(row.get("events")) is list
        and len(row["events"]) <= 2048,
        "fj_rpc_trace",
    )
    attempts = {}
    for index, e in enumerate(row["events"]):
        require(
            type(e) is dict
            and e.keys() == {"event", "body", "us"}
            and type(e["event"]) is str,
            "fj_rpc_event",
        )
        kind, data = e["event"], e["body"]
        if kind == "excluded_mode":
            require(type(data) is int and data != 1, "fj_rpc_mode")
            continue
        if kind not in ("asr", "asr_end"):
            continue
        require(_uint(e["us"]), "fj_rpc_event")
        if kind == "asr":
            attempt = attempts[index] = _Attempt(index, _request(data, False))
            grouped[attempt.key].append(attempt)
            continue
        require(type(data) is dict and _uint(data.get("start")), "fj_rpc_reference")
        attempt = attempts.get(data["start"])
        require(attempt is not None and attempt.finish is None, "fj_rpc_reference")
        attempt.finish = index
        if "error" in data:
            code = data["error"]
            require(
                data.keys() == {"start", "error"}
                and _uint(code)
                and 0 < code < len(CODES),
                "fj_rpc_error",
            )
            attempt.reasons.append("client_" + CODES[code].lower())
        else:
            attempt.reply = _response(data, False)
    return list(attempts.values())


def _resolve(attempts, records, calls):
    """Partition by complete observations before considering transport losses.

    A complete client answer consumes one exact server answer. Missing/error
    replies can account for any remaining same-input calls, or no call at all.
    A request could have been lost before dispatch or after a successful
    inference. Never resolve those alternatives by index, duration or status.
    """
    require(len(records) <= len(attempts), "fj_rpc_extra")
    wanted, seen = defaultdict(list), defaultdict(list)
    for a in attempts:
        wanted[a.reply].append(a)
    for index, reply in records:
        seen[reply].append(index)
    uncertain = wanted.pop(None, [])
    for reply, clients in wanted.items():
        candidates = seen[reply]
        require(len(candidates) >= len(clients), "fj_rpc_mismatch")
        if len(candidates) == 1:
            clients[0].call = candidates[0]
        else:
            for a in clients:
                a.reasons.append("ambiguous")
    # A partly consumed bucket leaves each of its indices possible.
    possible = [
        i
        for reply, indices in seen.items()
        if len(indices) > len(wanted.get(reply, ()))
        for i in indices
    ]
    remaining = len(records) - (len(attempts) - len(uncertain))
    possible_status = sorted({calls[i]["status"].lower() for i in possible})
    for a in uncertain:
        if a.finish is None:
            a.reasons.append("missing_finish")
        if remaining == 0:
            a.reasons.append("missing_call")
        elif len(uncertain) == len(possible) == 1:
            a.call = possible[0]
            a.reasons.append("server_" + calls[a.call]["status"].lower())
        else:
            a.reasons.append("ambiguous")
            a.reasons.extend("possible_server_" + s for s in possible_status)
            if remaining < len(uncertain):
                a.reasons.append("possible_missing_call")


def _order(groups, observed):
    """Veto impossible arrival orders. Never use order to assign a duplicate.

    On each successful finish, the earliest eligible identical arrival gives
    the smallest possible lower bound for later starts. Keeping larger indices
    available cannot hurt any unprocessed attempt, whose only constraint on
    arrival is also a lower bound. A client error gives no proof of arrival.
    """
    pools = defaultdict(list)
    for key, records in observed.items():
        for index, reply in records:
            pools[key, reply].append(index)
    floor = -1
    uncertain = defaultdict(list)
    for attempts in groups:
        bounds = {}
        points = [(a.start, a) for a in attempts]
        points.extend((a.finish, a) for a in attempts if a.reply is not None)
        for event, a in sorted(points):
            if event == a.start:
                bounds[a.start] = floor
                if a.reply is None:
                    uncertain[a.key].append(floor)
            else:
                pool = pools[a.key, a.reply]
                pos = bisect_right(pool, bounds[a.start])
                require(pos < len(pool), "fj_rpc_order")
                floor = max(floor, pool.pop(pos))
    # Pair the remaining arrival indices with the least restrictive bounds.
    # A surplus client start can represent a failure before server dispatch.
    spare = defaultdict(list)
    for (key, _), indices in pools.items():
        spare[key].extend(indices)
    for key, indices in spare.items():
        limits = uncertain[key][: len(indices)]
        require(
            len(indices) == len(limits)
            and all(
                i > limit for i, limit in zip(sorted(indices), limits, strict=True)
            ),
            "fj_rpc_order",
        )


def join(rows, asr):
    """Return one ordered list per Rust row. Only full, unique successes pair."""
    require(type(rows) is list, "fj_rpc_rows")
    try:
        observed = _server(asr)
        requested = defaultdict(list)
        groups = [_trace(row, requested) for row in rows]
        require(observed.keys() <= requested.keys(), "fj_rpc_external")
        lengths = dict(requested.keys())
        require(
            len(lengths) == len(requested) and lengths.get(WARM, 16000) == 16000,
            "fj_rpc_length",
        )
        for key, attempts in requested.items():
            _resolve(attempts, observed.get(key, ()), asr["calls"])
        _order(groups, observed)
        return [[a.result() for a in attempts] for attempts in groups]
    except (OverflowError, UnicodeError, struct.error):
        raise Invalid("fj_rpc_value") from None

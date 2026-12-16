"""AC4-D. Closed transport facts and aggregate paired timing, never text."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

from google.protobuf.unknown_fields import UnknownFieldSet

import signal_rpc as sr
import trial_voice_rpc_inputs as src
from experiment import require
from trial_voice_parity_score import distribution

RPC = ("ok", "timeout", "rpc_error")
LOG = {
    "ok",
    "busy",
    "closing",
    "deadline",
    "unavailable",
    "invalid_output",
    "not_ready",
    "cancelled",
    "other",
}
ARM_KEYS = {
    "rpc",
    "rpc_ns",
    "turbo",
    "stt_ms",
    "archive",
    "base",
    "activity",
    "rates",
    "peak_delta",
    "score_delta",
}


def activity(ref: src.Reference, response: sr.pb.TranscribeResponse | None) -> str:
    """Distinguish an absent extension from a malformed or disagreeing one."""
    if response is None or not response.wake_replay.HasField("trial_voice"):
        return "absent"
    data = response.wake_replay.trial_voice
    values = tuple(getattr(data, k) for k in src.FIELDS)
    if (
        data.recipe != "silero80-v1"
        or len(UnknownFieldSet(data))
        or not all(data.HasField(k) for k in src.FIELDS)
        or not src.valid(values, len(ref.pcm) // 1280)
    ):
        return "malformed"
    if ref.status()["voice"] != "ok":
        return "no_direct"
    return (
        "match"
        if values == tuple(getattr(ref.voice, k) for k in src.FIELDS)
        else "different"
    )


def arm(
    ref: src.Reference,
    status: str,
    response: sr.pb.TranscribeResponse | None,
    elapsed_ms: float,
) -> dict:
    """Reduce one response to closed comparisons without persisting contents."""
    row = sr.compare(ref.item(), status, response, elapsed_ms)
    if response is None:
        archive = base = "no_reply"
    else:
        if not row["archived"]:
            archive = "not_archived"
        elif row["malformed_archive"] or row["invalid_turbo"]:
            archive = "malformed"
        elif row["text_mismatch"]:
            archive = "both" if row["score_mismatch"] else "text"
        else:
            archive = "scores" if row["score_mismatch"] else "match"
        if row.get("absent"):
            base = "absent"
        elif row.get("malformed"):
            base = "malformed"
        elif ref.status()["wake"] != "ok":
            base = "no_direct"
        elif row["frame_mismatch"]:
            base = "both" if row["peak_mismatch"] else "frame"
        else:
            base = "peak" if row["peak_mismatch"] else "match"
    return dict(
        rpc=status,
        rpc_ns=round(elapsed_ms * 1_000_000),
        turbo=response is not None and not row["invalid_turbo"],
        stt_ms=row.get("latency_ms"),
        archive=archive,
        base=base,
        score_delta=row.get("score_delta"),
        peak_delta=row.get("peak_delta"),
        activity=activity(ref, response),
        rates=response is not None and response.wake_replay.HasField("rates"),
    )


def stripped(reply: sr.pb.TranscribeResponse) -> bytes:
    """Keep every field except variable latency and the opt-in addition."""
    clean = sr.pb.TranscribeResponse()
    clean.CopyFrom(reply)
    clean.ClearField("latency_ms")
    if clean.HasField("wake_replay"):
        clean.wake_replay.ClearField("trial_voice")
    return clean.SerializeToString(deterministic=True)


def pair(ref: src.Reference, index: int, order: str, calls: dict) -> dict:
    a, b = calls["A"][1], calls["B"][1]
    return dict(
        index=index,
        profile=ref.profile,
        order=order,
        direct=ref.status(),
        same_base=None if a is None or b is None else stripped(a) == stripped(b),
        A=arm(ref, *calls["A"]),
        B=arm(ref, *calls["B"]),
    )


def warmup(
    ref: src.Reference,
    status: str,
    response: sr.pb.TranscribeResponse | None,
    elapsed_ms: float,
) -> dict:
    ok = response is not None and (
        response.model_id == sr.REVIEW_MODEL_ID
        and all(math.isfinite(getattr(response, k)) for k in sr.SCORES)
        and 0 <= response.no_speech_prob <= 1
        and sr.compare(ref.item(), status, response, elapsed_ms).get("wake_match")
        is True
        and not response.wake_replay.HasField("rates")
        and not response.wake_replay.HasField("trial_voice")
    )
    return dict(rpc=status, rpc_ns=round(elapsed_ms * 1_000_000), valid=ok)


def _uint64(n: object) -> bool:
    return type(n) is int and 0 <= n < 2**64


def delta(value: float | None, compared: bool, mismatch: bool) -> None:
    if compared:
        require(
            # A perfect peak match may be the integer zero from max().
            (
                (type(value) is int and value == 0)
                or (type(value) is float and math.isfinite(value) and value >= 0)
            )
            and (value > sr.EPS) == mismatch,
            "ac4d_delta",
        )
    else:
        require(value is None, "ac4d_spurious_delta")


def check_arm(a: dict, profile: str, direct: dict) -> None:
    require(
        type(a) is dict
        and a.keys() == ARM_KEYS
        and type(direct) is dict
        and direct.keys() == {"wake", "voice"}
        and a["rpc"] in RPC
        and _uint64(a["rpc_ns"])
        and type(a["turbo"]) is bool
        and type(a["rates"]) is bool
        and a["activity"] in ("match", "different", "absent", "malformed", "no_direct"),
        "ac4d_arm",
    )
    base, archive = a["base"], a["archive"]
    if a["rpc"] != "ok":
        require(
            not a["turbo"]
            and not a["rates"]
            and a["stt_ms"] is None
            and a["activity"] == "absent"
            and base == archive == "no_reply",
            "ac4d_no_reply",
        )
    else:
        require(
            _uint64(a["stt_ms"])
            and a["stt_ms"] < 2**32
            and base
            in ("absent", "malformed", "no_direct", "match", "frame", "peak", "both")
            and archive
            in ("not_archived", "malformed", "match", "scores", "text", "both")
            and (profile == "half") == (archive == "not_archived")
            and (base != "absent" or (not a["rates"] and a["activity"] == "absent"))
            and (a["turbo"] or archive in ("malformed", "not_archived")),
            "ac4d_reply",
        )
        for field, label, absent in (
            ("wake", base, ("absent", "malformed")),
            ("voice", a["activity"], ("absent", "malformed")),
        ):
            require(
                label in absent or (label == "no_direct") == (direct[field] != "ok"),
                "ac4d_reference",
            )
    delta(
        a["score_delta"],
        archive in ("match", "scores", "text", "both"),
        archive in ("scores", "both"),
    )
    delta(
        a["peak_delta"],
        base in ("match", "frame", "peak", "both"),
        base in ("peak", "both"),
    )


def check_pair(row: dict, ref: src.Reference, i: int, order: str) -> None:
    require(
        type(row) is dict
        and row.keys() == {"index", "profile", "order", "direct", "same_base", "A", "B"}
        and type(row["index"]) is int
        and row["index"] == i
        and row["profile"] == ref.profile
        and row["order"] == order
        and type(row["direct"]) is dict
        and row["direct"] == ref.status(),
        "ac4d_pair",
    )
    a, b = row["A"], row["B"]
    for arm in (a, b):
        check_arm(arm, ref.profile, row["direct"])
    equal = row["same_base"]
    require(
        (type(equal) is bool if a["rpc"] == b["rpc"] == "ok" else equal is None)
        and (
            not equal
            or all(a[k] == b[k] for k in ARM_KEYS - {"rpc_ns", "stt_ms", "activity"})
        ),
        "ac4d_comparison",
    )


def base_ok(a: dict) -> bool:
    return (
        a["turbo"]
        and a["base"] == "match"
        and not a["rates"]
        and a["archive"] in ("match", "not_archived")
    )


def pair_ok(row: dict) -> bool:
    return bool(
        row["same_base"]
        and base_ok(row["A"])
        and base_ok(row["B"])
        and row["A"]["activity"] == "absent"
        and row["B"]["activity"] == "match"
    )


def dist(xs: Iterable[int]) -> dict:
    xs = list(xs)
    return dict(n=len(xs), **(distribution(xs) if xs else {}))


def grouped(rows: list[dict]) -> dict:
    """Keep all attempts, including unpaired failures, in the denominator."""

    def summarize(branch):
        values = [row[branch] for row in rows]
        return dict(
            **{
                k: dict(Counter(v[k] for v in values))
                for k in ("rpc", "archive", "base", "activity")
            },
            valid_base=sum(map(base_ok, values)),
            invalid_or_missing_turbo=sum(not v["turbo"] for v in values),
            rates_present=sum(v["rates"] for v in values),
            rpc_ns=dist(v["rpc_ns"] for v in values),
            stt_ms=dist(v["stt_ms"] for v in values if v["stt_ms"] is not None),
            **{
                k + "_max": max(
                    (v[k] for v in values if v[k] is not None), default=None
                )
                for k in ("peak_delta", "score_delta")
            },
        )

    n = len(rows)
    passed = sum(map(pair_ok, rows))
    return dict(
        n=n,
        matched=passed,
        parity=n > 0 and n == passed,
        same_base=sum(r["same_base"] is True for r in rows),
        changed_base=sum(r["same_base"] is False for r in rows),
        unpaired=sum(r["same_base"] is None for r in rows),
        lost_base=sum(base_ok(r["A"]) and not base_ok(r["B"]) for r in rows),
        direct={
            k: dict(Counter(r["direct"][k] for r in rows)) for k in ("wake", "voice")
        },
        A=summarize("A"),
        B=summarize("B"),
        B_minus_A=dict(
            rpc_ns=dist(r["B"]["rpc_ns"] - r["A"]["rpc_ns"] for r in rows),
            stt_ms=dist(
                r["B"]["stt_ms"] - r["A"]["stt_ms"]
                for r in rows
                if r["same_base"] is not None
            ),
        ),
    )


def summarize(data: dict, refs: list[src.Reference]) -> dict:
    """Validate the complete paired grid before rebuilding any aggregates."""
    require(
        type(data) is dict
        and data.keys()
        == {"review", "warm", "pairs", "diagnostics", "load_ns", "gpu_mib", "direct_ns"}
        and _uint64(data["load_ns"]),
        "ac4d_record",
    )
    warm = data["review"]
    require(
        type(warm) is dict
        and warm.keys() == {"rpc", "valid", "rpc_ns"}
        and warm["rpc"] in RPC
        and type(warm["valid"]) is bool
        and (not warm["valid"] or warm["rpc"] == "ok")
        and _uint64(warm["rpc_ns"]),
        "ac4d_warm_review",
    )
    rows = data["pairs"]
    require(
        type(rows) is list
        and type(refs) is list
        and len(rows) == len(refs) == src.COUNT,
        "ac4d_pairs",
    )
    check_pair(data["warm"], refs[0], 0, "AB")
    for i, (row, ref) in enumerate(zip(rows, refs, strict=True)):
        check_pair(row, ref, i, src.order(i))
    diag = data["diagnostics"]
    require(
        type(diag) is dict
        and diag.keys() == {"statuses", "times_ms"}
        and type(diag["statuses"]) is dict
        and diag["statuses"].keys() <= LOG
        and all(_uint64(n) for n in diag["statuses"].values())
        and type(diag["times_ms"]) is list
        and all(map(_uint64, diag["times_ms"]))
        and len(diag["times_ms"]) <= sum(diag["statuses"].values()),
        "ac4d_diagnostics",
    )
    expected = 2 * (len(rows) + 1)
    observed = sum(diag["statuses"].values())
    dia_ok = diag["statuses"] == {"ok": expected} and len(diag["times_ms"]) == expected
    gpu = data["gpu_mib"]
    require(
        type(gpu) is dict
        and gpu.keys() == {"before", "loaded", "warm", "end"}
        and all(n is None or _uint64(n) for n in gpu.values()),
        "ac4d_gpu",
    )
    direct = data["direct_ns"]
    require(
        type(direct) is list
        and len(direct) == len(refs)
        and all(
            type(v) is dict
            and v.keys() == {"wake_ns", "voice_ns"}
            and all(map(_uint64, v.values()))
            for v in direct
        ),
        "ac4d_direct_time",
    )
    hot = grouped(rows)
    return dict(
        parity=warm["valid"] and pair_ok(data["warm"]) and hot["parity"] and dia_ok,
        warm_pair_valid=pair_ok(data["warm"]),
        hot=hot,
        by_order={
            k: grouped([r for r in rows if r["order"] == k]) for k in ("AB", "BA")
        },
        by_profile={
            k: grouped([r for r in rows if r["profile"] == k]) for k in src.PROFILES
        },
        sampled_gpu_max_mib=max(
            (n for n in gpu.values() if n is not None), default=None
        ),
        worker=dict(
            expected=expected,
            observed=observed,
            complete=dia_ok,
            statuses=diag["statuses"],
            replay_ms=dist(diag["times_ms"]),
        ),
        direct={k: dist(v[k] for v in direct) for k in ("wake_ns", "voice_ns")},
    )

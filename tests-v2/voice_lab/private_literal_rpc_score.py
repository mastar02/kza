"""WN10-J. Reduce each pair in RAM, then rebuild only closed observations."""

from collections import Counter, defaultdict
import math

from experiment import require
from google.protobuf.unknown_fields import UnknownFieldSet
import measure
from private_literal_rpc_inputs import COUNT
import signal_rpc as sr

FIELDS = ("text", "metadata", "base", "rates")
RPC = ("ok", "deadline", "busy", "cancelled", "failed")
REPLAY = (
    "ok",
    "deadline",
    "unavailable",
    "closing",
    "cancelled",
    "not_run",
    "invalid_output",
)
LITERAL = ("missing", "invalid", "match", "changed_label", "changed_band")
RPC_NS = 18_000_000_000
REPLICAS = (1, 2, 3, 4)
PREPARE_NS = 1_600_000_000
NATIVE_NS = 900_000_000
REPLAY_MS = 2000


def _peaks(msg, recipe, fields, frames):
    if msg.recipe != recipe or len(UnknownFieldSet(msg)):
        return None
    values = []
    for peak, frame, rate in fields:
        value, position = getattr(msg, peak), getattr(msg, frame)
        if not (
            msg.HasField(peak)
            and 0 <= value <= 1
            and 1 <= position <= frames * rate // 10
        ):
            return None
        values.extend((value, position))
    return tuple(values)


def _literal(msg, sample):
    if (
        msg.recipe != "char-es-wn9-v1"
        or len(UnknownFieldSet(msg))
        or not all(msg.HasField(k) for k in ("samples", "label", "band"))
        or msg.samples != sample.samples
        or msg.label > 4
        or msg.band > 3
        or bool(msg.label) != bool(msg.band)
    ):
        return "invalid"
    if msg.label != sample.expected[0]:
        return "changed_label"
    return "match" if msg.band == sample.expected[1] else "changed_band"


def _response(msg, sample):
    """Discard untrusted values after exact comparison. Never store a transcript digest."""
    if msg is None:
        return None, {}
    metadata = (msg.model_id, *[getattr(msg, k) for k in sr.SCORES])
    valid = (
        not len(UnknownFieldSet(msg))
        and msg.model_id == sr.REVIEW_MODEL_ID
        and all(math.isfinite(n) for n in metadata[1:])
        and msg.compression_ratio >= 0
        and 0 <= msg.no_speech_prob <= 1
    )
    base = rates = None
    literal = "missing"
    wake = msg.wake_replay
    frames = (sample.samples + 1279) // 1280 + 10
    if msg.HasField("wake_replay"):
        if not wake.HasField("trial_voice"):
            base = _peaks(
                wake,
                "oww-p12-v1",
                (
                    ("primary_peak", "primary_frame", 10),
                    ("probe_peak", "probe_frame", 10),
                ),
                frames,
            )
        if wake.HasField("rates"):
            rates = _peaks(
                wake.rates,
                "oww-tempo-v1",
                (("peak_11", "frame_11", 11), ("peak_12", "frame_12", 12)),
                frames,
            )
        if wake.HasField("literal_probe"):
            literal = _literal(wake.literal_probe, sample)
    transient = dict(
        text=msg.text if msg.text.strip() else None,
        metadata=metadata if valid else None,
        base=base,
        rates=rates,
    )
    return dict(
        text=transient["text"] is not None,
        metadata=valid,
        model_ms=msg.latency_ms,
        base="valid"
        if base
        else "invalid"
        if msg.HasField("wake_replay")
        else "missing",
        rates="valid" if rates else "invalid" if wake.HasField("rates") else "missing",
        literal=literal,
    ), transient


def reduce_pair(sample, calls):
    temporary, row = {}, {}
    for arm in "AB":
        status, elapsed, message = calls[arm]
        payload, temporary[arm] = _response(message, sample)
        row[arm] = dict(
            status=status,
            rpc_ns=elapsed,
            payload=payload,
            replay=None,
            prepare=None,
            native=None,
        )
    a, b = temporary.values()
    row["same"] = {
        k: None if a.get(k) is None or b.get(k) is None else a[k] == b[k]
        for k in FIELDS
    }
    return row


def _shape(obj, keys):
    require(type(obj) is dict and obj.keys() == set(keys.split()), "rpc_shape")


def _int(n, low=0):
    return type(n) is int and low <= n < 2**53


def _validate(call):
    _shape(call, "status rpc_ns payload replay prepare native")
    p, replay = call["payload"], call["replay"]
    require(
        call["status"] in RPC
        and (call["status"] == "ok") == (p is not None)
        and _int(call["rpc_ns"], 1),
        "rpc_call",
    )
    if replay is not None:
        _shape(replay, "status ms")
        require(
            replay["status"] in REPLAY and (replay["ms"] is None or _int(replay["ms"])),
            "rpc_replay",
        )
    for clock in (call["prepare"], call["native"]):
        if clock is None:
            continue
        _shape(clock, "offset_ns ns warm loaded returned late")
        require(
            _int(clock["ns"], 1)
            and _int(clock["offset_ns"])
            and clock["offset_ns"] < call["rpc_ns"]
            and all(
                type(clock[k]) is bool for k in ("warm", "loaded", "returned", "late")
            )
            and clock["late"] == (clock["offset_ns"] + clock["ns"] > call["rpc_ns"])
            and (clock["loaded"] or not (clock["warm"] or clock["returned"])),
            "rpc_native",
        )
    if p is not None:
        _shape(p, "text metadata model_ms base rates literal")
        require(
            type(p["text"]) is type(p["metadata"]) is bool
            and _int(p["model_ms"])
            and p["literal"] in LITERAL
            and all(p[k] in ("missing", "invalid", "valid") for k in ("base", "rates"))
            and (p["base"] != "missing" or p["rates"] == p["literal"] == "missing"),
            "rpc_payload",
        )


def _observed(call, field):
    p = call["payload"]
    return p is not None and (p[field] is True or p[field] == "valid")


def _timely(call):
    replay = call["replay"]
    return (
        call["rpc_ns"] < RPC_NS
        and replay is not None
        and replay["status"] == "ok"
        and replay["ms"] is not None
        and replay["ms"] < REPLAY_MS
    )


def _included(call, *, startup):
    """Use lower bounds for the server's truncated integer millisecond clocks."""
    prep = call["prepare"]
    native = call["native"]
    if startup != (prep is not None):
        return False
    earliest = 0
    if prep is not None:
        if (
            prep["warm"]
            or not prep["returned"]
            or prep["late"]
            or prep["ns"] >= PREPARE_NS
        ):
            return False
        earliest = prep["offset_ns"] + prep["ns"]
    earliest += call["payload"]["model_ms"] * 1_000_000
    replay_ms = call["replay"]["ms"]
    if earliest + replay_ms * 1_000_000 > call["rpc_ns"]:
        return False
    return native is None or (
        native["offset_ns"] >= earliest and native["ns"] < (replay_ms + 1) * 1_000_000
    )


def _parity(row, *, startup=False):
    _shape(row, "A B same")
    a, b, same = row["A"], row["B"], row["same"]
    _validate(a)
    _validate(b)
    _shape(same, " ".join(FIELDS))
    for k, flag in same.items():
        known = _observed(a, k) and _observed(b, k)
        require(type(flag) is bool if known else flag is None, "rpc_comparison")
    clock = b["native"]
    return (
        all(same.values())
        and _timely(a)
        and _timely(b)
        and a["native"] is None
        and _included(a, startup=False)
        and _included(b, startup=startup)
        and a["payload"]["literal"] == "missing"
        and b["payload"]["literal"] == "match"
        and clock is not None
        and clock["warm"]
        and clock["returned"]
        and not clock["late"]
        and clock["ns"] < NATIVE_NS
    )


def _cost(values):
    return measure.percentiles([n for n in values if n is not None], signed=True)


def _timings(rows):
    def times(c):
        return {
            "rpc": c["rpc_ns"] / 1e6,
            "model": c["payload"]["model_ms"] if c["payload"] else None,
            "replay": c["replay"]["ms"] if c["replay"] else None,
        }

    arms = {k: [times(r[k]) for r in rows] for k in "AB"}
    out = {}
    for key in ("rpc", "model", "replay"):
        a, b = ([item[key] for item in arm] for arm in arms.values())
        delta = [
            y - x for x, y in zip(a, b, strict=True) if x is not None and y is not None
        ]
        out[key] = dict(A=_cost(a), B=_cost(b), delta=_cost(delta))
    return out


def _arm(calls):
    replies = [c["payload"] for c in calls if c["payload"] is not None]
    prep = [c["prepare"] for c in calls if c["prepare"] is not None]
    native = [c["native"] for c in calls if c["native"] is not None]
    clocks = [c["replay"] for c in calls if c["replay"] is not None]

    # Every rate uses the full denominator, including failed RPCs.
    def percent(field):
        return round(100 * sum(_observed(c, field) for c in calls) / len(calls), 2)

    return dict(
        coverage_pct={k: percent(k) for k in FIELDS},
        literal_match_pct=round(
            100 * sum(p["literal"] == "match" for p in replies) / len(calls), 2
        ),
        rpc=dict(Counter(c["status"] for c in calls)),
        rpc_over=sum(c["rpc_ns"] >= RPC_NS for c in calls),
        empty=sum(not p["text"] for p in replies),
        invalid_metadata=sum(not p["metadata"] for p in replies),
        replay=dict(Counter(c["status"] for c in clocks)),
        replay_no_clock=sum(
            not c["replay"] or c["replay"]["ms"] is None for c in calls
        ),
        replay_over=sum(c["ms"] is not None and c["ms"] >= REPLAY_MS for c in clocks),
        **{
            k: dict(Counter(p[k] for p in replies))
            for k in ("base", "rates", "literal")
        },
        preparations=len(prep),
        prepare_ms=_cost(c["ns"] / 1e6 for c in prep),
        prepare_over=sum(c["ns"] >= PREPARE_NS for c in prep),
        prepare_late=sum(c["late"] for c in prep),
        prepare_loaded=sum(c["loaded"] for c in prep),
        prepare_returned=sum(c["returned"] for c in prep),
        evaluations=len(native),
        native_cold_ms=_cost(c["ns"] / 1e6 for c in native if not c["warm"]),
        native_warm_ms=_cost(c["ns"] / 1e6 for c in native if c["warm"]),
        native_over=sum(c["ns"] >= NATIVE_NS for c in native),
        native_late=sum(c["late"] for c in native),
        native_returned=sum(c["returned"] for c in native),
    )


def _summary(pairs):
    rows = [r for _, r in pairs]
    return dict(
        n=len(rows),
        parity=sum(good for good, _ in pairs),
        parity_pct=round(100 * sum(good for good, _ in pairs) / len(pairs), 2),
        **{k: _arm([r[k] for r in rows]) for k in "AB"},
        same={
            k: dict(
                equal=sum(r["same"][k] is True for r in rows),
                changed=sum(r["same"][k] is False for r in rows),
                unknown=sum(r["same"][k] is None for r in rows),
            )
            for k in FIELDS
        },
        costs_ms=_timings(rows),
        complete_costs_ms=_timings([r for good, r in pairs if good]),
    )


def agenda(samples, replica=1):
    require(
        len(samples) == COUNT and type(replica) is int and replica in REPLICAS,
        "rpc_schedule",
    )
    first = max(samples, key=lambda s: s.samples) if replica in (3, 4) else samples[0]
    return [(first, "BA" if replica == 4 else "AB")] + [
        (s, "BA" if i % 2 else "AB") for i, s in enumerate(samples)
    ]


def report(identity, samples, rows, replica=1):
    require(type(rows) is list and len(rows) == COUNT + 1, "rpc_rows")
    pairs = [(_parity(row, startup=i == 0), row) for i, row in enumerate(rows)]
    by = defaultdict(list)
    schedule = agenda(samples, replica)
    for (sample, order), pair in zip(schedule[1:], pairs[1:], strict=True):
        for key in (
            sample.bank,
            order,
            ("abstain", "light_on", "light_off", "desk_on", "desk_off")[
                sample.expected[0]
            ],
        ):
            by[key].append(pair)
    return dict(
        schema="wn10-review-uds-prepare-v1",
        replica=replica,
        startup_samples=schedule[0][0].samples,
        startup_order=schedule[0][1],
        identity=identity,
        synthetic_only=True,
        production_authorized=False,
        physical_actions_measured=False,
        independent_validation=False,
        all_equal=all(ok for ok, _ in pairs),
        budget_ms=dict(
            rpc=RPC_NS // 1_000_000,
            replay=REPLAY_MS,
            reply_margin=100,
            prepare=PREPARE_NS // 1_000_000,
            literal=NATIVE_NS // 1_000_000,
        ),
        clip_ms=dict(
            shortest=min(s.samples for s in samples) / 16,
            longest=max(s.samples for s in samples) / 16,
            **_cost(s.samples / 16 for s in samples),
        ),
        overall=_summary(pairs),
        startup=_summary(pairs[:1]),
        series=_summary(pairs[1:]),
        by={k: _summary(v) for k, v in by.items()},
        observations=rows,
    )

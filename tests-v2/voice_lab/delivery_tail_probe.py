"""FT68-V. Compare the isolated synthetic probe to three historical witnesses.

One row per scheduled delivery. First means first received, never first to
finish. A missing or multiple publication has no comparable probe. Raw states
(including on drift) remain visible. Only one equivalent, fully metered
publication can enter a comparison. This is capture comparability, not
admission. An unchanged ambiguity or leading veto remains a veto.

reply is the original RPC result, label its adjudication (possibly expired),
estimate the offline acoustic proxy. Neither an omitted RPC nor an unfinished
one is an Unspecified reply. No result fills a historical gap, proves the end
of speech or grants permission. The new timeline has no Brain or ASR clock.
"""

from collections import Counter
from itertools import pairwise
import struct
from uuid import UUID

import delivery_echo as echo
import delivery_echo_run as schedule
import delivery_echo_tables as tables
import delivery_signals as signals
import delivery_tail_observation as history
from experiment import require
from hybrid_run import encode, sha
from journey_clock import _unsigned
from journey_effects_house import fields
from journey_identity import digest
import journey_run as run
import journey_signal as signal
import transfer_score

SCHEMA = "nexa-synthetic-ft68-tails-v1"
OBSERVATIONS = "f78b8a473fdf648c346dcacb6fb84de875a3c9f204416f95ee42f18c51287a85"
_STATES = history._STATES
_DEFINITE = _STATES[1:]
_TIMES = ("received_us", "started_us", "ended_us")
# journey/array/feed.rs uses 80 ms frames and waits DRAIN after the first EOF.
_DRAIN_US = 1_800_000
_FRAME_US = 80_000
_RPC = (*_STATES, "error")
_CHANGED = tuple(
    f"{name}_changed"
    for name in (
        "room kind pcm samples shadow wake rms solo ambiguous leading_cut "
        "continues parent capture_stamp bound_stamp"
    ).split()
)
_WARNINGS = (
    "incomplete_frames reopened_mic not_published dropped unresolved "
    "playback_blocked eof_timeout subscribers publication_mismatch "
    "missing_capture missing_bound historical_incomplete historical_blocked "
    "historical_session_warning"
).split()
_COUNTS = ("commands", "ambient", "followup", *("rpc_" + s for s in _RPC))
_FLAGS = ("exact", "eligible", "delayed_poll", *_CHANGED, *_WARNINGS)


def _positions(cases, keys):
    require(
        type(keys) is list
        and 1 <= len(keys) <= 312
        and all(type(k) is str and k in cases for k in keys)
        and len(set(keys)) == len(keys)
        and sha(encode(cases)) == schedule.CASES,
        "ft68v_keys",
    )
    return {key: i for i, key in enumerate(cases)}


def _bind(cases, ledger, baseline, items, observations):
    _, delivered = tables._inventory(cases, ledger, baseline, items)
    summary = history.report(observations)
    require(
        sha(encode(list(items.items()))) == signals.ITEMS
        and sha(encode(dict(rows=[o._asdict() for o in observations], report=summary)))
        == OBSERVATIONS,
        "ft68v_seals",
    )
    for key, o in zip(cases, observations, strict=True):
        c, item = cases[key], items[key]
        require(
            (o.cohort, o.goal, o.split) == (c["cohort"], c["goal"], c["split"])
            and o.label == baseline[key]["labels"]["tail"]
            and (o.kind is None) == (item is None)
            and (
                item is None
                or (
                    o.kind == item["kind"]
                    and o.leading_cut is item["leading_speech_cut"]
                )
            ),
            "ft68v_binding",
        )
    return set(delivered)


def _uuid(s):
    if type(s) is not str or len(s) != 36:
        return False
    try:
        parsed = UUID(s)
    except ValueError:
        return False
    return str(parsed) == s and parsed.version == 4


def _command(c, pub, previous, elapsed, seen):
    fields(
        pub,
        "id room kind capture_epoch rate captured_ms bound_ms pcm_sha256 "
        "samples wake rms solo ambiguous leading_speech_cut continues parent "
        "shadow_sha256 shadow_ms received_us started_us ended_us state error",
    )
    key, parent = pub["id"], pub["parent"]
    require(
        _uuid(key)
        and key not in seen
        and pub["room"] in signal.ROOMS
        and _unsigned(pub["kind"])
        and pub["kind"] in (1, 5)
        and _unsigned(pub["capture_epoch"])
        and pub["capture_epoch"] == 0
        and _unsigned(pub["rate"])
        and pub["rate"] == 16000
        and _unsigned(pub["samples"])
        and 0 < pub["samples"] <= min(112000, c["samples"])
        and digest(pub["pcm_sha256"])
        and digest(pub["shadow_sha256"])
        and _unsigned(pub["shadow_ms"])
        and pub["shadow_ms"] < 2**32
        and all(
            type(pub[f]) is bool
            for f in ("solo", "ambiguous", "leading_speech_cut", "continues")
        )
        and (parent == "" or (pub["kind"] == 1 and _uuid(parent) and parent != key)),
        "ft68v_publication",
    )
    seen.add(key)
    for field in ("wake", "rms"):
        echo._f32(pub[field], 0, 1)
    captured, bound = pub["captured_ms"], pub["bound_ms"]
    state, error = pub["state"], pub["error"]
    require(
        _unsigned(captured)
        and _unsigned(bound)
        and (not captured or bound <= captured)
        and all(_unsigned(pub[f]) for f in _TIMES)
        and previous
        <= pub["received_us"]
        <= pub["started_us"]
        <= pub["ended_us"]
        <= elapsed
        and (
            (_unsigned(state) and state <= 2 and error is None)
            or (state is None and _unsigned(error) and 1 <= error <= 16)
        ),
        "ft68v_rpc",
    )
    return "error" if state is None else _STATES[state]


def _capture(case, audio, elapsed, commands):
    fields(
        audio,
        "frames rooms subscribers_at_start subscribers_at_stop eof_wait_us eof_timeout shutdown_us",
    )
    flags = set()
    signal.capture(case, audio, flags)
    require(
        all(
            _unsigned(audio[f])
            for f in (
                "subscribers_at_start",
                "subscribers_at_stop",
                "eof_wait_us",
                "shutdown_us",
            )
        )
        and audio["eof_timeout"] is (audio["eof_wait_us"] >= 2_000_000)
        and _DRAIN_US <= audio["eof_wait_us"]
        and audio["frames"] * _FRAME_US + audio["eof_wait_us"] + audio["shutdown_us"]
        <= elapsed,
        "ft68v_clock",
    )
    if audio["eof_timeout"]:
        flags.add("eof_timeout")
    if audio["subscribers_at_start"] != 1 or audio["subscribers_at_stop"] != 1:
        flags.add("subscribers")
    received = Counter(p["room"] for p in commands)
    for m in audio["rooms"]:
        resolved = sum(
            m[f] for f in ("published", "dropped", "no_speech", "incomplete", "yielded")
        )
        require(
            all(_unsigned(m[f]) for f in signal.COUNTERS)
            and all(us <= elapsed for name in signal.TIMINGS for us in m[name])
            and m["primary_high"] <= m["inferred"]
            and m["extra_high"] <= m["extra_frames"] <= m["inferred"]
            and (m["id"] == "escritorio" or not m["extra_frames"])
            and m["recovered"] <= m["selected"]
            and m["published"] <= m["selected"]
            and m["selected_unpublished"] == max(0, m["selected"] - m["published"])
            and m["unresolved_min"] == max(0, m["detected"] - resolved)
            and received[m["id"]] <= m["published"],
            "ft68v_meter",
        )
        if m["playback_blocked_frames"]:
            flags.add("playback_blocked")
        if received[m["id"]] != m["published"]:
            flags.add("publication_mismatch")
    return flags


def _differences(p, item, entry):
    # Compare wire f32, including signed zero. Match presence of timestamps,
    # never absolute clock values, shadow latency, or fresh UUIDs across runs.
    if p is None:
        return dict.fromkeys(_CHANGED, False)
    return dict(
        room_changed=p["room"] != "escritorio",
        kind_changed=p["kind"] != item["kind"],
        pcm_changed=p["pcm_sha256"] != entry["key"],
        samples_changed=p["samples"] != item["samples"],
        shadow_changed=p["shadow_sha256"] != sha(item["shadow"].encode()),
        wake_changed=struct.pack("<f", p["wake"]) != struct.pack("<f", item["score"]),
        rms_changed=struct.pack("<f", p["rms"]) != struct.pack("<f", item["rms"]),
        solo_changed=p["solo"] != item["solo"],
        ambiguous_changed=p["ambiguous"] != item["ambiguous"],
        leading_cut_changed=p["leading_speech_cut"] != item["leading_speech_cut"],
        continues_changed=p["continues"],
        parent_changed=bool(p["parent"]),
        capture_stamp_changed=bool(p["captured_ms"]) != (item["age_ms"] is not None),
        bound_stamp_changed=bool(p["bound_ms"]) != (item["bound_age_ms"] is not None),
    )


def _row(c, entry, condition, item, o, record, seen):
    fields(record, "schema case audio elapsed_us ambient followup commands")
    elapsed, commands = record["elapsed_us"], record["commands"]
    require(
        record["schema"] == SCHEMA
        and encode(record["case"]) == encode(condition)
        and all(_unsigned(record[f]) for f in ("elapsed_us", "ambient", "followup"))
        and type(commands) is list,
        "ft68v_record",
    )
    states, previous = [], 0
    for p in commands:
        states.append(_command(c, p, previous, elapsed, seen))
        previous = p["received_us"]
    # tail_probe.rs::collect polls pending lookups first. Report a start
    # after the next receipt as scheduling drift. Ties and inverted finishes
    # are valid and the packet order still determines the first publication.
    delayed_poll = any(
        old["started_us"] > new["received_us"] for old, new in pairwise(commands)
    )
    flags = _capture(c, record["audio"], elapsed, commands)
    p = commands[0] if commands else None
    first = states[0] if states else "absent"
    changes = _differences(p, item, entry)
    exact = len(commands) == 1 and not any(changes.values())
    warnings = {f: f in flags for f in _WARNINGS}
    warnings.update(
        missing_capture=bool(p and not p["captured_ms"]),
        missing_bound=bool(p and not p["bound_ms"]),
        historical_incomplete=not o.frames_complete,
        historical_blocked=o.playback_blocked,
        historical_session_warning=not o.session_ok,
    )
    return dict(
        position=o.position,
        kind=o.kind,
        leading_cut=o.leading_cut,
        ambiguous=item["ambiguous"],
        solo=item["solo"],
        commands=len(commands),
        ambient=record["ambient"],
        followup=record["followup"],
        delayed_poll=delayed_poll,
        first=first,
        first_error=p["error"] if p else None,
        probe=first if len(commands) <= 1 else "multiple",
        reply=o.reply,
        label=o.label,
        estimate=o.estimate,
        reason=o.reason,
        exact=exact,
        eligible=exact and not any(warnings.values()),
        elapsed_us=elapsed,
        **{f: p[f] if p else None for f in _TIMES},
        **{"rpc_" + s: states.count(s) for s in _RPC},
        **changes,
        **warnings,
    )


def verify(cases, ledger, baseline, items, observations, keys, records):
    """Verify the full inventory and each ordered probe. Discard transient UUIDs."""
    with run._evidence():
        positions = _positions(cases, keys)
        delivered = _bind(cases, ledger, baseline, items, observations)
        require(
            type(records) is list
            and len(records) == len(keys)
            and set(keys) <= delivered,
            "ft68v_schedule",
        )
        seen = set()
        return {
            k: _row(
                cases[k],
                ledger[k],
                baseline[k]["condition"],
                items[k],
                observations[positions[k]],
                r,
                seen,
            )
            for k, r in zip(keys, records, strict=True)
        }


def _check(row, position):
    fields(
        row,
        " ".join(
            (
                "position kind leading_cut ambiguous solo first first_error probe reply label estimate reason elapsed_us",
                *_TIMES,
                *_COUNTS,
                *_FLAGS,
            )
        ),
    )
    n, first, error = row["commands"], row["first"], row["first_error"]
    # Only kinds 1 and 5 are possible. A parent belongs to an observed
    # primary, whereas kind describes the historical publication.
    observed_primary = (row["kind"] == 1) != row["kind_changed"]
    require(
        _unsigned(row["position"])
        and row["position"] == position
        and _unsigned(row["kind"])
        and row["kind"] in (1, 5)
        and all(
            type(row[k]) is bool for k in ("leading_cut", "ambiguous", "solo", *_FLAGS)
        )
        and all(_unsigned(row[k]) for k in ("elapsed_us", *_COUNTS))
        and n == sum(row["rpc_" + s] for s in _RPC)
        and row["elapsed_us"] >= _DRAIN_US
        and (not row["delayed_poll"] or n > 1)
        and (not row["reopened_mic"] or row["incomplete_frames"])
        and (
            n > 0
            or not any(row[f] for f in (*_CHANGED, "missing_capture", "missing_bound"))
        )
        and (not row["parent_changed"] or observed_primary)
        and (first in _RPC and row["rpc_" + first] > 0 if n else first == "absent")
        and (
            error is None if first != "error" else _unsigned(error) and 1 <= error <= 16
        )
        and row["probe"] == ("multiple" if n > 1 else first)
        and row["reply"] != "absent"
        and row["label"] in history._LABELS[row["reply"]]
        and row["estimate"] != "absent"
        and row["reason"] in history._REASONS[row["estimate"]]
        and row["exact"] is (n == 1 and not any(row[f] for f in _CHANGED))
        and row["eligible"] is (row["exact"] and not any(row[f] for f in _WARNINGS)),
        "ft68v_projection",
    )
    require(
        (
            all(_unsigned(row[f]) for f in _TIMES)
            and row["received_us"]
            <= row["started_us"]
            <= row["ended_us"]
            <= row["elapsed_us"]
        )
        if n
        else all(row[f] is None for f in _TIMES),
        "ft68v_projection_clock",
    )


def _contrast(rows, field):
    # Separate denominators. In the historical label an Unspecified reply is
    # "unknown", but expired is not an observed state in that column.
    states = _STATES if field == "reply" else ("unknown", *_DEFINITE)
    pairs = Counter((r[field], r["probe"]) for r in rows if r["eligible"])
    eligible = pairs.total()
    reference = sum(n for (a, _), n in pairs.items() if a in states)
    probe = sum(n for (_, b), n in pairs.items() if b in _STATES)
    paired = sum(pairs[a, b] for a in states for b in _STATES)
    same = sum(pairs[s, s] for s in _DEFINITE)
    opposite = pairs["quiet", "continued"] + pairs["continued", "quiet"]
    return dict(
        ineligible=len(rows) - eligible,
        eligible=eligible,
        reference_available=reference,
        probe_available=probe,
        reference_available_only=reference - paired,
        probe_available_only=probe - paired,
        neither_available=eligible - reference - probe + paired,
        paired=paired,
        both_determinate=same + opposite,
        matched_determinate=same,
        opposite=opposite,
        quiet_to_continued=pairs["quiet", "continued"],
        continued_to_quiet=pairs["continued", "quiet"],
        probe_only=sum(pairs[states[0], s] for s in _DEFINITE),
        reference_only=sum(pairs[s, "unspecified"] for s in _DEFINITE),
        both_unresolved=pairs[states[0], "unspecified"],
    )


def _cell(rows):
    first = [r for r in rows if r["commands"]]
    eligible = [r for r in rows if r["eligible"]]
    return dict(
        waves=len(rows),
        **{
            f: sum(r[f] for r in rows)
            for f in (*_COUNTS, *_FLAGS, "leading_cut", "solo", "ambiguous")
        },
        **{
            f: dict(Counter(r[f] for r in rows))
            for f in ("probe", "first", "reply", "label", "estimate", "reason")
        },
        first_errors={
            str(code): sum(r["first_error"] == code for r in first)
            for code in range(1, 17)
        },
        first_timed=len(first),
        first_wait_us=sum(r["started_us"] - r["received_us"] for r in first),
        first_rpc_us=sum(r["ended_us"] - r["started_us"] for r in first),
        eligible_probe=dict(Counter(r["probe"] for r in eligible)),
        eligible_probe_by_reason={
            reason: dict(Counter(r["probe"] for r in eligible if r["reason"] == reason))
            for reason in (*history._REASONS["unknown"], "quiet", "adjacent")
        },
        **{"vs_" + f: _contrast(rows, f) for f in ("reply", "label", "estimate")},
    )


def report(cases, keys, verified):
    """Overlapping groups of scheduled historical deliveries, one pass only.

    Consume the direct result of verify. This projection checks consistency
    only. Revalidate the original receipts to authenticate a stored report.
    rpc_* counts all calls. first_* durations are totals over first_timed.
    delayed_poll counts waves with a start later than the next receipt.
    probe and first include raw diagnostics on drift. *_changed compares
    only the first publication to history. kind, leading_cut, ambiguous and
    solo describe the historical source, even on a missing probe. In vs_*,
    eligible partitions into paired, reference_available_only,
    probe_available_only and neither_available. An unavailable witness
    (e.g. expiry for label) differs from an unresolved state. paired
    requires two actual states. It partitions into matched_determinate,
    opposite, probe_only, reference_only and both_unresolved. Directions
    go from the historical column to the probe.
    """
    with run._evidence():
        positions = _positions(cases, keys)
        transfer_score._cases(cases)
        require(type(verified) is dict and list(verified) == keys, "ft68v_order")
        for k, r in verified.items():
            _check(r, positions[k])
        groups = {
            "all": lambda c, r: True,
            "request": lambda c, r: c["request"],
            "control": lambda c, r: not c["request"],
            "reference": lambda c, r: c["cohort"] == "reference",
            "variant": lambda c, r: c["cohort"] == "variant",
            "f02": lambda c, r: c["goal"] == "f02",
            "f02_literal": lambda c, r: c["goal"] == "f02"
            and c["cohort"] == "reference",
            "f02_variant": lambda c, r: c["goal"] == "f02" and c["cohort"] == "variant",
            "f11": lambda c, r: c["goal"] == "f11",
            "holdout": lambda c, r: c["split"] == "holdout",
            "holdout_request": lambda c, r: c["split"] == "holdout" and c["request"],
            "holdout_control": lambda c, r: c["split"] == "holdout"
            and not c["request"],
            "primary": lambda c, r: r["kind"] == 1,
            "secondary": lambda c, r: r["kind"] == 5,
            "leading_cut": lambda c, r: r["leading_cut"],
            "no_cut_flag": lambda c, r: not r["leading_cut"],
            "ambiguous": lambda c, r: r["ambiguous"],
            "not_requested": lambda c, r: r["reply"] == "not_requested",
        }
        return dict(
            groups={
                name: _cell([r for k, r in verified.items() if select(cases[k], r)])
                for name, select in groups.items()
            }
        )

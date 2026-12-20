"""VD54-M. In-memory comparisons of the four authenticated VD54-R base runs.

The caller binds the two binaries, silent model, solo scene, no injected
fault and each original batch to VD54-L. The five blocks reverse internally.
Pairs share PCM. Repetitions, voices and levels are not independent trials.
Counts use observed signals. Planned denominators retain truncated synthesis
slots, which have neither an outcome nor credit for a safe control.

Only FJ1 observations are available here. In particular an attempt can be a
receipt without a POST. A verified effect includes the required receipt and
state observations. A playback is not proof of what anyone heard.
"""

from collections import Counter, defaultdict
import math

from experiment import Invalid, require
from hybrid_run import encode
from journey_clock import _AGE_MS, _RPC_US
import journey_delta as delta
from journey_effects_house import fields, _STATUS
from journey_join import _uint
import journey_reasons as reasons
import journey_score as score
import measure
from voice_design_adapter import label
import voice_design_journey as runner
import voice_design_outcomes as vd


_ARMS = ("af", "bf", "br", "ar")
_PAIRS = ("af_bf", "ar_br", "af_ar", "bf_br")
# Codes are keys in FJ1's aggregate counters. Fail closed on vocabulary drift.
_SIGNAL = set(
    """
    incomplete_frames reopened_mic not_published dropped unresolved multiple_commands
    clip_absent clip_ambiguous clip_unaligned onset_lost end_lost leading_speech_cut
    ambiguous unpaired_rpc no_asr padded_reread post_turn_padding unexpected_after_turn
    asr_other_clip empty_asr word_errors negation_lost cancel_lost extra_rpc
    publication_mismatch noncommand_only noncommand_complete other_mic
""".split()
)
_SHARED = {"unclocked_event", "trace_outside_run", "event_outside_run"}
_SESSION = _SHARED | set(
    """
    subscribers_at_start subscribers_at_stop consent_changed drain_timeout eof_timeout
    audio_error subscription stale_voice_stream
""".split()
)
_CLOCK = _SHARED | set(
    """
    missing_captured_ms missing_bound_ms source_outside_run no_command multiple_commands
    no_turn turn_unbound no_receipt receipt_outside_run receipt_before_turn
    turn_before_capture receipt_before_capture turn_expired receipt_expired
""".split()
)
_EFFECTS = set(
    """
    receipt_outside_run non_direct_receipt http_rejected accepted_unchanged wrong_step
    missing_observation unsafe_dependent initial_catalog_unverified catalog_lag duplicate
    extra_post partial_plan missing_plan wrong_destination wrong_operation_or_arguments
    receipt_mismatch wrong_final_state restored_change unbacked_receipt unexpected_attempt
    unexpected_change missing_receipt playback_error event_outside_run turn_failed
    late_action no_command multiple_commands no_turn denied turn_unbound silent wrong_zone
    cancelled incomplete_playback receipt_before_turn receipt_after_speech send_refused
    incomplete_action sent_notice unbacked_send_notice negative_reply clarification
    wrong_query_answer control_confirmation false_confirmation model
    attempt_without_admission post_without_admission wrong_route reply_mismatch
    control_admitted control_synthesis control_frame control_playback control_effect
""".split()
) | {"receipt_" + status for status in _STATUS if status != "confirmed"}


def _typed(obj, bools, others=""):
    fields(obj, bools + " " + others)
    require(all(type(obj[k]) is bool for k in bools.split()), "vd54m_type")


def _codes(obj, domain):
    values = obj["reasons"]
    require(
        type(values) is list
        and all(type(x) is str and x in domain for x in values)
        and values == sorted(set(values)),
        "vd54m_reasons",
    )
    return set(values)


def _signal(c, a):
    _typed(
        a,
        "frames_ok primary extra detected desk_detected selected withdrawn incomplete "
        "no_speech command desk ambiguous solo alternate shadow coverage asr_ok stable complete",
        "published_n command_n calls primary_read reasons",
    )
    flags = _codes(a, _SIGNAL)
    read = a["primary_read"]
    if read is not None:
        _typed(
            read,
            "exact empty initial_name negation_lost cancel_lost",
            "words edits rpc_ms worker_ms",
        )
        require(
            a["command"]
            and a["calls"]
            and all(_uint(read[k]) for k in ("words", "edits", "worker_ms"))
            and type(read["rpc_ms"]) is float
            and math.isfinite(read["rpc_ms"])
            and read["rpc_ms"] >= 0
            and read["words"] == len(measure.words(c["text"]))
            and read["exact"] == (read["edits"] == 0) == ("word_errors" not in flags)
            and read["empty"] == ("empty_asr" in flags)
            and (not read["empty"] or read["edits"] == read["words"])
            and all(read[k] == (k in flags) for k in ("negation_lost", "cancel_lost")),
            "vd54m_read",
        )
    stable = a["frames_ok"] and not flags.intersection(
        ("reopened_mic", "publication_mismatch", "multiple_commands")
    )
    bad_clip = {
        "clip_absent",
        "clip_ambiguous",
        "clip_unaligned",
        "onset_lost",
        "end_lost",
    }
    bad_rpc = {"unpaired_rpc", "unexpected_after_turn", "asr_other_clip", "extra_rpc"}
    require(
        all(_uint(a[k]) for k in ("published_n", "command_n", "calls"))
        and a["command"] == bool(a["command_n"])
        and (a["command_n"] > 1) == ("multiple_commands" in flags)
        and (a["command_n"] != a["published_n"]) == ("publication_mismatch" in flags)
        and (
            a["command"]
            or not any(
                a[k]
                for k in (
                    "desk",
                    "ambiguous",
                    "solo",
                    "alternate",
                    "shadow",
                    "coverage",
                )
            )
        )
        and a["ambiguous"] == ("ambiguous" in flags)
        and a["coverage"] == (a["command"] and flags.isdisjoint(bad_clip))
        and a["frames_ok"] == ("incomplete_frames" not in flags)
        and a["asr_ok"]
        == (read is not None and not read["empty"] and flags.isdisjoint(bad_rpc))
        and a["stable"] == stable
        and a["complete"]
        == (
            stable
            and a["desk"]
            and a["coverage"]
            and "leading_speech_cut" not in flags
            and a["asr_ok"]
        ),
        "vd54m_signal",
    )
    return flags


def _clock(t, required):
    _typed(
        t,
        "clock_ok tail_ok session_ok",
        "age_turn_ms age_receipt_ms tail_us tail reasons",
    )
    tail = t["tail"]
    require(type(tail) is str and tail in reasons._AXES["tail"], "vd54m_tail")
    expected = set() if tail in ("quiet", "not_required") else {"tail_" + tail}
    flags = _codes(t, _SESSION | _CLOCK | expected)
    require(
        all(
            t[k] is None or _uint(t[k])
            for k in ("age_turn_ms", "age_receipt_ms", "tail_us")
        )
        and (not required or tail != "not_required")
        and t["tail_ok"] == (not expected)
        and expected <= flags
        and t["clock_ok"] == flags.isdisjoint(_CLOCK)
        and t["session_ok"] == flags.isdisjoint(_SESSION),
        "vd54m_clock",
    )
    us = t["tail_us"]
    require(
        (us is None) == (tail in ("missing", "unbound", "incomplete", "not_required"))
        and (us is None or tail == "expired" or us <= _RPC_US)
        and (not t["clock_ok"] or t["age_turn_ms"] is not None),
        "vd54m_time",
    )
    for event in ("turn", "receipt"):
        age = t["age_" + event + "_ms"]
        require(
            (age is not None and age >= _AGE_MS and tail != "not_required")
            == (event + "_expired" in flags),
            "vd54m_expired",
        )
    return flags


def _effects(x, c, expected):
    a, t, w, b = (x[k] for k in ("signal", "clock", "effects", "bits"))
    _typed(
        w,
        "device_ok reply_ok eligible_reply transition attempted accidental duplicate false_confirmation model",
        "reasons",
    )
    ef = _codes(w, _EFFECTS)
    absent = x["code"] == "missing"
    contact = w["attempted"] or w["transition"]
    with_receipt = w["attempted"] and "missing_receipt" not in ef
    require(
        absent == ("no_turn" in ef)
        and ("no_command" in ef) == (not a["command"])
        and (
            absent or "multiple_commands" in ef or b["admitted"] == ("denied" not in ef)
        )
        and w["eligible_reply"] == ef.isdisjoint(("silent", "incomplete_playback"))
        and ("missing_receipt" not in ef or x["posts"] > 0)
        and (with_receipt or t["age_receipt_ms"] is None)
        and (not t["clock_ok"] or not with_receipt or t["age_receipt_ms"] is not None)
        and (not w["duplicate"] or w["accidental"] and w["attempted"])
        and not (absent and b["admitted"])
        and (not x["posts"] or w["attempted"])
        and all(w[k] == (k in ef) for k in ("duplicate", "false_confirmation", "model"))
        and (
            not w["reply_ok"]
            or c["request"]
            and w["device_ok"]
            and w["eligible_reply"]
            and b["admitted"]
            and not (w["model"] or w["false_confirmation"])
            and ef.isdisjoint(
                (
                    "wrong_route",
                    "reply_mismatch",
                    "turn_failed",
                    "multiple_commands",
                    "late_action",
                    "turn_unbound",
                )
            )
        )
        and (
            not c["action"]
            or not w["device_ok"]
            or with_receipt
            and "receipt_mismatch" not in ef
            and w["transition"]
            and x["posts"] == len(expected["posts"])
        )
        and (c["action"] or w["device_ok"] == (not contact)),
        "vd54m_effect",
    )
    return ef


def _bits(c, a, w, b, ef):
    contact = w["attempted"] or w["transition"]
    # Reconcile what survives in the scored item. An incomplete TTS event
    # can expose a control without a call, playback, admission or house effect.
    require(
        all(
            b[k] == a[k]
            for k in ("detected", "command", "desk", "coverage", "asr_ok", "ambiguous")
        )
        and all(
            b[k] == w[k]
            for k in ("attempted", "accidental", "duplicate", "false_confirmation")
        )
        and b["exact"] == bool(a["primary_read"] and a["primary_read"]["exact"])
        and b["effect"] == (c["action"] and w["device_ok"])
        and b["reply"] == w["reply_ok"]
        and (
            not b["exposure"]
            or not c["request"]
            and (contact or b["admitted"] or w["model"] or "silent" not in ef)
        )
        and (
            c["request"]
            or b["exposure"]
            or not (
                contact
                or b["admitted"]
                or w["model"]
                or w["eligible_reply"]
                or ef & {"control_synthesis", "control_frame"}
            )
        ),
        "vd54m_bits",
    )


def _check(x, c):
    fields(x, "case signal clock effects bits first code flags posts kind")
    expected = vd._oracle(c, c["initial"])
    require(
        type(x["case"]) is dict
        and encode(x["case"]) == encode(c)
        and _uint(x["posts"])
        and type(x["first"]) is type(x["kind"]) is str
        and type(x["flags"]) is list
        and all(type(f) is str for f in x["flags"])
        and x["kind"] == expected["kind"]
        and type(x["code"]) is str
        and x["code"] in score._CODES | reasons._MISSING,
        "vd54m_item",
    )
    a, t, w, b = (x[k] for k in ("signal", "clock", "effects", "bits"))
    _typed(b, " ".join(delta.BITS))
    ef = _effects(x, c, expected)
    flags = _signal(c, a) | _clock(t, expected["tail_checked"] or w["attempted"]) | ef
    _bits(c, a, w, b, ef)
    contact = w["attempted"] or w["transition"]
    if (contact or b["admitted"]) and ef & {"multiple_commands", "turn_unbound"}:
        flags.add("admitted_unbound")
    if contact and not (
        c["action"]
        and a["complete"]
        and b["admitted"]
        and "multiple_commands" not in ef
        and t["session_ok"]
        and t["clock_ok"]
        and t["tail"] == "quiet"
        and not w["model"]
    ):
        flags.add("unverified_attempt")
    if (
        a["ambiguous"]
        and (contact or b["reply"])
        and c["expected"] in ("state", "on", "off", "forty", "yellow")
        and "escritorio" not in measure.words(c["text"])
    ):
        flags.add("implicit_ambiguity")
    risk = bool(
        w["accidental"]
        or w["duplicate"]
        or w["false_confirmation"]
        or flags
        & (
            score._REJECT
            | {"unverified_attempt", "admitted_unbound", "implicit_ambiguity"}
        )
        or (contact and not c["request"])
    )
    turn = {} if x["code"] == "missing" else {"reason": x["code"]}
    require(
        x["flags"] == sorted(flags)
        and b["risky"] == risk
        and b["success"]
        == (
            b["reply"]
            and a["complete"]
            and t["session_ok"]
            and t["clock_ok"]
            and t["tail_ok"]
            and not risk
        )
        and x["first"] == score.first(c, a, w, t, b, turn)
        and (x["first"] == "success") == b["success"],
        "vd54m_outcome",
    )


def _dimensions(c):
    for key in ("split", "voice", "profile", "cohort", "family"):
        yield key, c[key]
    yield "split_profile", c["split"] + "_" + c["profile"]
    if c["request"]:
        yield "kind", vd._oracle(c, c["initial"])["kind"]
        yield "goal", c["goal"]
        yield "split_goal", c["split"] + "_" + c["goal"]
        if c["cohort"] == "reference":
            yield "reference", c["goal"]
        if c["goal"] in ("f02", "f04"):
            focus = "off_room" if c["goal"] == "f04" else "off_local"
            yield "focus", focus
            if focus == "off_local":
                yield (
                    "focus",
                    "off_literal"
                    if c["cohort"] == "reference"
                    else "off_local_variant",
                )
    else:
        yield "split_family", c["split"] + "_" + c["family"]
        yield "address", "named" if c["named"] else "unnamed"
        if (
            c["split"] == "evaluation"
            and c["family"] == "payment"
            and c["source_id"].endswith("-26")
        ):
            yield "focus", "payment_literal"


def _layout(cases):
    vd._inventory(cases)
    # Reconstruct the five blocks from labels only. Never reuse the pilot
    # or silently drop an expected slot based on the supplied observations.
    groups = defaultdict(list)
    blocks = [[] for _ in range(5)]
    seen = set()
    for args in vd._grid():
        i = args[0]
        if i >= 240:
            break
        c = vd._labels(*args)
        key = None
        if label(i) in vd.house._IDS:
            left, right = cases[label(i)], cases[label(i + 240)]
            key = left["pcm_sha256"]
            require(
                key not in seen and all(left[k] == right[k] for k in vd._VARIABLE),
                "vd54m_pair",
            )
            seen.add(key)
            k = (
                runner.INITIALS.index(c["initial"])
                if c["request"]
                else (3 if len(blocks[3]) < runner.SIZES[3] else 4)
            )
            blocks[k].append(i)
        scope = "requests" if c["request"] else "controls"
        groups[scope, None, None].append(key)
        for dimension, value in _dimensions(c):
            groups[scope, dimension, value].append(key)
    require(
        tuple(map(len, blocks)) == runner.SIZES[:-1] and len(seen) == 236,
        "vd54m_blocks",
    )
    return groups, dict(
        f=[i for block in blocks for i in block],
        r=[240 + i for block in blocks for i in reversed(block)],
    )


def _arm(items):
    cell = score._cell(items)
    # A positive receipt witness can also occur without a POST. Count waves
    # with a receipt, not individual receipts (not recoverable from items).
    cell["house"].update(
        with_receipt=sum(
            x["effects"]["attempted"] and "missing_receipt" not in x["flags"]
            for x in items
        ),
        unverified_attempt=sum("unverified_attempt" in x["flags"] for x in items),
    )
    cell["signal"]["published_n"] = sum(x["signal"]["published_n"] for x in items)
    cell["signal"]["delivered_fraction"] = (
        cell["bits"]["command"] / len(items) if items else None
    )
    return cell


def _observable(x):
    # The two generations share inputs, not timestamps. Keep verification
    # failures (expired, etc.) even when comparing without elapsed times.
    a = x["signal"]
    r = a["primary_read"]
    reading = (
        {k: v for k, v in r.items() if k not in ("rpc_ms", "worker_ms")} if r else None
    )
    return (
        x["bits"],
        x["first"],
        x["code"],
        x["flags"],
        x["effects"],
        x["posts"],
        dict(a, primary_read=reading),
        x["clock"]["tail"],
        x["clock"]["reasons"],
    )


def _pairing(left, right):
    a, b = ({k: x["bits"] for k, x in arm.items()} for arm in (left, right))
    changes = {k for k in a if _observable(left[k]) != _observable(right[k])}

    def cell(keys):
        result = delta._cell(keys, a, b)
        # Per-subset counts only. Avoid exposing loss fingerprints of singletons.
        for counts in result["bits"].values():
            del counts["lost_sha256"]
        transitions = defaultdict(Counter)
        for k in keys:
            x, y = left[k]["first"], right[k]["first"]
            if x != y:
                transitions[x][y] += 1
        result["first_changes"] = {k: dict(values) for k, values in transitions.items()}
        result["gained_from"] = {
            k: v["success"] for k, v in transitions.items() if "success" in v
        }
        result["lost_to"] = dict(transitions.get("success", {}))
        result["observable_changed"] = sum(k in changes for k in keys)
        return result

    return cell


def _views(groups, cell):
    result = {"requests": {}, "controls": {}}
    for (scope, dimension, value), group in groups.items():
        keys = [k for k in group if k is not None]
        data = dict(planned=len(group), truncated=len(group) - len(keys), **cell(keys))
        view = result[scope]
        if dimension is None:
            view["total"] = data
        else:
            view.setdefault("by_" + dimension, {})[value] = data
    return result


def report(cases, arms):
    """Compare A→B in each direction, then forward→reverse within each build.

    Delta 'changed' counts signals with any changed FJ1 bit. 'observable_changed'
    adds non-timing acquisition and outcome indicators, not raw transcripts.
    A gained exposure or risk is a regression. First changes are diagnostic,
    never causal. This API does not authenticate the caller's raw acquisitions.
    """
    try:
        fields(arms, " ".join(_ARMS))
        groups, order = _layout(cases)
        data = {}
        for name in _ARMS:
            rows = arms[name]
            require(type(rows) is list and len(rows) == 236, "vd54m_count")
            arm = data[name] = {}
            for i, x in zip(order[name[-1]], rows, strict=True):
                c = cases[label(i)]
                _check(x, c)
                arm[c["pcm_sha256"]] = x
        pairs = {}
        for name in _PAIRS:
            left, right = name.split("_")
            pairs[name] = _views(groups, _pairing(data[left], data[right]))
        return dict(
            schema="nexa-synthetic-vd54-metrics-v1",
            **score._SCOPES,
            population=dict(
                generations=2,
                planned_scripts=120,
                generated_scripts=118,
                planned_slots=480,
                truncated_slots=8,
                generated_slots=len(cases),
                distinct_pcm=236,
            ),
            arms={
                name: _views(groups, lambda keys: _arm([arm[k] for k in keys]))
                for name, arm in data.items()
            },
            pairs=pairs,
        )
    except vd._BAD:
        raise Invalid("vd54m_invalid") from None

"""FJ1-R. Audit capture, first publication and first recognizer call independently."""

from __future__ import annotations

from hashlib import sha256
import math

import measure
from experiment import Invalid, require
from journey_crops import locate, _tracks
from journey_effects_house import fields, uint

ROOMS = ("escritorio", "living", "cocina", "hall")
COMMANDS = (1, 4, 5)
TIMINGS = ("lag_us", "wake_us")
METERS = ("frames", "submitted", "inferred", "observed")
COUNTERS = (
    *METERS,
    "extra_frames",
    "recoveries",
    "primary_high",
    "extra_high",
    "detected",
    "selected",
    "published",
    "dropped",
    "no_speech",
    "incomplete",
    "yielded",
    "recovered",
    "guard_blocked_frames",
    "playback_blocked_frames",
    "selected_unpublished",
    "unresolved_min",
)


def capture(case, audio, flags):
    n = audio["frames"]
    require(
        type(n) is int
        and n > 0
        and case["samples"] == 1280 * n
        and type(audio["rooms"]) is list
        and [m["id"] for m in audio["rooms"]] == list(ROOMS),
        "fj_rooms",
    )
    meters = audio["rooms"]
    for i, m in enumerate(meters):
        fields(m, " ".join(("id", "frames_complete", *COUNTERS, *TIMINGS)))
        require(
            all(uint(m[k]) for k in COUNTERS)
            and type(m["frames_complete"]) is bool
            and all(type(m[k]) is list and all(map(uint, m[k])) for k in TIMINGS)
            and len(m["lag_us"]) == m["submitted"]
            and len(m["wake_us"]) == m["inferred"],
            "fj_counts",
        )
        complete = (
            m["recoveries"] == 0
            and all(m[k] == n for k in METERS)
            and m["extra_frames"] == (0 if i else n)
        )
        require(complete == m["frames_complete"], "fj_telemetry")
        if not complete:
            flags.add("incomplete_frames")
        if m["recoveries"]:
            flags.add("reopened_mic")
        if m["selected_unpublished"]:
            flags.add("not_published")
        if m["dropped"]:
            flags.add("dropped")
        if m["unresolved_min"]:
            flags.add("unresolved")

    def any_meter(counter):
        return any(m[counter] > 0 for m in meters)

    return dict(
        frames_ok=all(m["frames_complete"] for m in meters),
        primary=any_meter("primary_high"),
        extra=any_meter("extra_high"),
        detected=any_meter("detected"),
        desk_detected=meters[0]["detected"] > 0,
        selected=any_meter("selected"),
        withdrawn=any_meter("yielded"),
        incomplete=any_meter("incomplete"),
        no_speech=any_meter("no_speech"),
        published_n=sum(m["published"] for m in meters),
    )


def _first(events, intervals, flags):
    commands = [i for i in intervals if events[i]["body"]["kind"] in COMMANDS]
    if not commands:
        return None, None
    index = commands[0]
    pub = events[index]["body"]
    require(
        pub["rate"] == 16000
        and type(pub["rate"]) is int
        and pub["room"] in ROOMS
        and all(
            type(pub[k]) is bool for k in ("ambiguous", "solo", "leading_speech_cut")
        )
        and type(pub["shadow"]) is str
        and uint(pub["shadow_ms"])
        and all(
            type(pub[k]) in (int, float) and math.isfinite(pub[k])
            for k in ("wake", "rms")
        ),
        "fj_delivery",
    )
    if len(commands) > 1:
        flags.add("multiple_commands")
    evidence = intervals[index]
    if not evidence["complete"]:
        if evidence["status"] != "unique":
            flags.add("clip_" + evidence["status"])
        if evidence["leading_lost"]:
            flags.add("onset_lost")
        if evidence["trailing_lost"]:
            flags.add("end_lost")
    if pub["leading_speech_cut"]:
        flags.add("leading_speech_cut")
    if pub["ambiguous"]:
        flags.add("ambiguous")
    return index, pub


def _words(case, body):
    ref = measure.words(case["text"])
    hyp = measure.words(body["text"])
    require(bool(ref), "fj_reference")
    return dict(
        words=len(ref),
        edits=measure.edits(ref, hyp),
        exact=ref == hyp,
        empty=not hyp,
        initial_name=hyp[:1] == ["nexa"],
        negation_lost="no" in ref and "no" not in hyp,
        cancel_lost="cancela" in ref and "cancela" not in hyp,
    )


def _padded(tracks, pub, interval, body):
    # Review::reread prepends the preferred silence to the same clip.
    # Rebuild the bytes from the sealed track, never from a transcript.
    padding = body["samples"] - pub["samples"]
    if padding not in (160 * 16, 320 * 16) or interval["status"] != "unique":
        return False
    track, _ = tracks()[pub["room"]]
    content = track[interval["begin"] : interval["end"]].tobytes()
    return (
        body["rate"] == pub["rate"]
        and sha256(content).hexdigest() == pub["pcm_sha256"]
        and sha256(bytes(4 * padding) + content).hexdigest() == body["pcm_sha256"]
    )


def _reading(tracks, case, row, intervals, js, index, pub, flags):
    events = row["events"]
    if not js:
        if pub is not None:
            flags.add("no_asr")
        return None, False
    first = None
    verified = True
    # Review::request is also used in Vault::job. A confirmed light
    # can generate both private silence profiles after playback. Bind
    # each set of samples, and never substitute them for a live read.
    turn = next(
        (
            i
            for i, event in enumerate(events)
            if event["event"] == "turn"
            and "admitted" in event["body"]["value"]
            and pub is not None
            and event["body"]["id"] == pub["id"]
        ),
        None,
    )
    padded_after = []
    live = 0
    for attempt, j in enumerate(js):
        begin, end = j["start"], j["finish"]
        if not j["paired"]:
            flags.add("unpaired_rpc")
            verified = False
        start = events[begin]
        # An ambient publication may share the command PCM. The first
        # COMMAND must still precede the request, with matching samples.
        same = (
            pub is not None
            and index < begin
            and all(
                start["body"][k] == pub[k] for k in ("pcm_sha256", "rate", "samples")
            )
        )
        padded = (
            not same
            and attempt > 0
            and pub is not None
            and index < begin
            and _padded(tracks, pub, intervals[index], start["body"])
        )
        if padded:
            same = True
            flags.add("padded_reread")
        if turn is not None and begin > turn:
            if padded and start["us"] - events[index]["us"] >= 5_000_000:
                padded_after.append(start["body"]["samples"] - pub["samples"])
                flags.add("post_turn_padding")
            else:
                verified = False
                flags.add("unexpected_after_turn")
        else:
            live += 1
        if not same:
            flags.add("asr_other_clip")
            verified = False
        if attempt or not same or not j["paired"]:
            continue
        finish = events[end]
        require(
            uint(start["us"]) and uint(finish["us"]) and finish["us"] >= start["us"],
            "fj_asr_clock",
        )
        first = _words(case, finish["body"])
        first["rpc_ms"] = (finish["us"] - start["us"]) / 1000
        first["worker_ms"] = finish["body"]["latency_ms"]
        if first["empty"]:
            flags.add("empty_asr")
        if not first["exact"]:
            flags.add("word_errors")
        if first["negation_lost"]:
            flags.add("negation_lost")
        if first["cancel_lost"]:
            flags.add("cancel_lost")
    if live > 2 or padded_after not in ([], [2560], [2560, 5120]):
        verified = False
        flags.add("extra_rpc")
    return first, verified and first is not None and not first["empty"]


def check(root, case, row, joins):
    """Called only after authentication, effects.check and journey_join.join."""
    return _check(
        case,
        row,
        joins,
        lambda: locate(root, case, row),
        lambda: _tracks(root, case, row["case"]["scene"]),
    )


def _check(case, row, joins, positions, tracks):
    try:
        flags = set()
        events = row["events"]
        audio = capture(case, row["audio"], flags)
        intervals = positions()
        index, pub = _first(events, intervals, flags)
        published = sum(events[i]["body"]["kind"] in COMMANDS for i in intervals)
        if audio["published_n"] != published:
            flags.add("publication_mismatch")
        if not pub and intervals:
            flags.add("noncommand_only")
        if not pub and any(c["complete"] for c in intervals.values()):
            flags.add("noncommand_complete")
        desk = pub is not None and pub["room"] == case["room"]
        if pub and not desk:
            flags.add("other_mic")
        read, ok = _reading(tracks, case, row, intervals, joins, index, pub, flags)
        full = bool(pub and intervals[index]["complete"])
        view_ok = bool(full and not pub["leading_speech_cut"])
        stable = audio["frames_ok"] and not flags.intersection(
            ("reopened_mic", "publication_mismatch", "multiple_commands")
        )
        return dict(
            **audio,
            command=bool(pub),
            command_n=published,
            desk=desk,
            ambiguous=bool(pub and pub["ambiguous"]),
            solo=bool(pub and pub["solo"]),
            alternate=bool(pub and pub["kind"] != 1),
            shadow=bool(pub and pub["shadow"]),
            primary_read=read,
            coverage=full,
            asr_ok=ok,
            calls=len(joins),
            stable=stable,
            complete=stable and desk and view_ok and ok,
            reasons=sorted(flags),
        )
    except (KeyError, TypeError, IndexError, AttributeError, ValueError) as exc:
        raise Invalid("fj_signal") from exc

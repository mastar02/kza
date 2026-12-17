"""FJ1-R. Descriptive clocks for already checked observations, never success.

Trace.us measures reception at the synthetic bridge. TestClock stamps are
used only for ages. In particular, the observed playback end is a mock RPC
receipt, not the time of an audible response. The worker's own latency is
not GPU occupancy. Neither feed position nor a clip bound times the command.
"""

from collections import Counter

from experiment import Invalid, require
import journey_clock as clock
import journey_effects as effects
import journey_signal as signal
import measure

_FIELDS = (
    "publication_to_asr_start",
    "publication_to_asr_end",
    "asr_rpc",
    "asr_worker",
    "publication_to_turn_received",
    "publication_to_tts_started_received",
    "publication_to_tts_completed_received",
    "publication_to_mock_play_end",
    "age_turn",
    "age_last_receipt_bound",
    "tail_rpc",
)


def _primary(records, publication, read, until, add, flags):
    if read is None:
        flags.add("no_paired_primary")
        return publication[0]
    require(records["asr"], "fj_times_primary")
    begin, request = records["asr"][0]
    replies = [(i, e) for i, e in records["asr_end"] if e["body"]["start"] == begin]
    require(len(replies) == 1, "fj_times_reply")
    end, response = replies[0]
    require(
        publication[0] < begin < end
        and all(
            request["body"][k] == publication[1]["body"][k]
            for k in ("rate", "pcm_sha256", "samples")
        )
        and clock._unsigned(response["body"]["start"])
        and clock._unsigned(response["body"]["latency_ms"])
        and read["worker_ms"] == response["body"]["latency_ms"]
        and read["rpc_ms"] == (response["us"] - request["us"]) / 1000,
        "fj_times_primary",
    )
    # An ASR request has a sample hash but no command ID. A later request,
    # even for the same bytes, cannot repair the first one.
    if end >= until:
        flags.add("primary_after_boundary")
        return publication[0]
    add("publication_to_asr_start", request)
    add("publication_to_asr_end", response)
    add("asr_rpc", response, request)
    return end


def _response(row, records, pub, turn, earliest, add, flags):
    """One ordered live stream. The playback client reports independently."""
    bound = set()
    first, tts, stops = effects._turns(row, pub["room"], bound)
    complete = effects._playback(row, first, tts, stops, "zone_" + pub["room"], bound)
    if not tts:
        flags.add("no_tts")
        return
    if not (
        len(tts) <= 2
        and first[0] < tts[0][0]
        and tts[0][1]["value"]["status"] == "started"
        and all(
            b["id"] == pub["id"]
            and b["room"] == pub["room"]
            and turn["emitted_ms"] <= b["emitted_ms"] <= row["end_ms"]
            for _, b in tts
        )
        and (
            len(tts) == 1
            or (
                tts[1][1]["value"]["status"] != "started"
                and tts[1][1]["emitted_ms"] >= tts[0][1]["emitted_ms"]
            )
        )
    ):
        flags.add("tts_unbound")
        return
    add("publication_to_tts_started_received", row["events"][tts[0][0]])
    if len(tts) == 2 and tts[1][1]["value"]["status"] == "completed":
        add("publication_to_tts_completed_received", row["events"][tts[1][0]])
    # play_end can precede reception of both turn and started. Its own ID
    # binds it to every mock chunk, not directly to a conversation.
    # It must still follow the command's paired ASR and tail responses,
    # recorded synchronously before returning to Brain (journey/links.rs).
    if complete:
        at, stop = records["play_end"][0]
        if earliest < at < tts[1][0]:
            add("publication_to_mock_play_end", stop)
            return
    flags.add("mock_play_unbound")


def _command(row, checked, evidence, flags):
    session = set()
    clock._session(row, session)
    records = clock._events(row, session, flags)
    captured, turn = clock._bind(row, records, flags, session)
    tail, duration = clock._tail(records, turn, checked["tail"] != "not_required")
    ages = clock._ages(
        row,
        captured,
        turn,
        "no_receipt" in checked["reasons"],
        tail != "not_required",
        flags,
    )
    pubs = records["publication"]
    require(
        evidence["command"] is bool(pubs)
        and evidence["command_n"] == len(pubs)
        and checked["tail"] == tail
        and checked["tail_us"] == duration
        and (checked["age_turn_ms"], checked["age_receipt_ms"]) == ages,
        "fj_times_alignment",
    )
    flags.update(session)
    if tail not in ("quiet", "not_required"):
        flags.add("tail_" + tail)
    if evidence["published_n"] != len(pubs):
        flags.add("publication_mismatch")
    if not pubs:
        return {}
    _, publication = pubs[0]
    pub = publication["body"]
    timings = {}
    # Match the same envelope as journey_clock. A lost timestamp invalidates
    # only intervals needing it. Never infer a receipt time from emitted_ms.
    limit = 1000 * (row["end_ms"] - row["origin_ms"] + 1)

    def add(name, end, start=publication):
        a, b = start["us"], end["us"]
        if a is not None and b is not None and a <= b < limit:
            timings[name] = (b - a) / 1000

    next_pub = pubs[1][0] if len(pubs) > 1 else len(row["events"])
    turns = records["turn"]
    until = min(next_pub, turns[0][0]) if turns else next_pub
    earliest = _primary(records, pubs[0], evidence["primary_read"], until, add, flags)
    if "asr_rpc" in timings:
        timings["asr_worker"] = evidence["primary_read"]["worker_ms"]

    if not turn or turns[0][0] >= next_pub:
        return timings
    if duration is not None:
        earliest = max(earliest, records["tail_end"][0][0])
        add("tail_rpc", records["tail_end"][0][1], records["tail"][0][1])

    def inside(t):
        return t is not None and row["origin_ms"] <= t <= row["end_ms"]

    if not inside(turn["emitted_ms"]):
        return timings
    add("publication_to_turn_received", turns[0][1])
    if inside(captured) and ages[0] is not None:
        timings["age_turn"] = ages[0]
    if len(pubs) != 1 or len(turns) != 1:
        return timings
    # History roots have no conversation ID. Only bound the age of the last
    # direct receipt in a single-command case, never the dispatch instant.
    if (
        "age_turn" in timings
        and ages[1] is not None
        and not flags.intersection(("receipt_before_turn", "receipt_outside_run"))
        and all(r["request_id"].startswith("voice-") for r in row["history"]["roots"])
    ):
        timings["age_last_receipt_bound"] = ages[1]
    _response(row, records, pub, turn, earliest, add, flags)
    return timings


def _mic(rows, index):
    fields = (*signal.METERS, "extra_frames")
    counts = Counter(dict.fromkeys(signal.COUNTERS, 0))
    short = Counter(dict.fromkeys(fields, 0))
    extra = short.copy()
    lag, wake = [], []
    complete = reopened = expected = 0
    for row in rows:
        audio = row["audio"]
        n, m = audio["frames"], audio["rooms"][index]
        expected += n
        complete += m["frames_complete"]
        counts.update({k: m[k] for k in signal.COUNTERS})
        for k in fields:
            target = 0 if k == "extra_frames" and index else n
            short[k] += max(0, target - m[k])
            extra[k] += max(0, m[k] - target)
        # These vectors have no generation marker. Keep the counts even
        # when a reopen prevents attributing their samples to a single run.
        if m["recoveries"]:
            reopened += 1
            continue
        lag.extend(t / 1000 for t in m["lag_us"])
        wake.extend(t / 1000 for t in m["wake_us"])
    return dict(
        expected_frames=expected,
        complete_waves=complete,
        reopened_waves=reopened,
        counts=dict(counts),
        missing_frames=dict(short),
        extra_counts=dict(extra),
        excluded_lag=counts["submitted"] - len(lag),
        excluded_wake=counts["inferred"] - len(wake),
        lag_ms=measure.percentiles(lag),
        wake_ms=measure.percentiles(wake),
    )


def summarize(rows, clocks, signals) -> dict:
    """One ordered block after clock.check and signal.check.

    Missing counts are over waves with a first command and include stages
    that may not apply. Tail states separately identify unnecessary calls.
    No percentile is computed from other percentiles.
    """
    require(
        all(type(v) is list for v in (rows, clocks, signals))
        and len(rows) == len(clocks) == len(signals),
        "fj_times_inputs",
    )
    gaps, tails = Counter(), Counter()
    timings = {key: [] for key in _FIELDS}
    rig = {"eof_wait": [], "shutdown": []}
    commands = 0
    try:
        for row, checked, evidence in zip(rows, clocks, signals, strict=True):
            flags = set()
            audio = row["audio"]
            projection = signal.capture(
                dict(samples=audio["frames"] * 1280), audio, flags
            )
            require(
                all(evidence[k] == v for k, v in projection.items()), "fj_times_meter"
            )
            # These durations start at the first producer's final frame
            # and at shutdown respectively. Neither is time to reply.
            for name, values in rig.items():
                us = audio.get(name + "_us")
                if us is None:
                    flags.add("missing_" + name)
                    continue
                require(clock._unsigned(us), "fj_times_rig")
                if name == "eof_wait":
                    require(audio["eof_timeout"] is (us >= 2_000_000), "fj_times_eof")
                values.append(us / 1000)
            sample = _command(row, checked, evidence, flags)
            commands += evidence["command"]
            tails[checked["tail"]] += 1
            gaps.update(sorted(flags))
            for k, v in sample.items():
                timings[k].append(v)
        return dict(
            waves=len(rows),
            commands=commands,
            timing_ms={k: measure.percentiles(v) for k, v in timings.items()},
            rig_ms={k: measure.percentiles(v) for k, v in rig.items()},
            missing={k: commands - len(v) for k, v in timings.items()},
            gaps=dict(gaps),
            tail=dict(tails),
            microphones={room: _mic(rows, i) for i, room in enumerate(signal.ROOMS)},
        )
    except (KeyError, IndexError, TypeError, AttributeError, ValueError, OverflowError):
        raise Invalid("fj_times_malformed") from None

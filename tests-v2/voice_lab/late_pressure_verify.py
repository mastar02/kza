"""Check every LP1 event against its ordered, bit-exact synthetic input."""

import math

from experiment import require
from late_pressure_inputs import (
    FRAME,
    HISTORY,
    F32,
    arms,
    binder,
    bits,
    cache,
    sha,
)

EVENTS = ("detected", "selected", "incomplete", "no_speech", "yielded", "blocked")
TERMINAL = ("selected", "incomplete", "no_speech", "yielded")
STATES = "NSC"
CLIP = set("start end kind pcm score rms solo cut ambiguous".split())


def integer(n):
    return type(n) is int and 0 <= n < 2**64


def timeline(trace, ticks, scores, pulse):
    require(
        trace.keys()
        == set(EVENTS)
        | {"states", "published", "dropped", "voice", "denied", "denied_voice"}
        and integer(trace["published"])
        and integer(trace["dropped"])
        and type(trace["states"]) is str
        and len(trace["states"]) == len(ticks)
        and set(trace["states"]) <= set(STATES)
        and trace["states"].startswith("N"),
        "bad_timeline",
    )
    for name in EVENTS:
        seq = trace[name]
        require(
            type(seq) is list
            and all(integer(i) and i < len(ticks) for i in seq)
            and seq == sorted(set(seq)),
            "event_order",
        )
    detected, blocked = trace["detected"], set(trace["blocked"])
    require(
        not set(detected) & blocked
        and all(
            cache.probability(scores[i]) >= binder.THRESHOLD
            for i in (*detected, *blocked)
        )
        and (pulse is None or (detected and detected[0] == pulse)),
        "impossible_detection",
    )
    voiced = {i for i, t in enumerate(ticks) if cache.probability(t.vad) >= 0.5}
    groups = [
        {i for i, state in enumerate(trace["states"]) if state == code}
        for code in STATES
    ]
    require(
        not groups[0] & blocked
        and binder.same(trace["voice"], [len(group & voiced) for group in groups])
        and binder.same(trace["denied"], [len(group & blocked) for group in groups[1:]])
        and binder.same(
            trace["denied_voice"],
            [len(group & blocked & voiced) for group in groups[1:]],
        ),
        "guard_partition",
    )
    terminal = sorted(i for name in TERMINAL for i in trace[name])
    # There can be an open claim at the actual end of the WAV. Do not
    # extend the stream to manufacture a rejection or a publication.
    require(
        len(trace["selected"]) == trace["published"]
        and len(terminal) == len(set(terminal))
        and len(terminal) <= len(detected) <= len(terminal) + trace["dropped"] + 1
        and all(i >= detected[n] for n, i in enumerate(terminal)),
        "wake_balance",
    )


def decision_rms(raw, rms_bits):
    # The service may exclude the extra pre-roll from room ranking. Verify
    # RMS against a suffix starting at a frame boundary; never use it to
    # infer where the actual trigger or the annotated word was.
    cache.probability(rms_bits)
    energy = 0.0
    samples = len(raw) // 4
    last = (samples - 1) // FRAME
    for i in range(last, -1, -1):
        block = raw[i * FRAME * 4 : (i + 1) * FRAME * 4]
        energy += sum(x * x for (x,) in F32.iter_unpack(block))
        if i <= HISTORY:
            # Re-association of the weak f32 prefix in an f64 sum may
            # change the final f32 rounding by one unit in the last place.
            if abs(bits(math.sqrt(energy / (samples - i * FRAME))) - rms_bits) <= 1:
                return
    require(False, "rms_not_from_input")


def check_clip(clip, pcm, scores, selected):
    start, end = clip["start"], clip["end"]
    require(
        clip.keys() == CLIP
        and integer(start)
        and integer(end)
        and start < end <= len(pcm) // 4
        and start % FRAME == 0
        and end % FRAME in (0, FRAME // 2)
        and (end - 1) // FRAME == selected
        and binder.same(clip["kind"], 1)
        and all(type(clip[key]) is bool for key in ("solo", "cut", "ambiguous"))
        and cache.probability(clip["score"]) >= binder.THRESHOLD
        and clip["score"] in scores[: selected + 1],
        "bad_clip",
    )
    data = pcm[4 * start : 4 * end]
    width = len(data)
    require(
        sha(data) == clip["pcm"]
        and sum(
            pcm.startswith(data, i) for i in range(0, len(pcm) - width + 1, 4 * FRAME)
        )
        == 1,
        "clip_not_unique",
    )
    decision_rms(data, clip["rms"])


def runs(record, row, pcm, ticks):
    require(
        record.keys() == {"id", "runs"}
        and record["id"] == row["id"]
        and type(record["runs"]) is list
        and len(record["runs"]) == len(arms(row))
        and binder.same(record["runs"][0], record["runs"][-1]),
        "control_or_order",
    )
    checked = {}
    for observed, arm in zip(record["runs"], arms(row), strict=True):
        pulse = arm["p"]
        require(
            observed.keys() == {"gap", "p", "served", "timeline", "clips"}
            and binder.same(
                [observed[k] for k in ("gap", "p", "served")],
                [arm[k] for k in ("gap", "p", "served")],
            ),
            "wrong_arm",
        )
        scores = [bits(0.99) if i == pulse else t.score for i, t in enumerate(ticks)]
        trace = observed["timeline"]
        timeline(trace, ticks, scores, pulse)
        require(
            type(observed["clips"]) is list
            and len(observed["clips"]) == trace["published"],
            "publication_count",
        )
        for clip, selected in zip(observed["clips"], trace["selected"], strict=True):
            check_clip(clip, pcm, scores, selected)
        checked[arm["gap"]] = observed
    return checked

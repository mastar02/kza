"""AC8: strict schedules, immutable source views and paired measurement checks."""

from __future__ import annotations

import activity_pcm as pcm
import activity_record as ac5
import numpy as np
import q17_tape as tape
import signal_views
from experiment import Invalid, require
from hybrid_run import encode, sha

PROFILES = ("neutral", "expand", "late")
CLOCKS = ("transform_ns", "decode_ns", "process_ns")
USAGE = {"load_ns", "process_ns", "wall_ns", "peak_rss_kib"}


def schedule(indices, name):
    require(name in tape.PASSES and indices, "ac8_schedule")
    forward = tuple(
        (i, PROFILES[(ordinal + j) % 3])
        for ordinal, i in enumerate(sorted(indices))
        for j in range(3)
    )
    return forward if name == "forward" else forward[::-1]


def render(x, profile):
    # Each recipe must receive exactly the same input. No normalizing,
    # padding or second processing stage may be applied by the caller.
    pcm._units(x, publication=True)
    if profile == "neutral":
        y, limited = pcm.variant(x, "native", "neutral"), 0
    elif profile == "expand":
        from tempo_expand import render as stretch

        y, limited = stretch(x)
    elif profile == "late":
        from tempo_late import render as predict

        y, limited = predict(x)
    else:
        raise Invalid("ac8_profile")
    # AC5 requires integral 80 ms frames even for non-publications.
    # The expanded signal instead contains 1,440 samples per input frame.
    require(
        type(y) is np.ndarray
        and y.dtype == np.dtype("<f4")
        and y.dtype.metadata is None
        and y.ndim == 1
        and y.flags.c_contiguous
        and not y.flags.writeable
        and type(y.base) is bytes
        and len(y.base) == y.nbytes
        and not np.any(y.view("<u4") == 0x80000000),
        "ac8_pcm",
    )
    signal_views.pcm_units(y)
    require(
        y.base is not x.base and (profile != "neutral" or sha(y) == sha(x)),
        "ac8_copy",
    )
    check_length(x.size, profile, y.size, limited)
    return y, limited


def check_length(native, profile, n, limited):
    expected = native * 9 // 8 if profile == "expand" else native
    require(
        type(n) is int
        and n == expected
        and 0 < n <= 112000
        and type(limited) is int
        and 0 <= limited <= (n if profile == "late" else 0),
        "ac8_length",
    )


def fingerprint(data, indices):
    # The CPU preflight does not inspect any reference text. Rebuild the
    # exact same signals when verifying a signed run without GPU access.
    records = []
    for i, p in schedule(indices, "forward"):
        y, limited = render(data.pcm[i], p)
        records.append([i, p, y.size, limited, sha(y)])
    return sha(encode(records))


def _percentiles(values):
    ordered = sorted(values)
    n = len(values)
    result = {f"p{p}": ordered[(n * p - 1) // 100] for p in (50, 95, 99)}
    return dict(n=n, total=sum(ordered), maximum=ordered[-1], **result)


def _checked(row, i, profile, length, expected):
    require(type(row) is list and len(row) == 9, "ac8_row")
    index, p, n, clipped, digest, text, *elapsed = row
    require(
        type(index) is int and index == i and type(p) is str and p == profile,
        "ac8_schedule",
    )
    check_length(length, p, n, clipped)
    require(type(digest) is str and tape.PIN.fullmatch(digest), "ac8_digest")
    require(
        type(text) is str and "\0" not in text and len(text.encode("utf-8")) <= 4096,
        "ac8_text",
    )
    require(p != "neutral" or text == expected, "ac8_identity")
    for t in elapsed:
        ac5.integer(t)
    return row[:6]


def validate(data, indices, pin, observations, samples, usage):
    require(
        type(observations) is dict and set(observations) == set(tape.PASSES),
        "ac8_passes",
    )
    require(type(usage) is dict and set(usage) == USAGE, "ac8_usage")
    for n in usage.values():
        ac5.integer(n)
    total = 6 * len(indices)
    gpu = ac5.check_samples(samples, total)
    readings = {i: {} for i in sorted(indices)}
    views, stats = [], {}
    wall, cpu = usage["load_ns"], 0
    for name in tape.PASSES:
        rows = observations[name]
        require(type(rows) is list and len(rows) * 2 == total, "ac8_size")
        groups = {p: [] for p in PROFILES}
        for j, ((i, p), row) in enumerate(
            zip(schedule(indices, name), rows, strict=True)
        ):
            view = _checked(row, i, p, data.pcm[i].size, indices[i])
            if name == "forward":
                readings[i][p] = view[5]
                views.append(view[:5])
            else:
                require(view == observations["forward"][-1 - j][:6], "ac8_repeat")
            groups[p].append(row)
            wall += row[6] + row[7]
            cpu += row[8]
        stats[name] = {
            p: dict(
                samples=sum(r[2] for r in batch),
                limited=sum(r[3] for r in batch),
                clips_limited=sum(1 for r in batch if r[3]),
                **{
                    key: _percentiles([r[k] for r in batch])
                    for k, key in enumerate(CLOCKS, start=6)
                },
            )
            for p, batch in groups.items()
        }
    require(usage["wall_ns"] >= wall and usage["process_ns"] >= cpu, "ac8_usage")
    require(sha(encode(views)) == pin, "ac8_signals")
    return readings, dict(gpu=gpu, passes=stats)

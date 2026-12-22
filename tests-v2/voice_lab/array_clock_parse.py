"""AR413. Relate synthetic observations to immutable source-role timelines.

No detector or model runs here. Arrival time is not inference time. The
earliest usable instant includes every observation through W+3, including
late arrivals in a different room. No margin can authorize an action.
"""

import array_clock_score as score
from experiment import require
from hybrid_run import encode, sha

ROOMS = ("escritorio", "living", "cocina", "hall")
FRAME = 1280
PERIOD = 80_000_000
_FIELDS = {
    "observed",
    "queued",
    "dispatch",
    "seq",
    "epoch",
    "speaking",
    "rms",
    "vad",
    "primary",
    "mask",
}
_COUNTS = {
    "detected",
    "selected",
    "recovered",
    "no_speech",
    "incomplete",
    "yielded",
    "published",
    "dropped",
}
_FLAGS = ("solo", "ambiguous", "clipped", "recovered")
_EVENT = {"start", "samples", "sha256", "peers", "room", *_FLAGS}


def calendar(group):
    require(type(group) is int and 0 <= group < 24, "ar413_group")
    second = group >= 12
    slot = 23 - group if second else group
    arms = list(score.DELAYS)
    arms.insert(slot % 2, None)
    if second:
        arms.reverse()
    return [
        dict(
            index=score.INDICES[slot],
            run=1 + int(second),
            delay=ms or 0,
            observe=ms is not None,
        )
        for ms in arms
    ]


def _uint(x):
    return type(x) is int and 0 <= x < 2**64


def _event(event, mixes, historical):
    fields = _EVENT | ({"receipt"} if historical else set())
    require(
        type(event) is dict
        and event.keys() == fields
        and all(type(event[k]) is bool for k in _FLAGS)
        and event["room"] in ROOMS
        and _uint(event["start"])
        and _uint(event["samples"]),
        "ar413_event",
    )
    role = ROOMS.index(event["room"])
    start, count = event["start"], event["samples"]
    require(
        start % FRAME == 0
        and 0 < count <= 112000
        and count % 640 == 0
        and start + count <= len(mixes[0]),
        "ar413_interval",
    )
    peers = [sha(pcm[start : start + count].tobytes()) for pcm in mixes]
    require(
        event["peers"] == peers and event["sha256"] == peers[role],
        "ar413_pcm",
    )
    return dict(role=role, start=start, samples=count, **{k: event[k] for k in _FLAGS})


def _publications(observed, mixes, historical=False):
    pubs, counts = observed["publications"], observed["counts"]
    require(
        type(pubs) is list and type(counts) is dict and counts.keys() == set(ROOMS),
        "ar413_publications",
    )
    result = [_event(e, mixes, historical) for e in pubs]
    for r, room in enumerate(ROOMS):
        c = counts[room]
        recovered = sum(e["role"] == r and e["recovered"] for e in result)
        require(
            type(c) is dict
            and c.keys() == _COUNTS
            and all(_uint(v) for v in c.values())
            and c["published"] == sum(e["role"] == r for e in result)
            and c["published"] <= c["selected"] <= c["published"] + c["dropped"]
            and c["recovered"] <= c["selected"]
            and 0 <= c["recovered"] - recovered <= c["selected"] - c["published"]
            and c["detected"]
            == sum(
                c[k]
                for k in ("no_speech", "incomplete", "yielded", "published", "dropped")
            ),
            "ar413_conservation",
        )
    return result


def _visit(f, seq, signal, last, epoch):
    require(
        type(f) is dict
        and f.keys() == _FIELDS
        and all(_uint(f[k]) for k in _FIELDS - {"dispatch", "speaking"})
        and f["seq"] == seq
        and f["epoch"] == epoch
        and f["speaking"] is False,
        "ar413_frame",
    )
    dispatch = f["dispatch"]
    require(
        f["queued"] >= max(last[0], seq * PERIOD)
        and max(last[1], f["queued"]) <= f["observed"]
        and (dispatch is None or (_uint(dispatch) and dispatch >= f["observed"])),
        "ar413_time",
    )
    require(
        tuple(f[k] for k in ("rms", "vad", "primary", "mask")) == signal, "ar413_signal"
    )
    return f["queued"], (f["observed"] if dispatch is None else dispatch)


def _witness(role, hits, frames, skews, ends):
    if not hits:
        return None
    w = hits[0]
    through = w + 3
    require(through < len(frames), "ar413_window")
    # Multiple endpoints cannot be attributed from room identity alone.
    # Leave them unsupported even if one has a positive apparent margin.
    ready = max(f["observed"] for row in frames[: through + 1] for f in row)
    margin = ends[0][1] - ready if len(ends) == 1 and ends[0][0] >= w else None
    return dict(
        w=w,
        mask=frames[through][role]["mask"],
        skew_ns=max(skews[: through + 1]),
        margin_ns=margin,
    )


def _timeline(observed, planned, proof, tracks):
    stall, frames = observed["stall"], observed["frames"]
    require(
        type(stall) is list
        and len(stall) == 2
        and all(map(_uint, stall))
        and stall[0] >= 48 * PERIOD
        and stall[1] >= stall[0] + planned["delay"] * 1_000_000,
        "ar413_stall",
    )
    extra = dict(
        stall_ns=stall[1] - stall[0],
        queued_during=[0] * 4,
        frames=0,
        max_lag_ns=[0] * 4,
        max_arrival_lag_ns=[0] * 4,
        dispatches=[0] * 4,
    )
    if not planned["observe"]:
        require(frames == [], "ar413_plain")
        return [], extra
    n = len(proof["mixes"][0]) // FRAME
    require(type(frames) is list and len(frames) == n >= 48, "ar413_frame_count")
    skews, epoch = [], None
    ends = [[] for _ in ROOMS]
    last = [(0, 0)] * 4
    for i, row in enumerate(frames):
        require(type(row) is list and len(row) == 4, "ar413_frame_roles")
        for r, f in enumerate(row):
            if i == r == 0:
                require(type(f) is dict and _uint(f.get("epoch")), "ar413_epoch")
                epoch = f["epoch"]
            signal = (
                proof["levels"][r][i],
                tracks[r]["vad"][i],
                tracks[r]["primary"][i],
                proof["masks"][r][i],
            )
            last[r] = _visit(f, i + 1, signal, last[r], epoch)
            q = f["queued"]
            if f["dispatch"] is not None:
                ends[r].append((i, f["dispatch"]))
            extra["max_lag_ns"][r] = max(extra["max_lag_ns"][r], f["observed"] - q)
            extra["max_arrival_lag_ns"][r] = max(
                extra["max_arrival_lag_ns"][r], q - (i + 1) * PERIOD
            )
            if stall[0] <= q < stall[1]:
                extra["queued_during"][r] += 1
        skews.append(max(t[0] for t in last) - min(t[0] for t in last))
    require(
        frames[47][0]["queued"] <= stall[0] <= stall[1] <= frames[47][0]["observed"]
        and frames[46][0]["observed"] <= stall[0],
        "ar413_injection",
    )
    extra.update(frames=n * 4, dispatches=[len(e) for e in ends])
    return [
        _witness(r, proof["tracks"][r], frames, skews, e) for r, e in enumerate(ends)
    ], extra


def parse(row, planned, old, proof, tracks):
    require(
        type(row) is dict
        and row.keys() == {*planned, "observed", "hashes"}
        and encode({k: row[k] for k in planned}) == encode(planned)
        and row["index"] == old["index"]
        and row["hashes"] == old["hashes"]
        and type(row["observed"]) is dict
        and row["observed"].keys() == {"counts", "publications", "stall", "frames"},
        "ar413_pair",
    )
    observed = row["observed"]
    # Bind the whole waveform, including non-publishing controls. Historical
    # receipt data is sealed by the caller and never copied into our output.
    require(
        len(proof["mixes"]) == 4
        and row["hashes"] == [sha(pcm.tobytes()) for pcm in proof["mixes"]],
        "ar413_mix",
    )
    historical = _publications(old["observed"], proof["mixes"], True)
    if row["index"] in score.CRITICAL:
        require([e["role"] for e in historical] == [2], "ar413_history")
    publications = _publications(observed, proof["mixes"])
    clocks, extra = _timeline(observed, planned, proof, tracks)
    extra["count_change"] = observed["counts"] != old["observed"]["counts"]
    result = dict(
        **planned, historical=historical, publications=publications, witnesses=clocks
    )
    score._validate(result)
    return result, extra

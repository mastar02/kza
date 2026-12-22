"""HF522. Reduce paired coverage polls from one room to integer totals.

The caller must verify room and service continuity, permission, health, wire
validity and the polling schedule. Here PC and HF are supplied positions of
closed 750-frame blocks, or None for an unavailable projection. Positions can
reset. The two reads may differ in time even within one poll, so matching
positions do not establish identity. Public frames must advance between
polls. These snapshots cannot rule out an intervening stall or frame loss,
or determine why a projection was absent.
"""

_COUNTERS = ("frames", "selected", "published", "recovered", "playback_frames")
_FIELDS = {*_COUNTERS, "age_ms"}
_SLOTS = ("matching", "different", "pc_only", "hf_only", "neither")
_TAGS = ("recent", "outside", "untagged")
_CLASSES = ("brief", "middle", "long", "censored")
_RUN = (
    "runs",
    "unknown",
    "unknown_after",
    "selected",
    "published",
    "recovered",
    "playback",
    "selected_published",
    "selected_rescue",
    "playback_span",
    "return_both",
    "return_both_known",
    "returned",
    "returned_known",
)


def _need(ok):
    if not ok:
        raise ValueError("coverage_overlap_invalid")


def _validate(seq):
    _need(type(seq) is list and 33 <= len(seq) <= 1800)
    for i, poll in enumerate(seq):
        _need(type(poll) is tuple and len(poll) == 4)
        ms, v, pc, hf = poll
        _need(
            type(ms) is int
            and type(v) is dict
            and len(v) == len(_FIELDS)
            and all(type(k) is str for k in v)
            and v.keys() == _FIELDS
            and all(type(n) is int and 0 <= n < 1 << 64 for n in v.values())
            and v["age_ms"] <= 2000
        )
        for n in (pc, hf):
            _need(n is None or (type(n) is int and 0 < n < 1 << 64 and n % 750 == 0))
        if i:
            prev_ms, prev, _, _ = seq[i - 1]
            _need(
                750 <= ms - prev_ms <= 1800
                and v["frames"] > prev["frames"]
                and all(v[k] >= prev[k] for k in _COUNTERS)
            )


def _slot(pc, hf):
    if pc is None:
        return "neither" if hf is None else "hf_only"
    if hf is None:
        return "pc_only"
    return "matching" if pc == hf else "different"


def _run(seq, start, end, out):
    """Count a maximal neither run [start, end), including edge-censored runs.

    Rise tests use cumulative differences (anchor, stop]. The anchor is the
    latest sample at least 6000 ms before start. Selection and selected_rescue
    (both selected and recovered) stop at start. Published, recovered, playback
    and the publication part of selected_published stop at start + 1, even
    when this is already the first return. Unknown counts missing anchors,
    unknown_after counts missing anchors OR missing start + 1 observations.

    Returned counts runs with a first subsequent poll showing either view.
    It is the denominator of return_both, which counts both views in that
    poll even when positions differ. Returned_known additionally requires
    an anchor. It is the denominator of return_both_known and playback_span
    (playback advanced from the anchor through the return). A left-censored
    run may return but has no anchor. Right-censored runs, including a fully
    missing series, have no observed return. Each counter counts runs.
    """
    ms = seq[start][0]
    returned = end < len(seq)
    if not start or not returned:
        group = "censored"
    else:
        elapsed = seq[end][0] - ms
        group = "brief" if elapsed < 3500 else "middle" if elapsed < 12000 else "long"

    def add(name, present=True):
        out[f"{group}_{name}"] += int(present)

    add("runs")
    add("returned", returned)
    both = returned and seq[end][2] is not None and seq[end][3] is not None
    add("return_both", both)
    anchor = start - 1
    while anchor >= 0 and ms - seq[anchor][0] < 6000:
        anchor -= 1
    if anchor < 0:
        add("unknown")
        add("unknown_after")
        return
    before = seq[anchor][1]
    current = seq[start][1]
    selected = current["selected"] > before["selected"]
    add("selected", selected)
    add("selected_rescue", selected and current["recovered"] > before["recovered"])
    add("return_both_known", both)
    if returned:
        add("returned_known")
        add("playback_span", seq[end][1]["playback_frames"] > before["playback_frames"])
    if start + 1 == len(seq):
        add("unknown_after")
        return
    after = seq[start + 1][1]
    published = after["published"] > before["published"]
    add("published", published)
    add("selected_published", selected and published)
    add("recovered", after["recovered"] > before["recovered"])
    add("playback", after["playback_frames"] > before["playback_frames"])


def summarize(seq):
    """Return deltas, maximal age, poll classes and run counts without raw data.

    A selected increment is dated at its observing poll. Recent includes that
    poll and ends strictly before +32000 ms. Other polls are untagged before
    32000 ms of history and outside thereafter. Missing means neither view.
    Runs touching either edge are censored regardless of observed duration.
    Otherwise elapsed time goes from the first missing poll to the first
    return of either projection. Time windows describe sampled counter
    changes only. They cannot attribute a gap to a particular event.
    """
    _validate(seq)
    out = {k: seq[-1][1][k] - seq[0][1][k] for k in _COUNTERS}
    out["age_max_ms"] = max(v["age_ms"] for _, v, _, _ in seq)
    out["polls"] = len(seq)
    out.update(dict.fromkeys((*_SLOTS, *_TAGS), 0))
    out.update({f"{tag}_missing": 0 for tag in _TAGS})
    out.update({f"{group}_{name}": 0 for group in _CLASSES for name in _RUN})
    last = start = None
    for i, (ms, v, pc, hf) in enumerate(seq):
        if i and v["selected"] > seq[i - 1][1]["selected"]:
            last = ms
        if last is not None and ms - last < 32_000:
            tag = "recent"
        else:
            tag = "untagged" if ms - seq[0][0] < 32_000 else "outside"
        slot = _slot(pc, hf)
        out[tag] += 1
        out[slot] += 1
        if slot == "neither":
            out[f"{tag}_missing"] += 1
            if start is None:
                start = i
        elif start is not None:
            _run(seq, start, i, out)
            start = None
    if start is not None:
        _run(seq, start, len(seq), out)
    return out

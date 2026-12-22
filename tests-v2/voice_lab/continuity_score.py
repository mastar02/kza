"""HF406. Compare synthetic uninterrupted and interrupted detector histories.

Indices in violations are one-based stream frames. Events count every frame
meeting the threshold. A lost cell has a keep event but no reset event in
that band, even if another cell gains one. The whole band includes any tail.
Voice-only bands split at the labelled onset and 26 frames later. Phase
differences use only common support. Both VAD thresholds use one trace,
so their bit comparisons describe the same measurements.

These counts do not measure activation, transcription or actions. The driver
verifies input signals, exact voice durations and reverse replay.
"""

from itertools import product
from struct import pack

from experiment import require
from quiet_follow import CLIPS
from quiet_memory import BOUND
from quiet_onsets import PENDING
from quiet_tones import GATES
from quiet_twins import FRAMES, FREQUENCIES
from wake_signal import f32

_LEVELS = (64, 22)
_TWINS = ("fixed", "moving")
_PATHS = ("keep", "reset")
_KEYS = {"level", "hz", "twin", "voice", "gap", *_PATHS}
_GATES = {**GATES, "vad": f32(0.35), "vad_low": f32(0.20)}
_OMIT = 75
_START = _OMIT + 1


def _grid():
    for level in _LEVELS:
        for hz in FREQUENCIES:
            yield level, hz, None, None
        for voice, gap in product(CLIPS, (0, 26)):
            yield level, 1000, voice, gap


def _index(cells):
    require(type(cells) is list and len(cells) == 104, "hf406_count")
    pairs = {key: {} for key in _grid()}
    for c in cells:
        require(type(c) is dict and c.keys() == _KEYS, "hf406_cell")
        key = c["level"], c["hz"], c["voice"], c["gap"]
        twin = c["twin"]
        require(
            type(c["level"]) is type(c["hz"]) is int
            and type(twin) is str
            and twin in _TWINS
            and (c["voice"] is None or type(c["voice"]) is str)
            and (c["gap"] is None or type(c["gap"]) is int)
            and key in pairs
            and twin not in pairs[key],
            "hf406_grid",
        )
        pairs[key][twin] = c
    require(all(len(pair) == 2 for pair in pairs.values()), "hf406_grid")
    return pairs


def _timeline(c):
    for way in _PATHS:
        trace = c[way]
        require(
            type(trace) is dict
            and trace.keys() == PENDING.keys()
            and all(type(values) is list for values in trace.values()),
            "hf406_trace",
        )
    n = len(c["keep"]["vad"])
    tone = c["voice"] is None
    require(n == FRAMES if tone else n >= _START + c["gap"] + 26, "hf406_length")
    # Local frame one follows the omission. Even an eight-frame session
    # has eight VAD measurements, although neither head is ready.
    omitted = {_OMIT, 2 * _START - 1} if tone else {_OMIT}
    local = []
    for i in range(n):
        local.append(0 if i in omitted else (local[-1] if local else 0) + 1)
    for way in _PATHS:
        for head, delay in PENDING.items():
            values = c[way][head]
            require(len(values) == n, "hf406_length")
            for i, x in enumerate(values):
                age = i + 1 if way == "keep" else local[i]
                require((x is None) == (age <= delay), "hf406_support")
                if x is not None:
                    require(
                        type(x) is float and 0 <= x <= 1 and f32(x) == x, "hf406_score"
                    )
    return local


def _differences(left, right):
    # Support is validated separately. Compare signed zeros bitwise too.
    return {
        i
        for i, (a, b) in enumerate(zip(left, right, strict=True))
        if a is not None and b is not None and pack("<f", a) != pack("<f", b)
    }


def _note(issues, c, reason, positions, *, twins=False):
    if positions:
        issues.append(
            dict(
                reason=reason,
                level=c["level"],
                hz=c["hz"],
                voice=c["voice"],
                gap=c["gap"],
                twin=None if twins else c["twin"],
                frames=sorted(i + 1 for i in positions),
            )
        )


def _accumulate(target, counts):
    for field, value in counts.items():
        target[field] = target.get(field, 0) + value


def _compare_twins(pair, summary, issues):
    fixed, moving = pair
    for way, head in product(_PATHS, PENDING):
        left = fixed[way][head]
        diff = _differences(left, moving[way][head])
        _accumulate(
            summary[way][head],
            dict(
                measured=sum(x is not None for x in left),
                different=len(diff),
                different_pairs=int(bool(diff)),
            ),
        )
        if head in GATES:
            _note(issues, fixed, f"twin_{way}_{head}", diff, twins=True)


def _bands(c, n):
    yield "whole", set(range(n))
    if c["voice"] is not None:
        onset = _START + c["gap"]
        yield "before", set(range(onset))
        yield "first26", set(range(onset, onset + 26))
        yield "rest", set(range(onset + 26, n))


def _groups(c):
    yield "all"
    yield f"level{c['level']}"
    yield c["twin"]
    if c["voice"] is None:
        yield "tones"
        yield f"tone_{c['hz']}"
        yield f"tone_{c['hz']}_{c['level']}"
    else:
        kind = "controls" if CLIPS[c["voice"]] == "none" else "requests"
        gap = f"gap{c['gap']}"
        yield "voices"
        yield kind
        yield gap
        yield f"{kind}_{gap}"


def _phases(head, measured, local):
    prefix = {i for i in measured if i < _OMIT}
    later = measured - prefix
    if head == "vad":
        return dict(prefix=prefix, after_reset=later)
    settled = {i for i in later if local[i] >= BOUND[head]}
    return dict(prefix=prefix, early=later - settled, settled=settled)


def _measure(c, local, issues):
    bands = dict(_bands(c, len(local)))
    result = {name: dict(frames=len(indices)) for name, indices in bands.items()}
    omitted = {i for i, age in enumerate(local) if not age}
    for event, gate in _GATES.items():
        head = "vad" if event == "vad_low" else event
        a, b = c["keep"][head], c["reset"][head]
        keep = {i for i, x in enumerate(a) if x is not None}
        reset = {i for i, x in enumerate(b) if x is not None}
        diff = _differences(a, b)
        phases = _phases(head, reset, local)
        if head == event:
            _note(issues, c, "prefix_" + head, diff & phases["prefix"])
            if head in GATES:
                _note(issues, c, "settled_" + head, diff & phases["settled"])
        if event == "vad_low":
            high_a = {i for i in keep if a[i] < gate}
            high_b = {i for i in reset if b[i] < gate}
        else:
            high_a = {i for i in keep if a[i] >= gate}
            high_b = {i for i in reset if b[i] >= gate}
        for name, indices in bands.items():
            x, y = high_a & indices, high_b & indices
            lost = x - y
            result[name][event] = dict(
                keep_measured=len(keep & indices),
                reset_measured=len(reset & indices),
                keep=len(x),
                reset=len(y),
                both=len(x & y),
                lost=len(lost),
                gained=len(y - x),
                lost_omitted=len(lost & omitted),
                lost_warmup=len(lost - reset - omitted),
                lost_changed=len(lost & reset),
                keep_cells=int(bool(x)),
                reset_cells=int(bool(y)),
                lost_cells=int(bool(x) and not y),
                gained_cells=int(bool(y) and not x),
                shifted_first=int(bool(x and y) and min(x) != min(y)),
                different=len(diff & indices),
                different_cells=int(bool(diff & indices)),
            )
            for phase, frames in phases.items():
                result[name][event][phase + "_measured"] = len(frames & indices)
                result[name][event]["different_" + phase] = len(frames & indices & diff)
    return result


def _add(group, reading):
    group["n"] += 1
    for name, counts in reading.items():
        if name not in group:
            group[name] = dict(n=0, frames=0, **{event: {} for event in _GATES})
        band = group[name]
        band["n"] += 1
        band["frames"] += counts["frames"]
        for event in _GATES:
            _accumulate(band[event], counts[event])


def report(cells):
    """A malformed matrix raises Invalid. Valid disagreements remain measurable."""
    pairs = _index(cells)
    groups = {}
    twins = {way: {head: {} for head in PENDING} for way in _PATHS}
    issues = []
    for variants in pairs.values():
        pair = [variants[key] for key in _TWINS]
        timelines = [_timeline(c) for c in pair]
        require(timelines[0] == timelines[1], "hf406_twins")
        _compare_twins(pair, twins, issues)
        for c, local in zip(pair, timelines, strict=True):
            reading = _measure(c, local, issues)
            for name in _groups(c):
                _add(groups.setdefault(name, dict(n=0)), reading)
    return dict(
        n=len(cells),
        pairs=len(pairs),
        groups=groups,
        twins=twins,
        violations=issues,
        veto=sorted({v["reason"] for v in issues}),
    )

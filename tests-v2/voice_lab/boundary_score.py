"""EA2-S. Compare paired synthetic endpoints without loading audio or authorizing actions."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product

import measure
from experiment import require

SCHEMA = "nexa-boundary-score-v1"
PAUSES = (0, 240, 400, 480, 560, 640, 720, 800, 960)
PROFILES = ("natural", "soft_return", "far_echo")
CATEGORIES = (
    "off",
    "on",
    "off",
    "room_on",
    "time",
    "state",
    "phonetic",
    "quote",
    "negated",
    "correction",
    "correction",
    "correction",
)
FRAME = 1280
SAMPLES_MS = 16
POST_CAP = 80000
N = 1296
_CLOSE = ("missing", "before_second", "during_second", "after_second")
_TAIL = ("missing", "quiet", "continued", "unknown")
_MARKS = ("onset", "first_end", "second_start", "end", "samples")
_CASE = {
    "schema",
    "split",
    "id",
    "sha256",
    "voice",
    "item",
    "profile",
    "pause_ms",
    "request",
    "category",
    *_MARKS,
}
_ROW = {"id", "sha256", "samples", "pulse_end", "no_wake_clips", "vad_sha256", "clip"}
_CLIP = {"start", "end", "pcm", "cut", "tail"}
_DIGEST = re.compile("[a-f0-9]{64}")


def _fields(obj, keys):
    return type(obj) is dict and obj.keys() == keys and all(type(k) is str for k in obj)


def _same(obj, expected):
    return all(type(obj[k]) is type(v) and obj[k] == v for k, v in expected.items())


def _digest(value):
    return type(value) is str and _DIGEST.fullmatch(value) is not None


def _sample(x):
    return type(x) is int and 0 <= x < 2**32


def _manifest(case, i, voice, item, pause, profile):
    expected = dict(
        schema="nexa-synthetic-v1",
        split="tune",
        id=f"tune-ea2-{i:04}",
        voice=voice,
        item=item,
        profile=profile,
        pause_ms=pause,
        request=item < 6,
        category=CATEGORIES[item],
        onset=32 * FRAME + 113 + 320 * voice,
    )
    require(
        _fields(case, _CASE)
        and _same(case, expected)
        and _digest(case["sha256"])
        and all(_sample(case[k]) for k in _MARKS),
        "ea2_case",
    )
    start, first, second, end, samples = (case[k] for k in _MARKS)
    pulse = ((start + 6400 + FRAME - 1) // FRAME) * FRAME
    require(
        start < first
        and second - first == SAMPLES_MS * pause
        and second < end <= samples
        and pulse <= samples,
        "ea2_marks",
    )
    return pulse


def _row(row, case, pulse):
    expected = {k: case[k] for k in ("id", "sha256", "samples")}
    expected.update(pulse_end=pulse, no_wake_clips=0)
    require(
        _fields(row, _ROW) and _same(row, expected) and _digest(row["vad_sha256"]),
        "ea2_row",
    )
    clip = row["clip"]
    if clip is None:
        return None
    require(
        _fields(clip, _CLIP)
        and _sample(clip["start"])
        and _sample(clip["end"])
        and _digest(clip["pcm"])
        and type(clip["cut"]) is bool
        and type(clip["tail"]) is str
        and clip["tail"] in _TAIL[1:],
        "ea2_clip",
    )
    start, end = clip["start"], clip["end"]
    # runtime.rs retains up to 24 pre-pulse frames and appends the trigger.
    # endpoint.rs can trim the last frame at the five-second post-wake cap.
    require(
        pulse - 25 * FRAME <= start < pulse
        and start % FRAME == 0
        and end <= case["samples"]
        and 16000 <= end - pulse <= POST_CAP
        and (end % FRAME == 0 or end - pulse == POST_CAP),
        "ea2_interval",
    )
    return clip


@dataclass(frozen=True, slots=True)
class _Event:
    case: dict
    pulse: int
    start: int = 0
    end: int = 0
    tail: str = "missing"
    cut: bool = False

    @property
    def delivered(self):
        return self.tail != "missing"

    @property
    def close(self):
        if not self.delivered:
            return "missing"
        if self.end <= self.case["second_start"]:
            return "before_second"
        return "during_second" if self.end < self.case["end"] else "after_second"

    @property
    def first_full(self):
        return self.start <= self.case["onset"] and self.end >= self.case["first_end"]

    @property
    def second_full(self):
        return self.start <= self.case["second_start"] and self.end >= self.case["end"]

    @property
    def complete(self):
        return self.first_full and self.second_full and not self.cut

    @property
    def complete_quiet(self):
        return self.complete and self.quiet

    @property
    def quiet(self):
        return self.tail == "quiet"

    @property
    def exposed_first(self):
        return self.first_full and not self.second_full

    @property
    def quiet_incomplete(self):
        return self.quiet and not (self.first_full and self.second_full)

    def interval(self):
        return self.start, self.end

    def retained(self, first):
        left, right = ("onset", "first_end") if first else ("second_start", "end")
        return max(self.start, self.case[left]), min(self.end, self.case[right])


def _event(case, pulse, clip):
    if clip is None:
        return _Event(case, pulse)
    return _Event(case, pulse, clip["start"], clip["end"], clip["tail"], clip["cut"])


def _pairs(cases, baseline, candidate):
    require(
        all(type(x) is list and len(x) == N for x in (cases, baseline, candidate)),
        "ea2_grid",
    )
    grid = product(range(4), range(12), PAUSES, PROFILES)
    pairs = []
    sizes = {}
    spans = {}
    for i, args in enumerate(grid):
        case, a, b = cases[i], baseline[i], candidate[i]
        pulse = _manifest(case, i, *args)
        key = case["voice"], case["item"]
        lengths = case["first_end"] - case["onset"], case["end"] - case["second_start"]
        require(spans.setdefault(key, lengths) == lengths, "ea2_spans")
        ca, cb = _row(a, case, pulse), _row(b, case, pulse)
        require(a["vad_sha256"] == b["vad_sha256"], "ea2_vad")
        for clip in (ca, cb):
            if clip is not None:
                size = clip["end"] - clip["start"]
                require(sizes.setdefault(clip["pcm"], size) == size, "ea2_pcm_size")
        x, y = _event(case, pulse, ca), _event(case, pulse, cb)
        if x.delivered and x.interval() == y.interval():
            require(ca["pcm"] == cb["pcm"], "ea2_pcm")
        pairs.append((x, y))
    require(len({case["sha256"] for case in cases}) == N, "ea2_reused_wave")
    return pairs


def _coverage(events, first):
    counts = Counter()
    for e in events:
        lo, hi = e.retained(first)
        full = e.first_full if first else e.second_full
        counts["full" if full else "partial" if hi > lo else "absent"] += 1
    return {k: counts[k] for k in ("absent", "partial", "full")}


def _times(samples):
    return measure.percentiles([x / SAMPLES_MS for x in samples], signed=True)


def _arm(events):
    delivered = [e for e in events if e.delivered]
    requests = [e for e in events if e.case["request"]]
    controls = [e for e in events if not e.case["request"]]
    corrections = [e for e in controls if e.case["category"] == "correction"]
    close = Counter(e.close for e in events)
    tail = Counter(e.tail for e in events)

    def rate(group, test):
        return measure.rate(sum(test(e) for e in group), len(group))

    return dict(
        no_wake_clips=0,
        close={k: close[k] for k in _CLOSE},
        tail={k: tail[k] for k in _TAIL},
        cut=sum(e.cut for e in events),
        late_start=sum(e.start > e.case["onset"] for e in delivered),
        first_in_deliveries=_coverage(delivered, True),
        second_in_deliveries=_coverage(delivered, False),
        rates=dict(
            delivered=measure.rate(len(delivered), len(events)),
            complete=rate(events, lambda e: e.complete),
            complete_quiet=rate(events, lambda e: e.complete_quiet),
            request_delivery=rate(requests, lambda e: e.delivered),
            request_complete=rate(requests, lambda e: e.complete),
            request_complete_quiet=rate(requests, lambda e: e.complete_quiet),
            request_quiet_incomplete=rate(requests, lambda e: e.quiet_incomplete),
            control_delivery=rate(controls, lambda e: e.delivered),
            control_quiet=rate(controls, lambda e: e.quiet),
            control_exposed_first=rate(controls, lambda e: e.exposed_first),
            control_quiet_exposed_first=rate(
                controls, lambda e: e.quiet and e.exposed_first
            ),
            correction_exposed_first=rate(corrections, lambda e: e.exposed_first),
            correction_quiet_exposed_first=rate(
                corrections, lambda e: e.quiet and e.exposed_first
            ),
        ),
        times_ms=dict(
            duration=_times(e.end - e.start for e in delivered),
            after_pulse=_times(e.end - e.pulse for e in delivered),
            from_second_start=_times(e.end - e.case["second_start"] for e in delivered),
            from_end=_times(e.end - e.case["end"] for e in delivered),
        ),
    )


def _matrix(pairs, key, states):
    counts = Counter((getattr(a, key), getattr(b, key)) for a, b in pairs)
    return {a: {b: counts[a, b] for b in states} for a in states}


def _change(pairs, test):
    counts = Counter((test(a), test(b)) for a, b in pairs)
    return dict(
        neither=counts[False, False],
        gained=counts[False, True],
        lost=counts[True, False],
        both=counts[True, True],
    )


def _lost_audio(a, b):
    # Losing one direct sample at the front is a loss even if the clip grew.
    for first in (True, False):
        lo, hi = a.retained(first)
        if lo < hi and (b.start > lo or b.end < hi):
            return True
    return False


def _new_exposure(a, b):
    return b.delivered and (
        not a.delivered
        or (a.cut and not b.cut)
        or (b.quiet and (not a.quiet or a.interval() != b.interval()))
    )


def _slice(pairs):
    requests = [(a, b) for a, b in pairs if a.case["request"]]
    controls = [(a, b) for a, b in pairs if not a.case["request"]]
    corrections = [(a, b) for a, b in controls if a.case["category"] == "correction"]
    both = [(a, b) for a, b in pairs if a.delivered and b.delivered]
    retained = [(a, b) for a, b in both if a.interval() == b.interval()]
    transitions = dict(
        close=_matrix(pairs, "close", _CLOSE),
        tail=_matrix(pairs, "tail", _TAIL),
        request_delivery=_change(requests, lambda e: e.delivered),
        request_complete=_change(requests, lambda e: e.complete),
        request_complete_quiet=_change(requests, lambda e: e.complete_quiet),
        control_delivery=_change(controls, lambda e: e.delivered),
        control_quiet=_change(controls, lambda e: e.quiet),
        correction_quiet_exposed_first=_change(
            corrections, lambda e: e.quiet and e.exposed_first
        ),
        quiet_to_continued_same_interval=sum(
            a.quiet and b.tail == "continued" for a, b in retained
        ),
        quiet_to_unknown_same_interval=sum(
            a.quiet and b.tail == "unknown" for a, b in retained
        ),
        same_interval=len(retained),
        earlier=sum(a.end > b.end for a, b in both),
        same_end=sum(a.end == b.end for a, b in both),
        later=sum(a.end < b.end for a, b in both),
        delta_end_ms=_times(b.end - a.end for a, b in both),
    )
    risks = dict(
        new_risky_controls=sum(_new_exposure(a, b) for a, b in controls),
        new_quiet_incomplete_corrections=sum(
            _new_exposure(a, b) and b.quiet and b.exposed_first for a, b in corrections
        ),
        new_quiet_incomplete_requests=sum(
            _new_exposure(a, b) and b.quiet_incomplete for a, b in requests
        ),
        request_delivery_lost=transitions["request_delivery"]["lost"],
        request_audio_lost=sum(
            a.case["request"] and _lost_audio(a, b) for a, b in both
        ),
        request_complete_lost=transitions["request_complete"]["lost"],
        request_complete_quiet_lost=transitions["request_complete_quiet"]["lost"],
    )
    return dict(
        n=len(pairs),
        requests=len(requests),
        controls=len(controls),
        corrections=len(corrections),
        baseline=_arm([a for a, _ in pairs]),
        candidate=_arm([b for _, b in pairs]),
        transitions=transitions,
        risks=risks,
    )


def summarize(cases: list[dict], baseline: list[dict], candidate: list[dict]) -> dict:
    """Validate EA2 in memory and summarize geometric coverage and paired risks.

    Args:
        cases: Ordered synthetic manifest for all voices, items, pauses and profiles.
        baseline: Original endpoints in manifest order.
        candidate: Experimental endpoints with identical pulses and VAD.

    Returns:
        A JSON-compatible report of aggregates, including all applicable blockers.

    Raises:
        experiment.Invalid: A row or its binding violates the registered protocol.
    """
    pairs = _pairs(cases, baseline, candidate)
    overall = _slice(pairs)
    blockers = [reason for reason, count in overall["risks"].items() if count]
    if not overall["transitions"]["request_complete"]["gained"]:
        blockers.append("no_gain")
    report = dict(
        schema=SCHEMA,
        synthetic_only=True,
        production_authorized_by_report=False,
        cases=len(pairs),
        blocked=bool(blockers),
        blockers=blockers,
        overall=overall,
    )
    for field in ("pause_ms", "voice", "profile", "item", "category"):
        groups = defaultdict(list)
        for a, b in pairs:
            groups[str(a.case[field])].append((a, b))
        report["by_" + field] = {k: _slice(group) for k, group in groups.items()}
    # A duration diagnostic only. No selection on the observed closures.
    budget = {"within": [], "beyond": []}
    for a, b in pairs:
        key = "within" if a.case["end"] <= a.pulse + POST_CAP else "beyond"
        budget[key].append((a, b))
    report["cap_diagnostic_only"] = True
    report["by_cap"] = {k: _slice(group) for k, group in budget.items()}
    return report

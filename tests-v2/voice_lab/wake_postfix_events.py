"""WE5. Verify one BA15 trace against its original cache and samples in memory.

The caller authenticates the BA15 inputs and checks exact row parity in both
directions before summarizing one canonical pass. A crossing is acoustic.
A changed maximum inside the intervention is not proof of its physical cause.
"""

from dataclasses import dataclass
from itertools import product
import re
import struct

from addressed_bank import CATEGORIES, PROFILES
from addressed_inputs import CASES, FRAMES
from causal_cover_cache import U32, probability
from experiment import Invalid, require
from measure import percentiles
from name_cover import F32, native_score
from rearm_proof_inputs import FRAME, signal

PRIMARY, BANK, VAD, RMS, QUIET = map(native_score, (0.40, 0.55, 0.35, 0.002, 0.20))
FIELDS = set(
    "id sha256 pcm frames anchor eligible trace first post_first combined_first "
    "new lost earlier exposed".split()
)
INITIAL = ("published", "no_crossing", "rate_only_undetected", "other_unpublished")


@dataclass(frozen=True, slots=True)
class Wave:
    key: str
    voice: int
    profile: str
    category: str
    pair: int
    onset: int
    end: int
    frames: int
    detected: bool
    published: bool
    primary: bool
    bank: bool
    anchor: int | None
    abstention: str | None
    replaced: int
    first: int | None
    post_first: int | None
    combined_first: int | None
    bank_added: int
    bank_removed: int
    extra: tuple[int, ...]

    @property
    def initial(self):
        if self.published:
            return "published"
        if self.first is None:
            return "no_crossing"
        if not self.detected and not self.primary:
            return "rate_only_undetected"
        return "other_unpublished"

    def timing(self, index):
        if index is None:
            return "absent"
        close = (index + 1) * FRAME
        if close <= self.onset:
            return "premature"
        return "late" if close > self.end + 10 * FRAME else "timely"


def _check(row, field, expected):
    value = row[field]
    require(type(value) is type(expected) and value == expected, "we5_" + field)


def _window(ticks):
    anchor = next(
        (i for i, t in enumerate(ticks) if t.vad >= VAD and t.rms >= RMS), None
    )
    if anchor is None:
        return None, "no_anchor", range(0)
    if anchor < 5:
        return anchor, "short_history", range(0)
    if any(t.vad >= QUIET for t in ticks[anchor - 5 : anchor]):
        return anchor, "prior_vad", range(0)
    # An eligible suffix can be short or even empty. Never pad or re-anchor.
    return anchor, None, range(anchor + 10, min(anchor + 15, len(ticks)))


def _validate(row, case, event, record, raw):
    require(type(row) is dict and row.keys() == FIELDS, "we5_fields")
    v, item, profile = case["voice_index"], case["item"], case["profile"]
    n = event["frames"]
    require(
        case["suite"] == "ba15"
        and case["split"] == "blind"
        and all(
            type(case[k]) is int
            for k in (
                "voice_index",
                "item",
                "pair",
                "onset",
                "end",
                "samples",
                "clipped",
            )
        )
        and 0 <= v < 4
        and 0 <= item < 72
        and case["pair"] == item % 12
        and case["category"] == CATEGORIES[item // 12]
        and case["request"] is (item < 12)
        and profile in PROFILES
        and case["id"]
        == event["id"]
        == f"blind-{40+v}-{item:03d}-{PROFILES.index(profile)}"
        and case["sha256"] == event["sha256"]
        and re.fullmatch(r"[0-9a-f]{64}", case["sha256"])
        and case["clipped"] == 0
        and type(n) is int
        and 0 <= case["onset"] < case["end"] <= case["samples"] == n * FRAME
        and type(event["detected"]) is int
        and type(event["clips"]) is list
        and len(event["clips"]) <= 1
        and len(event["clips"]) <= event["detected"] <= n,
        "we5_case",
    )
    for field in ("id", "sha256", "frames"):
        _check(row, field, event[field])
    _check(row, "pcm", record["signal"]["pcm"])
    require(type(row["trace"]) is list and len(row["trace"]) == n, "we5_length")
    # signal checks the S16 -> f32le hashes (frame and waveform), event
    # timing and cache heads. RMS uses exact S16 energy and one f32 rounding.
    ticks, _ = signal(record, event, raw)
    anchor, reason, window = _window(ticks)
    _check(row, "anchor", anchor)
    _check(row, "eligible", reason is None)
    first = post_first = None
    primary = bank = False
    added = removed = 0
    extra = []
    for i, (bits, t, score) in enumerate(
        zip(row["trace"], ticks, record["scores"], strict=True)
    ):
        require(
            type(bits) is list and len(bits) == 6 and all(type(x) is int for x in bits),
            "we5_frame",
        )
        # The first four fields must equal already validated u32 words,
        # including the sign bit of zero. Only the post head is new.
        require(
            bits[:4]
            == [
                score["primary"],
                score["bank"],
                score["vad"],
                U32.unpack(F32.pack(t.rms))[0],
            ],
            "we5_reference",
        )
        require(bits[4] == bits[1], "we5_control")
        require(i in window or bits[5] == bits[1], "we5_outside")
        p, b, post = t.primary >= PRIMARY, t.bank >= BANK, probability(bits[5]) >= BANK
        primary |= p
        bank |= b
        if first is None and (p or b):
            first = i
        if post_first is None and (p or post):
            post_first = i
        added += post and not b
        removed += b and not post
        if post and not (p or b):
            extra.append(i)

    combined = min((i for i in (first, post_first) if i is not None), default=None)
    _check(row, "first", first)
    _check(row, "post_first", post_first)
    _check(row, "combined_first", combined)
    _check(row, "new", first is None and post_first is not None)
    _check(row, "lost", first is not None and post_first is None)
    _check(
        row,
        "earlier",
        first is not None and post_first is not None and post_first < first,
    )
    _check(row, "exposed", not case["request"] and added > 0)
    return Wave(
        key=case["id"],
        voice=v,
        profile=profile,
        category=case["category"],
        pair=case["pair"],
        onset=case["onset"],
        end=case["end"],
        frames=n,
        detected=bool(event["detected"]),
        published=bool(event["clips"]),
        primary=primary,
        bank=bank,
        anchor=anchor,
        abstention=reason,
        replaced=len(window),
        first=first,
        post_first=post_first,
        combined_first=combined,
        bank_added=added,
        bank_removed=removed,
        extra=tuple(extra),
    )


def validate(row, case, event, record, raw):
    """Bind one WE5 JSON row to BA15 current, the cache record and S16LE bytes."""
    try:
        return _validate(row, case, event, record, raw)
    except (
        AttributeError,
        IndexError,
        KeyError,
        OverflowError,
        TypeError,
        ValueError,
        struct.error,
    ):
        raise Invalid("we5_input") from None


def _timing(waves, field):
    indices = [getattr(w, field) for w in waves]
    bands = [w.timing(i) for w, i in zip(waves, indices, strict=True)]
    return dict(
        index=percentiles([i for i in indices if i is not None]),
        absent=bands.count("absent"),
        premature=bands.count("premature"),
        timely=bands.count("timely"),
        late=bands.count("late"),
    )


def _cell(waves):
    both = [w for w in waves if w.first is not None and w.post_first is not None]
    new = [w for w in waves if w.first is None and w.post_first is not None]
    return dict(
        n=len(waves),
        frames=sum(w.frames for w in waves),
        detected=sum(w.detected for w in waves),
        published=sum(w.published for w in waves),
        primary=sum(w.primary for w in waves),
        bank=sum(w.bank for w in waves),
        abstained=sum(w.abstention is not None for w in waves),
        abstentions={
            reason: sum(w.abstention == reason for w in waves)
            for reason in ("no_anchor", "short_history", "prior_vad")
        },
        eligible=sum(w.abstention is None for w in waves),
        eligible_empty=sum(w.abstention is None and not w.replaced for w in waves),
        truncated=sum(0 < w.replaced < 5 for w in waves),
        replaced_frames=sum(w.replaced for w in waves),
        first=_timing(waves, "first"),
        post_first=_timing(waves, "post_first"),
        combined_first=_timing(waves, "combined_first"),
        new=len(new),
        new_timely=sum(w.timing(w.post_first) == "timely" for w in new),
        lost=sum(w.first is not None and w.post_first is None for w in waves),
        earlier=sum(w.post_first < w.first for w in both),
        later=sum(w.post_first > w.first for w in both),
        same=sum(w.post_first == w.first for w in both),
        neither=sum(w.first is None and w.post_first is None for w in waves),
        bank_added_waves=sum(bool(w.bank_added) for w in waves),
        bank_added_frames=sum(w.bank_added for w in waves),
        bank_removed_frames=sum(w.bank_removed for w in waves),
        exposed=sum(w.category != "request" and w.bank_added > 0 for w in waves),
        extra_waves=sum(bool(w.extra) for w in waves),
        extra_frames=sum(len(w.extra) for w in waves),
        extra_premature_frames=sum(
            w.timing(i) == "premature" for w in waves for i in w.extra
        ),
        new_premature_first=sum(
            w.timing(w.post_first) == "premature" and w.timing(w.first) != "premature"
            for w in waves
        ),
    )


def _groups(waves):
    requests = [w for w in waves if w.category == "request"]
    literal = [w for w in requests if w.pair == 0]
    return dict(
        all=_cell(waves),
        requests=_cell(requests),
        controls=_cell([w for w in waves if w.category != "request"]),
        off_literal=_cell(literal),
        off_literal_continuous=_cell(
            [w for w in literal if w.profile in ("near", "far")]
        ),
    )


def summarize(waves):
    """One verified pass. Added bank frames include simultaneous primary hits.

    Extra frames exclude those hits. A new premature extra frame still counts
    after an earlier shared crossing. Loss and delay use the replacement alone.
    The caller rejects a replica discrepancy before scoring.
    """
    require(type(waves) is dict and len(waves) == CASES, "we5_inventory")
    grid = product(range(4), range(72), range(4))
    for (key, w), (v, item, p) in zip(waves.items(), grid, strict=True):
        require(
            type(w) is Wave
            and w.key == key == f"blind-{40+v}-{item:03d}-{p}"
            and (w.voice, w.pair, w.category, w.profile)
            == (v, item % 12, CATEGORIES[item // 12], PROFILES[p]),
            "we5_order",
        )
    values = list(waves.values())
    counts = _groups(values)
    require(counts["all"]["frames"] == FRAMES, "we5_frames")
    controls, requests = counts["controls"], counts["requests"]
    blocked = {
        "exposed_control": controls["exposed"],
        "earlier_control": controls["earlier"],
        "new_premature": counts["all"]["extra_premature_frames"],
        "request_lost": requests["lost"],
        "request_delayed": requests["later"],
        "no_timely_continuous_literal_gain": not counts["off_literal_continuous"][
            "new_timely"
        ],
    }
    reasons = sorted(k for k, value in blocked.items() if value)
    return dict(
        **counts,
        by_category={
            c: _cell([w for w in values if w.category == c]) for c in CATEGORIES
        },
        by_voice={
            str(v): _groups([w for w in values if w.voice == v]) for v in range(4)
        },
        by_profile={
            p: _groups([w for w in values if w.profile == p]) for p in PROFILES
        },
        by_initial={g: _groups([w for w in values if w.initial == g]) for g in INITIAL},
        blocked_by=reasons,
        discarded=bool(reasons),
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
    )

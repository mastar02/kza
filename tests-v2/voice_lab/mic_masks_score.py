"""Compare both channels under a single mask, then change only that mask."""

import math
from collections import Counter
from statistics import NormalDist

import corpus
import wake_signal as wake
from experiment import require

PAIRS = ("A/B", "A/C", "B/C", "A160/B")
CLASSES = "VBU"
RANKS = ("first", "tie", "second", "absent")
FLOOR = wake.f32(0.2)
MINIMUM = 3
CUT = 30  # Tenths of a dB.


def labels(scores):
    """Frame::classify without echo, preserving Rust's strict f32 lower gate."""
    require(all(0 <= p <= 1 for p in scores), "bad_probability")
    return "".join("V" if p >= 0.5 else "B" if p < FLOOR else "U" for p in scores)


def window(onset, end):
    require(0 <= onset < min(end, wake.SAMPLES), "wrong_window")
    return "".join(
        "V"
        if onset <= i and i + corpus.FRAME <= end
        else "B"
        if i + corpus.FRAME <= onset or i >= end
        else "U"
        for i in range(0, wake.SAMPLES, corpus.FRAME)
    )


def _ratio(squares, mask, voice, background):
    # Mirror channels.rs. Round the ratio once, independently of display levels.
    speech = sum(s for s, m in zip(squares, mask, strict=True) if m == "V")
    floor = sum(s for s, m in zip(squares, mask, strict=True) if m == "B")
    if not speech or not floor:
        return None
    value = 100.0 * math.log10((speech / voice) / (floor / background))
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


def rank(delta):
    if delta is None:
        return "absent"
    return "first" if delta >= CUT else "second" if delta <= -CUT else "tie"


def compare(left, right, mask):
    """Classify a fixed physical pair. The sign always means left minus right."""
    require(
        len(mask) == len(left) == len(right) and set(mask) <= set(CLASSES), "bad_mask"
    )
    voice, background = mask.count("V"), mask.count("B")
    a, b = (_ratio(s, mask, voice, background) for s in (left, right))
    delta = a - b if None not in (a, b) and min(voice, background) >= MINIMUM else None
    return dict(
        voice=voice,
        background=background,
        ratios_tenths=[a, b],
        delta_tenths=delta,
        rank=rank(delta),
    )


def fixed_pair(left, right, mask):
    result = compare(left, right, mask)
    delta = result["delta_tenths"]
    swapped = compare(right, left, mask)
    require(
        swapped["ratios_tenths"] == result["ratios_tenths"][::-1]
        and swapped["delta_tenths"] == (-delta if delta is not None else None)
        and swapped["rank"]
        == {"first": "second", "second": "first"}.get(result["rank"], result["rank"]),
        "swap_failed",
    )
    for values, ratio in zip((left, right), result["ratios_tenths"], strict=True):
        valid = (
            ratio is not None and min(result["voice"], result["background"]) >= MINIMUM
        )
        require(
            compare(values, values, mask)["rank"] == ("tie" if valid else "absent"),
            "identity_failed",
        )
    return result


def control():
    first = [4096] * 3 + [256] * 9
    second = [8192] * 6 + [256] * 6
    rows = [
        fixed_pair(
            [corpus.FRAME * x**2 for x in first],
            [corpus.FRAME * x**2 for x in second],
            "V" * n + "B" * (12 - n),
        )
        for n in (6, 3)
    ]
    require(
        [r["ratios_tenths"] for r in rows] == [[211, 301], [241, 48]]
        and [r["delta_tenths"] for r in rows] == [-90, 193]
        and [r["rank"] for r in rows] == ["second", "first"],
        "algebra_failed",
    )
    return rows


def _quantiles(values):
    """Signed nearest ranks in integer tenths, including for a singleton."""
    ordered = sorted(values)
    return {
        f"p{i}": ordered[math.ceil(len(values) * i / 100) - 1] if values else None
        for i in (10, 50, 90)
    }


def _rate(hits, total):
    if not total:
        return dict(hits=0, total=0, rate=None, wilson95=None)
    p, z = hits / total, NormalDist().inv_cdf(0.975)
    center, scale = p + z * z / (2 * total), 1 + z * z / total
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)
    return dict(
        hits=hits,
        total=total,
        rate=p,
        wilson95=[
            (center - radius) / scale if hits else 0.0,
            (center + radius) / scale if hits < total else 1.0,
        ],
    )


def _sensitivity(hits, eligible):
    total = sum(eligible.values())
    count = sum(hits.values())
    dropped = [
        (count - hits[v]) / (total - n) for v, n in eligible.items() if total > n
    ]
    return _rate(count, total) | dict(
        leave_voice_out=len(dropped),
        leave_voice_out_range=[min(dropped), max(dropped)] if dropped else None,
    )


def _matrix(values, names):
    return {a: {b: values[a, b] for b in names} for a in names}


def transition(rows, before, after):
    """Keep absence in the matrix. Never call absence a tie or disagreement."""
    votes, labels_by_frame = Counter(), Counter()
    voices = {row["voice_index"]: 0 for row in rows}
    eligible, changed, flipped = Counter(voices), Counter(), Counter()
    deltas = []
    for row in rows:
        (a, ma), (b, mb) = (resolve(row, ref) for ref in (before, after))
        labels_by_frame.update(zip(ma, mb, strict=True))
        votes[a["rank"], b["rank"]] += 1
        if "absent" in (a["rank"], b["rank"]):
            continue
        v = row["voice_index"]
        eligible[v] += 1
        changed[v] += a["rank"] != b["rank"]
        flipped[v] += {a["rank"], b["rank"]} == {"first", "second"}
        deltas.append(b["delta_tenths"] - a["delta_tenths"])
    return dict(
        cases=len(rows),
        coverage_lost=sum(votes[s, "absent"] for s in RANKS[:-1]),
        coverage_gained=sum(votes["absent", s] for s in RANKS[:-1]),
        ranks=_matrix(votes, RANKS),
        frames=_matrix(labels_by_frame, CLASSES),
        frame_changes=sum(v for (a, b), v in labels_by_frame.items() if a != b),
        changes=_sensitivity(changed, eligible),
        flips=_sensitivity(flipped, eligible),
        shift_tenths=_quantiles(deltas),
    )


def resolve(row, ref):
    pair, source = ref
    left, right = pair.split("/")
    key = {"first": left, "second": right, "window": "window"}[source]
    return row["pairs"][pair][source], row["masks"][key]


def _view(values):
    deltas = [v["delta_tenths"] for v in values if v["rank"] != "absent"]
    return dict(
        coverage=_rate(len(deltas), len(values)),
        few_voice=sum(v["voice"] < MINIMUM for v in values),
        few_background=sum(v["background"] < MINIMUM for v in values),
        zero_power_after_minimum=sum(
            v["rank"] == "absent" and min(v["voice"], v["background"]) >= MINIMUM
            for v in values
        ),
        ranks={s: sum(v["rank"] == s for v in values) for s in RANKS},
        delta_tenths=_quantiles(deltas),
    )


def summarize(rows):
    sources = ("first", "second", "window")
    result = {}
    for pair in PAIRS:
        result[pair] = dict(
            views={s: _view([row["pairs"][pair][s] for row in rows]) for s in sources},
            role=transition(rows, (pair, "first"), (pair, "second")),
            first_to_window=transition(rows, (pair, "first"), (pair, "window")),
            second_to_window=transition(rows, (pair, "second"), (pair, "window")),
        )
    return dict(
        pairs=result,
        suppress_first_160_ms={
            s: transition(rows, ("A/B", s), ("A160/B", s)) for s in sources
        },
    )

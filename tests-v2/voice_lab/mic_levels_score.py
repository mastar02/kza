"""Paired wake crossings and a noncompensatory rule for further testing."""

import measure
import mic_levels_signal as audio
import wake_signal as wake
from experiment import require

CANDIDATES = tuple(d for d in audio.GAINS if d)
PAIRS = (
    *((audio.key(m, 0), audio.key(m, d)) for m in audio.LEVELS for d in CANDIDATES),
    ("A0", "B0"),
    ("A0", "C0"),
    *(("original", v) for v in audio.VIEWS[1:]),
)


def _view(values: list[dict]) -> dict:
    out = dict(
        ms=measure.percentiles([v["ms"] for v in values]),
        saturated_cases=sum(v["saturated"] > 0 for v in values),
        **{
            k: sum(v[k] for v in values)
            for k in ("saturated", "over_range", "near_full")
        },
    )
    for h in wake.GATES:
        scores = [v["heads"][h] for v in values]
        crossed = sum(x["crossed"] for x in scores)
        out[h] = dict(
            crossed=crossed,
            rate=measure.rate(crossed, len(scores)),
            tail_peak=sum(x["frame"] > wake.FRAMES for x in scores),
            tail_above=sum(x["crossed"] and x["frame"] > wake.FRAMES for x in scores),
            peak_frame=measure.percentiles([x["frame"] for x in scores]),
        )
    return out


def _pair(rows: list[dict], before: str, after: str) -> dict:
    pairs = [(r["views"][before], r["views"][after]) for r in rows]
    out = dict(
        more_saturated=sum(b["saturated"] > a["saturated"] for a, b in pairs),
        fewer_saturated=sum(b["saturated"] < a["saturated"] for a, b in pairs),
        saturation_delta=sum(b["saturated"] - a["saturated"] for a, b in pairs),
        near_full_delta=sum(b["near_full"] - a["near_full"] for a, b in pairs),
    )
    for h in wake.GATES:
        scores = [(a["heads"][h], b["heads"][h]) for a, b in pairs]
        gained = [b for a, b in scores if b["crossed"] and not a["crossed"]]
        lost = [a for a, b in scores if a["crossed"] and not b["crossed"]]
        out[h] = dict(
            gained=len(gained),
            lost=len(lost),
            net=len(gained) - len(lost),
            gained_with_tail_peak=sum(x["frame"] > wake.FRAMES for x in gained),
            lost_with_tail_peak=sum(x["frame"] > wake.FRAMES for x in lost),
            shifted=sum(a["frame"] != b["frame"] for a, b in scores),
            delta_frame=measure.percentiles(
                [b["frame"] - a["frame"] for a, b in scores], signed=True
            ),
            delta_peak_ppm=measure.percentiles(
                [(b["peak"] - a["peak"]) * 1e6 for a, b in scores], signed=True
            ),
        )
    return out


def summarize(rows: list[dict]) -> dict:
    """Keep both gross movements even when crossings cancel in the aggregate."""
    views = {name: _view([r["views"][name] for r in rows]) for name in audio.VIEWS}
    differences = {}
    for a, b in PAIRS:
        delta = _pair(rows, a, b)
        for h in wake.GATES:
            require(
                views[b][h]["crossed"] - views[a][h]["crossed"] == delta[h]["net"],
                "wrong_pairing",
            )
        differences[a + "_to_" + b] = delta
    return dict(
        n=len(rows),
        end_outside=sum(r["mixing"]["end_outside"] for r in rows),
        prefix_exceeded={
            m: sum(r["mixing"]["levels"][m]["exceeded"] for r in rows)
            for m in audio.LEVELS
        },
        views=views,
        pairs=differences,
    )


def report(rows: list[dict]) -> dict:
    """Classify controls with a name separately from those without an initial call."""
    groups = {k: summarize([r for r in rows if r["group"] == k]) for k in wake.GROUPS}
    require(sum(g["n"] for g in groups.values()) == len(rows), "unknown_group")
    return dict(overall=summarize(rows), groups=groups)


def decision(banks: dict, head: str, db: int) -> dict:
    """A gain on one head cannot offset another head, case, mixture or split."""
    require(
        banks.keys() == set(wake.BANKS) and head in wake.GATES and db in CANDIDATES,
        "unknown_candidate",
    )
    gains = {}
    lost = addressed = unaddressed = increased = 0
    for name in wake.BANKS:
        groups = banks[name]["groups"]
        gains[name] = {}
        for mix in audio.LEVELS:
            pair = audio.key(mix, 0) + "_to_" + audio.key(mix, db)
            base = groups["request"]["pairs"][pair][head]
            gains[name][mix] = base["gained"]
            lost += base["lost"]
            addressed += groups["addressed_control"]["pairs"][pair][head]["gained"]
            unaddressed += groups["unaddressed"]["pairs"][pair][head]["gained"]
            increased += banks[name]["overall"]["pairs"][pair]["more_saturated"]
    positive = all(any(gains[k].values()) for k in ("tune", "holdout"))
    eligible = positive and not (lost or addressed or unaddressed or increased)
    return dict(
        gains_by_bank_and_mix=gains,
        lost_requests=lost,
        new_addressed_controls=addressed,
        new_unaddressed=unaddressed,
        increased_saturation=increased,
        gains_in_every_mix=all(all(gains[k].values()) for k in ("tune", "holdout")),
        additional_lab_test_only=eligible,
    )


def criterion(banks: dict) -> dict:
    return {
        h: {f"{db:+d}": decision(banks, h, db) for db in CANDIDATES} for h in wake.GATES
    }

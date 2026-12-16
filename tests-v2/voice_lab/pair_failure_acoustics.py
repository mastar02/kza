"""Positional acoustic evidence. No trigger, intention or authorization inferred."""

import flow_pairs_score as geometry
from bridge_proof import TAIL
from bridge_proof_inputs import FRAME, METHODS
from causal_cover_cache import probability
from experiment import require
from flow_pairs_score import POSITIONS
from name_cover import BANK_MIN
from pair_failure_score import _cross
from rebind_reads import PROBE_MIN, THRESHOLD, same

LIMITS = dict(primary=THRESHOLD, bank=BANK_MIN, probe=PROBE_MIN)


def _category(channels, window):
    if not window:
        return "unobserved"
    ordinary = bool(channels["primary"] or channels["bank"])
    probe = bool(channels["probe"])
    return ("none", "ordinary_only", "probe_only", "both")[
        int(ordinary) + 2 * int(probe)
    ]


def _window(high, window, onset, detailed=False):
    hits = {name: [i for i in window if flags[i]] for name, flags in high.items()}
    result = dict(frames=len(window), high=_category(hits, window))
    if detailed:
        # A run already high before this body is not a new crossing.
        rises = {
            name: [i for i in ids if i > 0 and not high[name][i - 1]]
            for name, ids in hits.items()
        }
        result["rise"] = _category(rises, window)
        result["channels"] = {
            name: dict(
                high_frames=len(ids),
                rises=len(rises[name]),
                first_high_end_samples=(ids[0] + 1) * FRAME - onset if ids else None,
                first_rise_end_samples=(rises[name][0] + 1) * FRAME - onset
                if rises[name]
                else None,
            )
            for name, ids in hits.items()
        }
    return result


def signals(scores, zones):
    """Three disjoint windows per body. Boundary frames are never interior evidence."""
    high = {
        name: [probability(s[name]) >= limit for s in scores]
        for name, limit in LIMITS.items()
    }
    samples = len(scores) * FRAME
    a, b = zones
    require(
        0 <= a["onset"] < a["end"] <= b["onset"] < b["end"] <= samples, "invalid_bodies"
    )
    result = {}
    for position, z, stop in zip(POSITIONS, zones, (b["onset"], samples), strict=True):
        start, end = z["onset"], z["end"]
        inside = range((start + FRAME - 1) // FRAME, end // FRAME)
        touching = range(start // FRAME, (end + FRAME - 1) // FRAME)
        edge = [i for i in touching if i not in inside]
        after = range(touching.stop, min(stop, end + TAIL * FRAME) // FRAME)
        result[position] = dict(
            interior=_window(high, inside, start, True),
            edge=_window(high, edge, start),
            after=_window(high, after, start),
        )
    return result


def _contact(i, c, z, effect):
    start = max(c["start"] - z["onset"], 0)
    end = max(z["end"] - c["end"], 0)
    return dict(
        ordinal=i,
        kind=c["kind"],
        geometry=c["shape"],
        missing_start_samples=start,
        missing_end_samples=end,
        missing_edge=("whole", "start", "end", "both")[
            int(bool(start)) + 2 * int(bool(end))
        ],
        effect=effect,
    )


def delivery(event, zones, case):
    """Join ordered publications to the fixed audit. Never match by nearest peak."""
    native = geometry.score(event, zones)
    clips = native["clips"]
    for i, (clip, archived, raw) in enumerate(
        zip(clips, case["clips"], event["clips"], strict=True)
    ):
        require(
            same(archived["ordinal"], i)
            and all(
                same(clip[k], archived[k])
                for k in ("start", "end", "kind", "cut", "contested", "unverified")
            )
            and clip["shape"] == archived["geometry"]
            and same(clip["overlap"], archived["overlap_samples"])
            and raw["command_tail"] == archived["tail"],
            "changed_publication",
        )
    positions = {}
    for j, name in enumerate(POSITIONS):
        p = case["positions"][name]
        ids = [i for i, c in enumerate(clips) if c["overlap"][j]]
        require(
            p["status"] == native["positions"][name]["status"]
            and same(p["contacts"], ids),
            "different_contact",
        )
        positions[name] = dict(
            status=p["status"],
            contacts=[
                _contact(i, clips[i], zones[j], case["clips"][i]["effect"]) for i in ids
            ],
        )
    return dict(
        positions=positions,
        shared_clip=any(c["shape"] == "mixed" for c in clips),
        unlocated_outcome=native["unlocated_outcome"],
    )


def _position(rows, method, name):
    views = [
        (r["signals"][name], r["methods"][method]["positions"][name]) for r in rows
    ]
    return dict(
        high_to_geometry=_cross((s["interior"]["high"], p["status"]) for s, p in views),
        rise_to_geometry=_cross((s["interior"]["rise"], p["status"]) for s, p in views),
        absent_edge_by_after=_cross(
            (s["edge"]["high"], s["after"]["high"])
            for s, p in views
            if p["status"] == "absent" and s["interior"]["high"] == "none"
        ),
        high_to_contact_edge=_cross(
            (s["interior"]["high"], c["missing_edge"])
            for s, p in views
            for c in p["contacts"]
        ),
        high_to_effect_edge=_cross(
            (s["interior"]["high"], c["missing_edge"])
            for s, p in views
            for c in p["contacts"]
            if c["effect"]
        ),
    )


def summarize(rows):
    result = dict(
        waves=len(rows),
        joint_high=_cross(
            (
                r["signals"]["first"]["interior"]["high"],
                r["signals"]["second"]["interior"]["high"],
            )
            for r in rows
        ),
        methods={},
    )
    for method in METHODS:
        data = [r["methods"][method] for r in rows]
        result["methods"][method] = dict(
            **{pos: _position(rows, method, pos) for pos in POSITIONS},
            shared_clip=sum(c["shared_clip"] for c in data),
            unlocated_outcome=sum(c["unlocated_outcome"] for c in data),
            absent_second_by_first_geometry=_cross(
                (
                    r["signals"]["second"]["interior"]["high"],
                    c["positions"]["first"]["status"],
                )
                for r, c in zip(rows, data, strict=True)
                if c["positions"]["second"]["status"] == "absent"
            ),
        )
    return result

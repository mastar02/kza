"""PC3. Synthetic paired waves only. No private meter, inference or dispatch."""

from collections import Counter

from causal_cover_cache import probability
from experiment import Invalid, require
import flow_pairs_inputs as grid
from flow_pairs_score import POSITIONS, SHAPES
import rearm_proof
from rearm_proof_inputs import FRAME, PAIRS, archive_sha, manifest
from rebind_reads import PROBE_MIN, THRESHOLD

WARM, QUIET, BLOCK = 32, 12, 750
KINDS = ("", "primary", "probe", "both")
CLASSES = ("off_here", "other", "control")
# flow_pairs_bank.plan exhausts all six tune sources of this request.
LOCAL_OFF = frozenset(
    f"tune-{voice}-001-{profile}" for voice in range(3) for profile in range(2)
)


def _bits(score):
    return int(probability(score["primary"]) >= THRESHOLD) | (
        int(probability(score["probe"]) >= PROBE_MIN) << 1
    )


def _groups(bits):
    """One fresh hypothetical grant. Zero-based, half-open frame intervals."""
    mask = 0
    for i in range(WARM, len(bits)):
        if bits[i]:
            if not mask:
                start = i
            mask |= bits[i]
            end = i + 1
        if mask and (i + 1 - end == QUIET or i + 1 == len(bits)):
            left = start - WARM < QUIET
            right = i + 1 - end < QUIET
            margin = ("complete", "left", "right", "both")[left + 2 * right]
            yield start, end, KINDS[mask], margin
            mask = 0


def _locate(start, end, zones):
    """A crossing frame straddling even a single sample is not attributable."""
    hits = []
    for pos, z in zip(POSITIONS, zones, strict=True):
        if start < z["end"] and end > z["onset"]:
            if z["onset"] <= start and end <= z["end"]:
                return pos
            hits.append(pos)
    return ("outside", "edge", "mixed")[len(hits)]


def _category(zone):
    if not zone["request"]:
        return "control"
    # zones.jsonl is pinned. Tune phrase 001 is the sole local off request.
    if zone["expected"] == "off" and zone["source"] in LOCAL_OFF:
        return "off_here"
    return "other"


def _meter(bits, zones, probe, frames, groups):
    require(0 < len(bits) - WARM < BLOCK, "wrong_grant_size")
    warm, measured = bits[:WARM], bits[WARM:]
    frames.update(
        warm_frames=WARM,
        warm_primary=warm.count(1) + warm.count(3),
        warm_probe=warm.count(2) + warm.count(3),
        measured_frames=len(measured),
        primary_frames=measured.count(1) + measured.count(3),
        probe_frames=measured.count(2) + measured.count(3),
        both_frames=measured.count(3),
    )
    classes = dict(zip(POSITIONS, map(_category, zones), strict=True))
    attributed = Counter()
    first = None
    for start, end, kind, margin in _groups(bits):
        place = _locate(start * FRAME, end * FRAME, zones)
        groups[kind, margin, place, classes.get(place)] += 1
        if kind == "probe" and margin == "complete":
            attributed[place] += 1
        if probe is not None and start < probe <= end:
            first = (kind, margin, place)
    # first_probe is one-based. Never substitute a later visible crossing.
    if probe is None or probe <= WARM:
        return attributed, False, None
    require(first is not None and bits[probe - 1] & 2, "missing_probe")
    return attributed, bits[probe - 1] == 2, first


def _late_unknown(row, clip):
    # RA1 uses one issue for several causes. Only an unavailable late
    # verdict can coexist with this arm's immutable publication guarantees.
    issues = [i for i in row["issues"] if i.startswith("initial.")]
    if not issues:
        return False
    require(
        issues == ["initial.unverified_delivery"]
        and clip is not None
        and clip["kind"] == 5
        and clip["unknown"]
        and not any(clip[k] for k in ("cut", "unverified", "contested", "continued")),
        "bad_initial",
    )
    return True


def _wave(row, scores, zones, frames, groups):
    proof = row["first_attempt"]
    probe, veto = proof["first_probe"], proof["first_veto"]
    attributed, bit, first = _meter(
        list(map(_bits, scores)), zones, probe, frames, groups
    )
    edge = row["comparisons"]["initial"]
    old, new = (row["arms"][k] for k in ("current", "subordinate"))
    index = edge["added"][0] if edge["added"] else None
    clip = new["clips"][index] if index is not None else None
    unknown = _late_unknown(row, clip)
    require(clip is None or probe is not None, "missing_probe")
    comparable = old["comparable"] and new["comparable"]
    positions = {}
    for i, (pos, zone) in enumerate(zip(POSITIONS, zones, strict=True)):
        touch = clip is not None and bool(clip["overlap"][i])
        previous = old["with_followups"][pos] if comparable else None
        strict = (
            touch
            and zone["request"]
            and not unknown
            and comparable
            and previous["contacts"] == 0
            and new["with_followups"][pos]["contacts"] == 1
            and new["positions"][pos]["unflagged_whole"]
        )
        exclusive = strict and bit and first[:2] == ("probe", "complete")
        before = probe is not None and probe * FRAME <= zone["onset"]
        vetoed = veto is not None and veto * FRAME <= zone["onset"]
        positions[pos] = {
            "class": _category(zone),
            "exclusive_groups": attributed[pos],
            "with_exclusive": bool(attributed[pos]),
            "probe_before": before,
            "veto_before": vetoed,
            "exclusive_after_probe": bool(attributed[pos]) and before,
            "exclusive_after_veto": bool(attributed[pos]) and vetoed,
            "touched": touch,
            "repeat": touch and comparable and previous["contacts"] > 0,
            "unknown": touch and not comparable,
            "tail_unknown": touch and unknown,
            "strict_gain": strict,
            "warm_loss": strict and probe is not None and probe <= WARM,
            "censored_loss": strict and bit and first[1] != "complete",
            "bit": strict and bit,
            "probe_alone": exclusive,
            "linked": exclusive and first[2] == pos,
        }
    return dict(
        id=row["id"],
        added=index,
        tail_unknown=unknown,
        shape=clip["shape"] if clip is not None else None,
        comparable=comparable,
        first_group=dict(kind=first[0], margin=first[1], place=first[2])
        if first
        else None,
        positions=positions,
    )


def _totals(items, category):
    matching = [p for p in items if p["class"] == category]
    return {"n": len(matching)} | {
        k: sum(p[k] for p in matching) for k in items[0] if k != "class"
    }


def _summary(proof, rows, frames, groups):
    positions = {}
    for pos in ("all", *POSITIONS):
        items = [
            item
            for row in rows
            for k, item in row["positions"].items()
            if pos in ("all", k)
        ]
        positions[pos] = {name: _totals(items, name) for name in CLASSES}
    shapes = Counter(r["shape"] for r in rows if r["added"] is not None)
    unknown = Counter(r["shape"] for r in rows if r["tail_unknown"])
    return dict(
        schema="nexa-synthetic-probe-links-v1",
        manifest_sha256=proof["manifest_sha256"],
        zones_sha256=grid.ZONES,
        cache_sha256=proof["cache_sha256"],
        waves=len(rows),
        provisional=True,
        pc2_public=None,
        actions_measured=False,
        production_authorized=False,
        frames=dict(frames),
        groups=[
            dict(kind=k, margin=m, place=p, category=c, n=n)
            for (k, m, p, c), n in sorted(groups.items())
        ],
        additions={shape: shapes[shape] for shape in SHAPES},
        tail_unknown=unknown.total(),
        tail_unknown_by_shape={shape: unknown[shape] for shape in SHAPES},
        noncomparable=sum(not r["comparable"] for r in rows),
        positions=positions,
    )


def evaluate(split, cases, streams, sides, records, pcm, *, labels=None, paced=False):
    """Same authenticated inputs as RA1. Return summary and synthetic rows."""
    require(split == PAIRS and paced is True, "paced_pairs_only")
    proof, evidence = rearm_proof.evaluate(
        split, cases, streams, sides, records, pcm, labels=labels, paced=paced
    )
    if callable(pcm):
        # A PCM loader runs after RA1 seals the metadata. Recheck the two
        # payloads we need again before matching the verified first crossing.
        try:
            require(
                manifest(labels, True) == grid.ZONES
                and archive_sha(sides["current"]["stored"], records)
                == proof["cache_sha256"],
                "changed_link_inputs",
            )
        except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
            raise Invalid("changed_link_inputs") from None
    frames, groups = Counter(), Counter()
    rows = [
        _wave(row, record["scores"], labels[row["id"]]["zones"], frames, groups)
        for row, record in zip(evidence, records, strict=True)
    ]
    return _summary(proof, rows, frames, groups), rows

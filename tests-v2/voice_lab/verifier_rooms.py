"""VT3. Paced four-room delivery, on the authenticated SF-W2 single input.

Intervals are relative to the nominal end of each clip in the original WAV.
They are not timings of intent processing, playback or physical actions.
"""

import re
from collections import Counter

import verifier_cpu as cpu
from experiment import Invalid, require
from phase_repeat_inputs import parse

FRAME = 1280
PERIOD_US = 80_000
COUNTS = ("frames", "recoveries", "detected", "selected", "published", "dropped")
TRACES = ("lag_us", "wake_us")
FIELDS = {"id", "sha256", "threads", "reverse", "rooms", "clips"}
CLIP = {"room", "kind", "start", "end", "shadow", "shadow_ms", "received_us"}


def _uint(x):
    return type(x) is int and 0 <= x < 2**64


def _interval(c, frames):
    require(
        all(_uint(c[k]) for k in ("start", "end", "kind", "shadow_ms"))
        and c["start"] < c["end"] <= frames * FRAME
        and c["start"] % FRAME == c["end"] % FRAME == 0
        and c["shadow_ms"] < 2**32
        and type(c["shadow"]) is str,
        "interval",
    )
    c["shadow"].encode("utf-8")
    require(
        (c["kind"] == 1 and c["shadow"] == "" and c["shadow_ms"] == 0)
        or (c["kind"] == 5 and c["shadow"].strip()),
        "verifier",
    )


def _reference(events):
    slots, groups = cpu._original(events)
    waves = [e for e in events if any(c["kind"] == 5 for c in e["clips"])]
    for wave, slot in zip(waves, slots, strict=True):
        require(
            wave["id"] == slot[0]
            and len(wave["clips"]) == 1
            and type(wave["sha256"]) is str
            and re.fullmatch("[a-f0-9]{64}", wave["sha256"])
            and all(_uint(wave[k]) for k in ("frames", "detected", "selected"))
            and 1 <= wave["selected"] <= wave["detected"] <= wave["frames"],
            "original",
        )
        _interval(wave["clips"][0], wave["frames"])
    return waves, groups


def _room(r, frames):
    require(
        type(r) is dict
        and r.keys() == {*COUNTS, *TRACES}
        and all(_uint(r[k]) for k in COUNTS)
        and r["frames"] == frames
        and r["published"] <= r["selected"] <= r["detected"] <= frames
        and all(
            type(r[k]) is list and len(r[k]) == frames and all(map(_uint, r[k]))
            for k in TRACES
        ),
        "room",
    )


def _validate(row, wave, threads, reverse):
    rooms, clips = row["rooms"], row["clips"]
    require(
        row.keys() == FIELDS
        and row["id"] == wave["id"]
        and row["sha256"] == wave["sha256"]
        and type(row["threads"]) is int
        and row["threads"] == threads
        and row["reverse"] is reverse
        and type(rooms) is list
        and len(rooms) == 4
        and type(clips) is list,
        "wave",
    )
    for room in rooms:
        _room(room, wave["frames"])
    published = [0] * 4
    for c in clips:
        require(
            type(c) is dict
            and c.keys() == CLIP
            and _uint(c["room"])
            and c["room"] < 4
            and _uint(c["received_us"]),
            "clip",
        )
        _interval(c, wave["frames"])
        published[c["room"]] += 1
        c["delivery_us"] = c["received_us"] - c["end"] // FRAME * PERIOD_US
        require(c["delivery_us"] >= 0, "negative_delivery")
    require(published == [r["published"] for r in rooms], "unbound_publication")


def _observe(row, wave):
    rooms, clips = row["rooms"], row["clips"]
    original = wave["clips"][0]
    desk = [c for c in clips if c["room"] == 0]
    secondary = [c for c in desk if c["kind"] == 5]
    present = any(
        all(c[k] == original[k] for k in ("start", "end", "shadow")) for c in secondary
    )
    # Count a matching publication even among extras, but never choose
    # one of several latencies or substitute a different clip.
    exact = present and len(clips) == 1
    flags = dict(
        exact=exact,
        missing=not present,
        desk_absent=not desk,
        extra_publications=len(clips) - int(bool(desk)),
        kind_changed=len(desk) != len(secondary),
        geometry_changed=any(
            c["start"] != original["start"] or c["end"] != original["end"] for c in desk
        ),
        text_changed=any(c["shadow"] != original["shadow"] for c in secondary),
        shadow_gt_delivery=any(c["shadow_ms"] * 1000 > c["delivery_us"] for c in clips),
        detected_changed=rooms[0]["detected"] != wave["detected"],
        selected_changed=rooms[0]["selected"] != wave["selected"],
        noise_activations=sum(r["detected"] for r in rooms[1:]),
    )
    return dict(rooms=rooms, counts=flags, sample=clips[0] if exact else None)


def _read(raw, waves, order, threads):
    require(type(raw) is bytes and raw.endswith(b"\n") and b"\r" not in raw, "ledger")
    reverse = order == "reverse"
    lines = raw[:-1].split(b"\n")
    if reverse:
        lines.reverse()
    observations = []
    for line, wave in zip(lines, waves, strict=True):
        row = parse(line.decode("utf-8"))
        _validate(row, wave, threads, reverse)
        observations.append(_observe(row, wave))
    return observations


def _timings(values):
    qs = (50, 95, 99)
    ranks = cpu._ranks(values, qs) if values else dict.fromkeys(qs)
    return dict(
        n=len(values),
        max=max(values, default=None),
        **{f"p{k}": v for k, v in ranks.items()},
    )


def _room_stats(rooms, one):
    stats = {k: sum(r[k] for r in rooms) for k in COUNTS}
    # Drops before selection can make this a lower bound, never subtract
    # a drop recorded in another wave or room to excuse an absent delivery.
    stats["unaccounted"] = sum(
        max(0, r["selected"] - r["published"] - r["dropped"]) for r in rooms
    )
    for k in TRACES:
        values = [t for r in rooms for t in r[k]]
        before = (t for r in one for t in r[k])
        stats[k] = dict(
            **_timings(values),
            gt_80ms=sum(t > PERIOD_US for t in values),
            vs_one=_paired(before, values),
        )
    return stats


def _paired(before, after):
    # Pair the same wave (and frame, for a trace) before ranking deltas.
    deltas = [b - a for a, b in zip(before, after, strict=True)]
    return dict(
        faster=sum(d < 0 for d in deltas),
        equal=sum(d == 0 for d in deltas),
        slower=sum(d > 0 for d in deltas),
        delta=_timings(deltas),
    )


def _group(indices, rows, one):
    selected = [rows[i] for i in indices]
    counts = Counter()
    for r in selected:
        counts.update(r["counts"])
    delivered = [r["sample"] for r in selected if r["sample"] is not None]
    pairs = [(one[i]["sample"], rows[i]["sample"]) for i in indices]
    both = [(a, b) for a, b in pairs if a is not None and b is not None]
    return dict(
        n=len(indices),
        **counts,
        rooms={
            str(j): _room_stats(
                [r["rooms"][j] for r in selected], [one[i]["rooms"][j] for i in indices]
            )
            for j in range(4)
        },
        delivery_us=_timings([c["delivery_us"] for c in delivered]),
        shadow_ms=_timings([c["shadow_ms"] for c in delivered]),
        vs_one=dict(
            matched=len(both),
            lost=sum(a is not None and b is None for a, b in pairs),
            recovered=sum(a is None and b is not None for a, b in pairs),
            neither=sum(a is None and b is None for a, b in pairs),
            **{
                key: _paired((a[key] for a, _ in both), (b[key] for _, b in both))
                for key in ("shadow_ms", "delivery_us")
            },
        ),
    )


def _blockers(cells, threads):
    reasons = []
    for order, runs in cells.items():
        candidate = runs[threads]["all"]
        one = runs["1"]["all"]
        for k in (
            "missing",
            "extra_publications",
            "kind_changed",
            "geometry_changed",
            "text_changed",
            "shadow_gt_delivery",
            "detected_changed",
            "selected_changed",
            "noise_activations",
        ):
            if candidate[k]:
                reasons.append(f"{order}_{k}")
        rooms = candidate["rooms"].values()
        for k in ("dropped", "recoveries", "unaccounted"):
            if any(r[k] for r in rooms):
                reasons.append(f"{order}_{k}")
        for k in TRACES:
            if any(r[k]["gt_80ms"] for r in rooms):
                reasons.append(f"{order}_{k}_overrun")
        if candidate["vs_one"]["matched"] != candidate["n"]:
            reasons.append(f"{order}_incomplete_pairs")
            continue
        for k in ("shadow_ms", "delivery_us"):
            baseline = one[k]["p95"]
            if not baseline or 100 * candidate[k]["p95"] > 85 * baseline:
                reasons.append(f"{order}_{k}_p95_insufficient_gain")
        if candidate["delivery_us"]["p99"] > one["delivery_us"]["p99"]:
            reasons.append(f"{order}_delivery_us_p99_regression")
    return reasons


def summarize(events, ledgers):
    """Aggregate six authenticated JSONL streams keyed by (order, threads).

    Flags can overlap. Missing means no original match. Only a sole, exact
    publication is timed. A partial pairing cannot pass the percentile gate.
    """
    try:
        waves, groups = _reference(events)
        require(
            type(ledgers) is dict
            and all(
                type(k) is tuple
                and len(k) == 2
                and type(k[0]) is str
                and type(k[1]) is int
                for k in ledgers
            )
            and ledgers.keys() == {(o, t) for o in cpu.ORDERS for t in cpu.THREADS},
            "grid",
        )
        cells = {}
        for order in cpu.ORDERS:
            one = _read(ledgers[order, 1], waves, order, 1)
            cells[order] = {}
            for t in cpu.THREADS:
                rows = one if t == 1 else _read(ledgers[order, t], waves, order, t)
                cells[order][str(t)] = {
                    k: _group(indices, rows, one) for k, indices in groups.items()
                }
        return dict(
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            cells=cells,
            blocked_by={k: _blockers(cells, k) for k in ("2", "4")},
        )
    except (Invalid, KeyError, TypeError, ValueError, OverflowError, RecursionError):
        raise Invalid("verifier_rooms") from None

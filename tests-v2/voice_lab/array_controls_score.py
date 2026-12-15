"""Score one simultaneous four-room scene once, irrespective of arrival order."""

from collections import Counter, defaultdict

import array_controls_plan as plan
import array_lab as lab
import array_onnx_p12 as probe
from experiment import require

EVENTS = ("crossed", "detected", "published")
COUNTERS = (
    *EVENTS,
    "single_clear",
    "single_ambiguous",
    "duplicate",
    "emissions",
    "detections",
    "yielded",
)
PHASES = ("none", "a", "b", "both", "outside", "boundary")


def window(scene, samples, role, key):
    if scene[key] is None:
        return None
    sample = samples[scene[key]]
    shift = plan.SHIFT_A if key == "a" else scene["shift_b"]
    channel = role if key == "a" else (role + 2) % 4
    offset = (shift + plan.PROFILE["delay"][channel]) * lab.FRAME
    return sample["onset"] + offset, sample["end"] + offset


def timing(scene, samples, role, tick):
    if tick is None:
        return dict(frame=None, phase="none")
    start = tick * lab.FRAME
    end = start + lab.FRAME
    offsets = {}
    hits = []
    for key in ("a", "b"):
        span = window(scene, samples, role, key)
        if span:
            offsets[key + "_ms"] = (end - span[0]) / 16
            if span[0] < end and span[1] > start:
                hits.append(key)
    phase = "both" if len(hits) == 2 else hits[0] if hits else "outside"
    return dict(frame=tick, phase=phase, **offsets)


def arm(scene, samples, t, name, raw, traces):
    observation = raw.copy()
    fed = probe.applied(t, name, traces, observation)
    require(set(observation) == {"counts", "publications"}, "control_fields")
    counts, events = observation["counts"], observation["publications"]
    lab.validate_publications(counts, events)
    by_room = {}
    for role, signal in enumerate(fed):
        room = lab.ROOMS[(t["rotation"] + role) % 4]
        w = counts[room]
        require(
            signal["frames"] == scene["frames"]
            and w["detected"] <= signal["primary_frames"]
            and w["published"] <= w["selected"] <= w["detected"]
            and w["yielded"] <= w["detected"],
            "unbound_control_counter",
        )
        by_room[room] = timing(scene, samples, role, signal["first_frame"])
    first = min(
        (v["frame"] for v in by_room.values() if v["frame"] is not None), default=None
    )
    phases = {v["phase"] for v in by_room.values() if v["frame"] == first}
    primary_phase = next(iter(phases)) if len(phases) == 1 else "boundary"
    origins = {
        lab.ROOMS[(t["rotation"] + offset) % 4]: key
        for offset, key in ((0, "a"), (2, "b"))
        if scene[key] is not None
    }
    return dict(
        crossed=first is not None,
        detected=any(w["detected"] for w in counts.values()),
        published=bool(events),
        single_clear=len(events) == 1 and not events[0]["ambiguous"],
        single_ambiguous=len(events) == 1 and events[0]["ambiguous"],
        duplicate=len(events) > 1,
        emissions=len(events),
        detections=sum(w["detected"] for w in counts.values()),
        yielded=sum(w["yielded"] for w in counts.values()),
        phase=primary_phase,
        timing=by_room,
        counts=counts,
        publications=[dict(e, at=origins.get(e["room"], "other")) for e in events],
    )


def signature(trial):
    return sorted(
        (e["room"], e["ambiguous"], e["solo"], e["recovered"])
        for e in trial["publications"]
    )


def exposure(rows, rotation=None):
    """Every selected scene contributes its duration once, never four or eight times."""
    frames = sum(row["label"]["frames"] for row in rows)
    hours = frames * 0.08 / 3600
    repeats = 8 if rotation is None else 2
    trials = [
        t
        for row in rows
        for t in row["trials"]
        if rotation is None or t["rotation"] == rotation
    ]
    require(
        len(trials) == len(rows) * repeats and hours > 0, "incomplete_control_exposure"
    )
    methods = {}
    for name in probe.ARMS:
        values = [trial["arms"][name] for trial in trials]
        changes = list(zip(values[::2], values[1::2], strict=True))

        def per_hour(field):
            return round(sum(v[field] for v in values) / repeats / hours, 4)

        preference = Counter(e["at"] for v in values for e in v["publications"])
        methods[name] = dict(
            **{k: sum(v[k] for v in values) for k in COUNTERS},
            first_block={k: sum(v["phase"] == k for v in values) for k in PHASES},
            published_at={k: preference[k] for k in ("a", "b", "other")},
            order_changed=sum(signature(a) != signature(b) for a, b in changes),
            order_detection_changed=sum(
                a["detected"] != b["detected"] for a, b in changes
            ),
            per_scene_hour=dict(
                any_crossing=per_hour("crossed"),
                any_detection=per_hour("detected"),
                any_publication=per_hour("published"),
                emissions=per_hour("emissions"),
            ),
        )
    return dict(
        scenes=len(rows),
        frames=frames,
        hours=hours,
        extra_frames=frames - sum(r["label"]["longest_input_frames"] for r in rows),
        repetitions=repeats,
        raw_p12_trials=sum(t["raw_p12"] for t in trials),
        raw_p12_per_scene_hour=round(
            sum(t["raw_p12"] for t in trials) / repeats / hours, 4
        ),
        trials=len(trials),
        order_pairs=len(trials) // 2,
        arms=methods,
        versus_primary={
            name: {
                k: dict(
                    new=sum(
                        not t["arms"]["primary"][k] and t["arms"][name][k]
                        for t in trials
                    ),
                    lost=sum(
                        t["arms"]["primary"][k] and not t["arms"][name][k]
                        for t in trials
                    ),
                )
                for k in EVENTS
            }
            for name in probe.ARMS[1:]
        },
    )


def paired(rows):
    singles = {
        row["label"]["control"]: row for row in rows if row["label"]["mix"] == "a"
    }
    backgrounds = {
        row["label"]["group"]: row for row in rows if row["label"]["mix"] == "b"
    }
    pairs = defaultdict(list)
    for row in rows:
        label = row["label"]
        if label["mix"] != "ab":
            continue
        a = singles[label["control"]]
        b = backgrounds[label["group"]]
        for single, media, mix in zip(
            a["trials"], b["trials"], row["trials"], strict=True
        ):
            require(
                single["rotation"] == media["rotation"] == mix["rotation"]
                and single["order"] == media["order"] == mix["order"],
                "unpaired_positions",
            )
            key = label["split"], label["category"], label["order"]
            pairs[key].append((single["arms"], media["arms"], mix["arms"]))
    result = []
    for (split, category, order), group in sorted(pairs.items()):
        methods = {}
        for name in probe.ARMS:
            outcomes = [(a[name], b[name], mix[name]) for a, b, mix in group]
            methods[name] = {
                key: dict(
                    new_vs_a=sum(not a[key] and c[key] for a, _, c in outcomes),
                    lost_vs_a=sum(a[key] and not c[key] for a, _, c in outcomes),
                    new_vs_b=sum(not b[key] and c[key] for _, b, c in outcomes),
                    lost_vs_b=sum(b[key] and not c[key] for _, b, c in outcomes),
                    neither_alone=sum(
                        not a[key] and not b[key] and c[key] for a, b, c in outcomes
                    ),
                )
                for key in EVENTS
            }
        result.append(
            dict(
                split=split,
                category=category,
                order=order,
                trials=len(group),
                arms=methods,
            )
        )
    return result


def summarize(rows):
    groups = defaultdict(list)
    detail = defaultdict(list)
    for row in rows:
        label = row["label"]
        groups[label["split"], label["mix"], label["category"]].append(row)
        detail[label["split"], label["mix"], label["tag"], label["order"]].append(row)
    # No rate is computed across overlapping strata or across addressed and
    # non-addressed material. Each media-only group occurs once.
    return dict(
        scenes=len(rows),
        trials=8 * len(rows),
        four_room_replays=8 * len(rows) * len(probe.ARMS),
        room_replays=8 * len(rows) * 4 * len(probe.ARMS),
        strata=[
            dict(
                split=split,
                mix=mix,
                category=category,
                **exposure(data),
                by_origin={
                    lab.ROOMS[(i + (2 if mix == "b" else 0)) % 4]: exposure(data, i)
                    for i in range(4)
                },
            )
            for (split, mix, category), data in sorted(groups.items())
        ],
        by_control=[
            dict(split=split, mix=mix, tag=tag, order=order, **exposure(data))
            for (split, mix, tag, order), data in sorted(detail.items())
        ],
        paired=paired(rows),
        signal={
            key: dict(
                channels=sum(r[key] is not None for row in rows for r in row["levels"]),
                saturated_samples=sum(
                    r[key]["saturated"] for row in rows for r in row["levels"] if r[key]
                ),
                peak_ppm=max(
                    r[key]["peak_ppm"] for row in rows for r in row["levels"] if r[key]
                ),
            )
            for key in ("a", "b", "noise", "mixed")
        },
    )

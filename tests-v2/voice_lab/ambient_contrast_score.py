"""PC4-C. Keep all geometry and control exposure, then bound opportunities."""

from collections import Counter

import ambient_contrast_inputs as source
import ambient_contrast_replay as acoustic
import flow_follows
import probe_links as pc3
from experiment import require
from flow_pairs_score import POSITIONS
from name_cover import BANK_MIN
from rearm_proof_inputs import FRAME

STEPS = (
    "cold_primary",
    "cold_probe",
    "continuous_primary",
    "continuous_probe",
    "joint_primary",
    "joint_probe",
    "joint_either",
    "solo_probe_frame",
    "first_aligned",
    "exclusive",
    "strict",
)


def _exclusions(clip, shape, length):
    reasons = [] if shape == "whole" else [shape]
    for k in (
        "leading_speech_cut",
        "continues_segment",
        "ambiguous_source",
        "has_parent",
        "after_snapshot",
        "uncontested_wake",
    ):
        if clip[k]:
            reasons.append(k)
    if clip["clipped_samples"]:
        reasons.append("saturation")
    if clip["samples"] == source.MAX_CLIP * FRAME:
        reasons.append("at_limit")
    if clip["end"] == length:
        reasons.append("wave_end")
    return reasons


def observation(clip, pcm, scores, zones, replay):
    # No transcript, no fabricated command_tail. All spans have a unique
    # match by construction, so reuse the follow-up overlap calculation.
    match = flow_follows.locate(dict(matches=1, **clip), zones)
    if clip["kind"] == 2:
        a, b = clip["start"], clip["end"]
        actual, synthetic = replay(pcm[a:b])
        result = acoustic.contrast(clip, actual, scores, zones)
        first = result["anchors"]["continuous"]["first"]
        # The first crossing is one-based. A simultaneous primary or rate
        # crossing also vetoes the secondary (runtime/lab_probe.rs::step).
        match.update(
            replay=synthetic,
            contrast=result,
            veto_through_probe=None
            if first is None
            else any(
                primary >= acoustic.GATES["primary"] or bank >= BANK_MIN
                for primary, bank in zip(
                    scores["primary"][:first], scores["bank"][:first], strict=True
                )
            ),
            excluded=_exclusions(clip, match["shape"], pcm.size),
        )
    return match


def alerts(observed):
    # A wave-level error is not a location or a measurement of missing PCM.
    flags = [k for k in ("dropped", "no_speech", "incomplete", "guard") if observed[k]]
    if max(observed["late_us"]) >= source.PERIOD:
        flags.append("overrun")
    if sum(c["kind"] == 1 for c in observed["clips"]) != observed["selected"]:
        flags.append("selection_gap")
    if observed["detected"] != sum(
        observed[k] for k in ("selected", "no_speech", "incomplete")
    ):
        flags.append("unlocated")
    if any(c["has_parent"] and c["parent"] is None for c in observed["clips"]):
        flags.append("orphan")
    return flags


def position(index, zone, clips, link, previous, problems):
    pos = POSITIONS[index]
    touches = [c for c in clips if c["overlap"][index]]
    ambient = [c for c in touches if c["kind"] == 2]
    other = len(touches) - len(ambient)
    if not ambient:
        status, reasons = "absent", ["absent"]
    elif len(ambient) > 1:
        status, reasons = "duplicate", ["duplicate"]
    else:
        status, reasons = ambient[0]["shape"], ambient[0]["excluded"]
    category = pc3._category(zone)
    prior = link["positions"][pos]
    comparable = all(v is not None for v in previous.values())
    require(
        category == prior["class"] and comparable == link["comparable"],
        "pc3_position",
    )
    contacts = {
        k: v[pos]["contacts"] if v is not None else None for k, v in previous.items()
    }
    missed = comparable and all(v == 0 for v in contacts.values())
    eligible = not reasons
    unseen = eligible and not other and missed
    result = ambient[0]["contrast"]["positions"][pos] if eligible else {}
    # Scores from excluded clips remain in their own records, never here.
    metrics = {k: eligible and result[k] for k in STEPS}
    cold = metrics["cold_primary"] or metrics["cold_probe"]
    continuous = metrics["continuous_primary"] or metrics["continuous_probe"]
    metrics.update(
        eligible=eligible,
        pc3_uncontacted=missed,
        additional_possible=unseen,
        cold=cold,
        continuous=continuous,
        cold_only=cold and not continuous,
        continuous_only=continuous and not cold,
        cold_new=unseen and cold,
        joint_new=unseen and metrics["joint_either"],
        strict_new=unseen and metrics["strict"],
        strict_new_clean=unseen and metrics["strict"] and not problems,
        strict_new_no_veto=unseen
        and metrics["strict"]
        and not problems
        and ambient[0]["veto_through_probe"] is False,
        pc3_touched=prior["touched"],
        pc3_strict=prior["strict_gain"],
        pc3_linked=prior["linked"],
        cold_with_pc3_touch=cold and prior["touched"],
        cold_with_pc3_strict=cold and prior["strict_gain"],
        cold_with_pc3_link=cold and prior["linked"],
    )
    return dict(
        category=category,
        status=status,
        contacts=len(ambient),
        nonambient_contacts=other,
        missing_start=any(c["start"] > zone["onset"] for c in ambient),
        missing_end=any(c["end"] < zone["end"] for c in ambient),
        post_snapshot=any(c["after_snapshot"] for c in ambient),
        excluded=reasons,
        prior=prior,
        pc3_contacts=contacts,
        metrics=metrics,
    )


def wave(index, inputs, pcm, replay):
    link = inputs.pc3_rows[index]
    key = link["id"]
    observed = inputs.observations[key]
    labels = inputs.labels[key]
    zones = labels["zones"]
    previous = {}
    for arm in ("current", "subordinate"):
        log = inputs.sides[arm]["follow_report"]["cases"][index]
        require(log["id"] == key, "follow_order")
        earlier = flow_follows.evaluate(inputs.streams[arm][key], log, labels)
        previous[arm] = earlier["with_followups"]
    require(inputs.records[index]["signal"]["id"] == key, "signal_order")
    scores = acoustic.continuous(inputs.records[index]["scores"])
    clips = [observation(c, pcm, scores, zones, replay) for c in observed["clips"]]
    problems = alerts(observed)
    return dict(
        id=key,
        batch=index * source.BATCHES // source.bank.TOTAL,
        pair=labels["pair"],
        gap=labels["gap_frames"],
        sha256=labels["sha256"],
        counts={k: observed[k] for k in source.COUNTS},
        wall_us=observed["wall_us"],
        max_late_us=max(observed["late_us"]),
        late_frames=sum(v >= source.PERIOD for v in observed["late_us"]),
        alerts=problems,
        clips=clips,
        positions={
            pos: position(i, z, clips, link, previous, problems)
            for i, (pos, z) in enumerate(zip(POSITIONS, zones, strict=True))
        },
    )


def _positions(rows):
    totals = {}
    for category in ("all", "request", *pc3.CLASSES):
        group = [
            r
            for r in rows
            if category in ("all", r["category"])
            or category == "request"
            and r["category"] != "control"
        ]
        totals[category] = dict(
            n=len(group),
            geometry=dict(Counter(r["status"] for r in group)),
            excluded=dict(Counter(k for r in group for k in r["excluded"])),
            missing_start=sum(r["missing_start"] for r in group),
            missing_end=sum(r["missing_end"] for r in group),
            post_snapshot=sum(r["post_snapshot"] for r in group),
            pc3_unknown=sum(None in r["pc3_contacts"].values() for r in group),
            contacts=sum(r["contacts"] for r in group),
            positions_with_ambient=sum(bool(r["contacts"]) for r in group),
            nonambient_contacts=sum(r["nonambient_contacts"] for r in group),
            **{k: sum(r["metrics"][k] for r in group) for k in rows[0]["metrics"]},
        )
    return totals


def _bins(values):
    hist = Counter()
    for v in values:
        hist.update(v)
    return dict(hist)


def _heads(clips, name):
    heads = [c["contrast"]["heads"][name] for c in clips]
    pads = [c["replay"][name] for c in clips]
    return dict(
        lead_crossings=sum(p["lead_crossings"] for p in pads),
        tail_crossings=sum(p["tail_crossings"] for p in pads),
        tail_only_clips=sum(p["tail_only"] for p in pads),
        peak_in_tail_clips=sum(p["peak_in_tail"] for p in pads),
        paired={
            key: _bins(h["paired"][key] for h in heads)
            for key in ("all_real", "clip_start", "after_pc3_warmup")
        },
        crossings={
            arm: dict(
                clips=sum(bool(h[arm]["n"]) for h in heads),
                frames=sum(h[arm]["n"] for h in heads),
                wave_warm=sum(h[arm]["wave_warm"] for h in heads),
                clip_start=sum(h[arm]["clip_start"] for h in heads),
                by_contact=_bins(
                    p["bands"][arm][name]
                    for c in clips
                    for p in c["contrast"]["positions"].values()
                ),
            )
            for arm in ("cold", "continuous")
        },
    )


def summarize(rows):
    require(rows, "population")
    all_clips = [c for r in rows for c in r["clips"]]
    ambient = [c for c in all_clips if c["kind"] == 2]
    flat = [p for r in rows for p in r["positions"].values()]
    total = _positions(flat)
    require(
        len(rows) == len({r["id"] for r in rows}) == 360
        and total["request"]["n"] == 480
        and total["off_here"]["n"] == 30
        and total["control"]["n"] == 240
        and all(sum(r["gap"] == gap for r in rows) == 72 for gap in source.bank.GAPS),
        "population",
    )
    return dict(
        waves=len(rows),
        deliveries=len(all_clips),
        ambient=len(ambient),
        counts=_bins(r["counts"] for r in rows),
        alerts=dict(Counter(k for r in rows for k in r["alerts"])),
        waves_with_ambient=sum(any(c["kind"] == 2 for c in r["clips"]) for r in rows),
        drained=sum(c["after_snapshot"] for c in ambient),
        clip_exclusions=dict(Counter(k for c in ambient for k in c["excluded"])),
        heads={name: _heads(ambient, name) for name in acoustic.GATES},
        positions=total,
        by_position={
            pos: _positions([r["positions"][pos] for r in rows]) for pos in POSITIONS
        },
        by_gap={
            str(g): _positions(
                [p for r in rows if r["gap"] == g for p in r["positions"].values()]
            )
            for g in source.bank.GAPS
        },
    )

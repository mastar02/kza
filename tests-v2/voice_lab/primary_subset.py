"""PR1-C. Project authenticated desktop outcomes onto an exact primary-only subset."""

from __future__ import annotations

import boundary_trace as trace
import endpoint_report as endpoint
import measure
import pair_safety_inputs as inputs
from experiment import require
from rebind_reads import same
from sherpa_score import _grid

EXTRA = ("detected", "first_name", "first_admitted")


def _bind(manifest, single, cur, reads, receipts):
    require(
        manifest and all(type(t) is dict for t in (manifest, single, cur)),
        "pr1_inputs",
    )
    split = next(iter(manifest.values()))["split"]
    require(
        split in ("tune", "guard", "holdout")
        and list(manifest) == [k for k, _ in _grid(split)]
        and list(single) == list(cur) == list(manifest)
        and all(c["id"] == k and c["split"] == split for k, c in manifest.items()),
        "pr1_grid",
    )
    slots = [(k, i) for k, e in cur.items() for i in range(len(e["clips"]))]
    inputs._order(reads, slots)
    inputs._order(receipts, slots)
    for k, event in single.items():
        old = cur[k]
        clips = event["clips"]
        require(
            event["secondary"] == 0
            and all(t[1] == 0 for t in event["trace"])
            and all(
                c["kind"] == 1 and c["shadow"] == "" and c["shadow_ms"] == 0
                for c in clips
            ),
            "pr1_secondary",
        )
        require(
            len(event["trace"]) == len(old["trace"])
            and all(
                trace._number_equal(a[0], b[0])
                for a, b in zip(event["trace"], old["trace"], strict=True)
            ),
            "pr1_primary",
        )
        # Not even a single extra, dropped or rearranged sibling is allowed.
        require(not clips or same(clips, old["clips"]), "pr1_not_subset")
        # The first primary crossing in an idle room must also open cur
        # unless cur already opened. Reject even a disputed final snapshot.
        require(event["detected"] == 0 or old["detected"] > 0, "pr1_detected")
        require(
            all(receipts[k, i]["multi_rate_gate"] is None for i in range(len(clips))),
            "pr1_gate",
        )
        require(
            event["detected"]
            <= sum(t[0] >= event["threshold"] for t in event["trace"]),
            "pr1_crossing",
        )
    for table in (cur, single):
        rows = []
        for e in table.values():
            require(same(e.get("settle_ms", 0), 0), "pr1_settle")
            rows.append({k: v for k, v in e.items() if k != "settle_ms"})
        trace._capture(rows, manifest)
    return split


def _outcomes(manifest, events, reads, receipts, profile):
    result = measure.score(manifest, events, reads, receipts, profile=profile)
    flags = {}
    for k, case in manifest.items():
        clips = events[k]["clips"]
        rows = [receipts[k, i] for i in range(len(clips))]
        status = endpoint._wave(case, clips, rows, result, reserve=False)
        mask = flags[k] = set(status["flags"])
        if events[k]["detected"]:
            mask.add("detected")
        if rows and rows[0]["admitted"]:
            mask.add("first_admitted")
        if rows and measure.words(reads[k, 0]["reads"][0]["text"])[:1] == ["nexa"]:
            mask.add("first_name")
    return dict(
        publications=len(reads),
        double_publications=result["double_publications"],
        phases=result["phases"],
        asr={k: v for k, v in result["asr"].items() if not k.endswith("_ms")},
    ), flags


def summarize(manifest, single, cur, reads, receipts, *, profile):
    """One sealed bank and mock profile. Direction of all changes is cur → single."""
    require(
        type(profile) is tuple and len(profile) == 2 and profile[0] == 4, "pr1_profile"
    )
    split = _bind(manifest, single, cur, reads, receipts)
    # The caller authenticates the file digests and binds ASR and receipts to cur.
    # Check the original load before filtering, including every omitted receipt.
    measure.mock_load(receipts, profile, require_peak=True)
    base, old = _outcomes(manifest, cur, reads, receipts, profile)
    kept = [(k, i) for k, e in single.items() for i in range(len(e["clips"]))]
    # A high-water mark belongs to the full dispatch, not the retained rows.
    projected = {
        slot: {k: v for k, v in receipts[slot].items() if k != "max_in_flight"}
        for slot in kept
    }
    candidate, new = _outcomes(
        manifest, single, {s: reads[s] for s in kept}, projected, profile
    )
    changes = {}
    for group, keys, fields in endpoint._cohorts(manifest, reserve=False):
        base[group] = dict(n=len(keys))
        candidate[group] = dict(n=len(keys))
        changes[group] = {}
        for field in fields + EXTRA:
            before = {k for k in keys if field in old[k]}
            after = {k for k in keys if field in new[k]}
            base[group][field] = len(before)
            candidate[group][field] = len(after)
            changes[group][field] = dict(
                both=len(before & after),
                neither=len(keys) - len(before | after),
                gained=len(after - before),
                lost=len(before - after),
            )
    return dict(
        schema="nexa-primary-subset-v1",
        split=split,
        projection=True,
        cur=base,
        single=candidate,
        changes=changes,
    )

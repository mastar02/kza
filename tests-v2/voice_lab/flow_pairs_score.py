"""Pure scoring of published clips against two known synthetic sample intervals."""

from collections import Counter

from bridge_proof import signature
from bridge_proof_inputs import COUNTERS

POSITIONS = ("first", "second")
FLAGS = ("cut", "unknown", "continued", "unverified", "contested")
SHAPES = ("whole", "partial", "mixed", "outside")


def locate(clip, zones):
    """Half-open intervals. Even one sample touching both is a mix."""
    start, end = clip["start"], clip["end"]
    overlap = [max(0, min(end, z["end"]) - max(start, z["onset"])) for z in zones]
    if all(overlap):
        shape = "mixed"
    elif any(overlap):
        i = 0 if overlap[0] else 1
        shape = (
            "whole" if overlap[i] == zones[i]["end"] - zones[i]["onset"] else "partial"
        )
    else:
        shape = "outside"
    return dict(
        signature=signature(clip),
        start=start,
        end=end,
        kind=clip["kind"],
        shape=shape,
        overlap=overlap,
        cut=clip["leading_speech_cut"],
        unknown=clip["command_tail"] == "unknown",
        continued=clip["command_tail"] == "continued",
        unverified=clip["kind"] == 5 and not clip["shadow"].strip(),
        contested=not clip["solo"],
    )


def position(clips, index, zone):
    touching = [c for c in clips if c["overlap"][index]]
    if not touching:
        status = "absent"
    elif len(touching) > 1:
        status = "duplicate"
    else:
        status = touching[0]["shape"]
    return dict(
        request=zone["request"],
        contacts=len(touching),
        status=status,
        whole=status == "whole",
        unflagged_whole=status == "whole" and not any(touching[0][f] for f in FLAGS),
        exposed=not zone["request"] and bool(touching),
    )


def score(event, zones):
    clips = [locate(c, zones) for c in event["clips"]]
    counts = {k: event[k] for k in COUNTERS}
    # A provisional can be dropped *before* selection. selected <= published
    # + dropped alone does not prove that the verifier drained its queue.
    selected_gap = counts["selected"] - len(clips)
    unexplained = counts["detected"] - sum(
        counts[k] for k in ("selected", "no_speech", "incomplete")
    )
    return dict(
        counts=counts,
        clips=clips,
        positions={k: position(clips, i, zones[i]) for i, k in enumerate(POSITIONS)},
        unresolved_selection=bool(selected_gap),
        unlocated_outcome=bool(
            selected_gap
            or unexplained
            or any(counts[k] for k in ("no_speech", "incomplete", "dropped"))
        ),
    )


def contrast(reference, target, *, same_wave):
    """Movement by position is meaningful across gaps, clip identity is not."""
    result = {
        "new_mixed": max(
            0,
            sum(c["shape"] == "mixed" for c in target["clips"])
            - sum(c["shape"] == "mixed" for c in reference["clips"]),
        )
    }
    for key in POSITIONS:
        before, now = (s["positions"][key] for s in (reference, target))
        result[key] = dict(
            lost=before["request"] and before["whole"] and not now["whole"],
            gained=before["request"] and not before["whole"] and now["whole"],
            new_exposure=now["exposed"] and not before["exposed"],
            new_duplicate=now["contacts"] > 1 and now["contacts"] > before["contacts"],
        )
    if same_wave:
        old = [c["signature"] for c in reference["clips"]]
        new = [c["signature"] for c in target["clips"]]
        # A candidate may publish before, between or after habitual clips.
        # Preserve multiplicity and order, even in a two-command stream.
        remaining = iter(new)
        ordered = all(key in remaining for key in old)
        counts = Counter(old)
        added = []
        for c in target["clips"]:
            if counts[c["signature"]]:
                counts[c["signature"]] -= 1
            else:
                added.append(c)
        result.update(
            changed_ordinary=not ordered,
            missing_ordinary=counts.total(),
            unmatched=len(added),
            unmatched_flagged=sum(
                c["kind"] != 5 or any(c[f] for f in FLAGS) for c in added
            ),
        )
    return result

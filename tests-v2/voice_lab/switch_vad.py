"""FJ636. Publication geometry on one verified, synthetic IN614 journey.

All intervals are half-open samples of the trimmed direct source. A recipe
with an inserted pause marks its suffix separately. Its prefix measures the
name only when that entire piece is Nexa. Continuous phrases, quotations and
confusable names provide no isolated name boundary. These are temporal
supports, not word alignments, audibility, VAD scores or permission to act.

Unprefixed metrics use all publications. ambient_ uses only kind 2, including
on mixed rows. Only unique FJ1 matches prove coverage. Missing, off-grid or
ambiguous matches are counted without assigning positions. Loss and split-only
claims require at least one publication and all matches unique in that group.
"""

from pathlib import Path

import journey_crops as crops
import journey_signal
import switch_challenge_bank as bank
import switch_effects
import switch_signal
from experiment import Invalid, require


def _coverage(intervals, localized, span):
    """Count samples once even for duplicated, overlapping or reordered clips."""
    left, right = span or (0, 0)
    cursor = left
    covered = 0
    single = onset = end = False
    for lo, hi in intervals:
        if hi <= left or lo >= right:
            continue
        single |= lo <= left and right <= hi
        onset |= lo <= left
        end |= right <= hi
        covered += max(0, min(hi, right) - max(lo, cursor))
        cursor = max(cursor, hi)
    union = span is not None and covered == right - left
    return dict(
        samples=right - left,
        covered_samples=covered,
        single_full=single,
        union_full=union,
        split_full=localized and union and not single,
        onset_covered=onset,
        end_covered=end,
        onset_lost=span is not None and localized and not onset,
        end_lost=span is not None and localized and not end,
    )


def _group(cuts, spans):
    unique = sorted((x["begin"], x["end"]) for x in cuts if x["status"] == "unique")
    localized = bool(cuts) and len(unique) == len(cuts)
    out = dict(
        unique_n=len(unique),
        ambiguous_n=sum(x["status"] == "ambiguous" for x in cuts),
        absent_n=sum(x["status"] == "absent" for x in cuts),
        unaligned_n=sum(x["status"] == "unaligned" for x in cuts),
        localized=localized,
    )
    for prefix, span in spans.items():
        result = _coverage(unique, localized, span)
        out.update({prefix + k: v for k, v in result.items()})
    # A gap only in the scheduled silence need not lose either spoken piece.
    out["parts_full"] = out["name_union_full"] and out["body_union_full"]
    return out


def assess(root: Path, case: dict, row: dict) -> dict:
    """Return closed counters. The caller authenticates the acquisition first."""
    try:
        _, view = switch_effects._bind(case, row)
        events = view["events"]
        require(type(events) is list, "fj636_events")
        tracks = switch_signal._tracks(root, case)
        # _tracks authenticates this exact manifest row. Reuse the recipe's
        # mark checks without regenerating a bank or asserting cross-row spans.
        fields = {*bank.ba.COLS, *bank.MARKS, "sha256"}
        bank._check_row({k: v for k, v in case.items() if k not in fields}, case, {})
        pub = crops._intervals(case, view, tracks)
        kinds = {i: events[i]["body"]["kind"] for i in pub}
        require(
            all(type(k) is int and k in range(1, 6) for k in kinds.values()),
            "fj636_kind",
        )
        ambient = [x for i, x in pub.items() if kinds[i] == 2]
        left, right = case["onset"], case["end"]
        split = case["body_onset"] is not None
        name = split and case["named"]
        spans = {
            "": (left, right),
            "name_": (left, case["prefix_end"]) if name else None,
            "body_": (case["body_onset"], right) if split else None,
        }
        return dict(
            publication_n=len(pub),
            ambient_n=len(ambient),
            follow_up_n=sum(k == 3 for k in kinds.values()),
            command_n=sum(k in journey_signal.COMMANDS for k in kinds.values()),
            no_publication=not pub,
            ambient_only=bool(pub) and len(ambient) == len(pub),
            mixed=0 < len(ambient) < len(pub),
            other_only=bool(pub) and not ambient,
            named=case["named"],
            name_marked=name,
            body_marked=split,
            **_group(pub.values(), spans),
            **{"ambient_" + k: v for k, v in _group(ambient, spans).items()},
        )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        RuntimeError,
        OverflowError,
    ):
        raise Invalid("fj636_input") from None

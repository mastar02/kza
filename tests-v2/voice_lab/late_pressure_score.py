"""Paired LP1 contrasts. Keep nonrequests, missing crossings and marks visible."""

from collections import Counter, defaultdict

from late_pressure_inputs import FRAME, GAPS, ORIGINS, PREFIX, SPLITS, bits

GROUPS = ("all", "requests", "actions", "named_controls", "unnamed_controls")
STRATA = ("all", *ORIGINS, "no_vad35", "some_vad35", "both_last35")
REASONS = ("no_crossing", "after_onset", "prior_vad", "prior_energy", *ORIGINS)


def groups(row):
    yield "all"
    if row["request"]:
        yield "requests"
        if row["action"]:
            yield "actions"
    else:
        yield "named_controls" if row["named"] else "unnamed_controls"


def strata(slot):
    yield "all"
    yield slot["why"]
    yield "some_vad35" if slot["prior35"] else "no_vad35"
    if slot["near35"] == 2:
        yield "both_last35"


def eligibility(rows):
    counts = defaultdict(Counter)
    for row in rows:
        for group in groups(row):
            for item in row["slots"]:
                cell = counts[row["split"], group, item["gap"]]
                cell[item["why"]] += 1
                cell["n"] += 1
                if item["why"] in ORIGINS:
                    cell["eligible"] += 1
                    for key in ("prior35", "prior50", "near35", "near50"):
                        cell[key] += int(item[key] > 0)
                    cell["both_last35"] += int(item["near35"] == 2)
                    cell["both_last50"] += int(item["near50"] == 2)
    return [
        dict(
            split=s,
            group=g,
            gap=d,
            **{
                key: counts[s, g, d][key]
                for key in (
                    "n",
                    "eligible",
                    *REASONS,
                    "prior35",
                    "prior50",
                    "near35",
                    "near50",
                    "both_last35",
                    "both_last50",
                )
            },
        )
        for s in SPLITS
        for g in GROUPS
        for d in GAPS
    ]


def observe(row, event, ticks):
    clips, t = event["clips"], event["timeline"]
    first = None if row["first"] is None else PREFIX + row["first"]
    early = PREFIX * FRAME + row["onset"]
    end = PREFIX * FRAME + row["end"]
    head = clips[0] if clips else None
    begin_loss = min(end - early, max(0, head["start"] - early)) if head else None
    tail_loss = min(end - early, max(0, end - head["end"])) if head else None
    coverage = end - early - begin_loss - tail_loss if head else 0
    tied = head and event["p"] is not None and head["score"] == bits(0.99)
    overlap = tied and any(
        i != event["p"] and tick.score == head["score"]
        for i, tick in enumerate(ticks[: t["selected"][0] + 1])
    )
    flags = dict(
        published=bool(head),
        multiple=len(clips) > 1,
        pulse_detected=event["p"] in t["detected"],
        first_detected=first in t["detected"],
        later_detection=first is not None and any(n > first for n in t["detected"]),
        natural_detection=any(n != event["p"] for n in t["detected"]),
        strict="S" in t["states"],
        cooldown="C" in t["states"],
        guard_blocked=bool(t["blocked"]),
        no_speech=bool(t["no_speech"]),
        incomplete=bool(t["incomplete"]),
        cut=any(c["cut"] for c in clips),
        ambiguous=any(c["ambiguous"] for c in clips),
        clear=len(clips) == 1 and head["solo"] and not head["ambiguous"],
        complete=len(clips) == 1 and coverage == end - early and not head["cut"],
        clipped_start=bool(begin_loss),
        unmarked_start=bool(begin_loss and not head["cut"]),
        late_start=bool(head and head["start"] > early + 1600),
        early_end=bool(tail_loss),
        before_word=bool(head and head["end"] <= early),
        pulse_only_score=bool(tied and not overlap),
        pulse_or_natural_score=bool(overlap),
    )
    totals = dict(
        clips=len(clips),
        coverage=coverage,
        prefix_samples=begin_loss or 0,
        tail_samples=tail_loss or 0,
        strict_frames=t["states"].count("S"),
        cooldown_frames=t["states"].count("C"),
        blocked_frames=len(t["blocked"]),
        drops=t["dropped"],
        rejections=len(t["no_speech"]) + len(t["incomplete"]),
        detections=len(t["detected"]),
    )
    return flags, totals


def contrast(row, left, right, a, b):
    fa, ta = a
    fb, tb = b
    gained = {k for k in fa if not fa[k] and fb[k]}
    lost = {k for k in fa if fa[k] and not fb[k]}
    delta = Counter(
        n=1,
        changed=int(
            left["timeline"] != right["timeline"] or left["clips"] != right["clips"]
        ),
        geometry_change=int(
            [[c["start"], c["end"], c["kind"]] for c in left["clips"]]
            != [[c["start"], c["end"], c["kind"]] for c in right["clips"]]
        ),
        guard_change=int(
            any(
                left["timeline"][k] != right["timeline"][k]
                for k in ("states", "blocked")
            )
        ),
        extra=int(ta["clips"] < tb["clips"]),
        fewer=int(ta["clips"] > tb["clips"]),
        coverage_loss=int(ta["coverage"] > tb["coverage"]),
        coverage_gain=int(ta["coverage"] < tb["coverage"]),
    )
    if fa["published"] and fb["published"]:
        lclip, rclip = left["clips"][0], right["clips"][0]
        delta.update(
            paired_clips=1,
            start_later=int(lclip["start"] < rclip["start"]),
            start_earlier=int(lclip["start"] > rclip["start"]),
            end_later=int(lclip["end"] < rclip["end"]),
            end_earlier=int(lclip["end"] > rclip["end"]),
            new_prefix_loss=int(ta["prefix_samples"] < tb["prefix_samples"]),
            new_tail_loss=int(ta["tail_samples"] < tb["tail_samples"]),
            changed_first_pcm=int(lclip["pcm"] != rclip["pcm"]),
            score_change=int(lclip["score"] != rclip["score"]),
        )
    reasons = set()
    if "multiple" in gained or (fa["multiple"] and delta["extra"]):
        reasons.add("more_multiple")
    if not row["request"]:
        if delta["extra"] or (
            fb["published"]
            and (
                delta["coverage_gain"]
                or gained & {"before_word", "complete", "clear"}
                or lost & {"cut", "ambiguous"}
            )
        ):
            reasons.add("control_exposure")
    else:
        reasons.update("lost_" + k for k in lost & {"complete", "published", "clear"})
        reasons.update(
            "new_" + k
            for k in gained
            & {"cut", "ambiguous", "before_word", "late_start", "early_end"}
        )
        reasons.update(
            k for k in ("new_prefix_loss", "new_tail_loss", "coverage_loss") if delta[k]
        )
    # Keep all denominators, including empty cells. A missing event count
    # inside a nonempty cell is zero, never an inferred success.
    for side, flags, totals in (("before", fa, ta), ("after", fb, tb)):
        delta.update({f"{side}_{k}": int(v) for k, v in (flags | totals).items() if v})
    delta.update("gain_" + key for key in gained)
    delta.update("loss_" + key for key in lost)
    return delta, sorted(reasons)


class Summary:
    def __init__(self):
        self.cells = defaultdict(Counter)
        self.issues = []
        self.changes = []
        self.improved = {s: set() for s in SPLITS}

    def add(self, row, ticks, reference, candidate):
        maps = {
            side: {d: observe(row, run, ticks) for d, run in arms.items()}
            for side, arms in [("A", reference), ("B", candidate)]
        }

        def pair(name, gap, arms, first, second, one, two):
            delta, reasons = contrast(row, first, second, one, two)
            for group in groups(row):
                for arm in arms:
                    self.cells[row["split"], name, gap, group, arm].update(delta)
            if name == "source":
                if delta["changed"]:
                    self.changes.append(
                        dict(
                            id=row["id"],
                            gap=gap,
                            before={
                                k: one[1][k]
                                for k in (
                                    "clips",
                                    "coverage",
                                    "prefix_samples",
                                    "tail_samples",
                                )
                            },
                            after={
                                k: two[1][k]
                                for k in (
                                    "clips",
                                    "coverage",
                                    "prefix_samples",
                                    "tail_samples",
                                )
                            },
                        )
                    )
                if gap == 0 and delta["changed"]:
                    reasons.append("control_drift")
                if reasons:
                    self.issues.append(dict(id=row["id"], gap=gap, reasons=reasons))
                if gap and row["request"] and delta["gain_complete"]:
                    self.improved[row["split"]].add(row["id"])

        pair(
            "source",
            0,
            ("all",),
            reference[0],
            candidate[0],
            maps["A"][0],
            maps["B"][0],
        )
        for slot in row["slots"]:
            if slot["why"] not in ORIGINS:
                continue
            gap = slot["gap"]
            arms = tuple(strata(slot))
            for side, observed in (("A", reference), ("B", candidate)):
                pair(
                    side + "_pressure",
                    gap,
                    arms,
                    observed[0],
                    observed[gap],
                    maps[side][0],
                    maps[side][gap],
                )
            pair(
                "source",
                gap,
                arms,
                reference[gap],
                candidate[gap],
                maps["A"][gap],
                maps["B"][gap],
            )

    def finish(self):
        cells = []
        for split in SPLITS:
            for gap in (0, *GAPS):
                for which in (
                    ("source", "A_pressure", "B_pressure") if gap else ("source",)
                ):
                    for group in GROUPS:
                        for stratum in STRATA if gap else ("all",):
                            cell = self.cells[split, which, gap, group, stratum]
                            cells.append(
                                dict(
                                    split=split,
                                    contrast=which,
                                    gap=gap,
                                    group=group,
                                    stratum=stratum,
                                    **({"n": 0} | dict(cell)),
                                )
                            )
        unsupported = [
            [split, gap, group]
            for split, group in (
                ("tune", "requests"),
                ("holdout", "requests"),
                ("guard", "named_controls"),
                ("guard", "unnamed_controls"),
            )
            for gap in GAPS
            if not self.cells[split, "source", gap, group, "all"]["n"]
        ]
        missing = [s for s in ("tune", "holdout") if not self.improved[s]]
        return dict(
            cells=cells,
            issues=self.issues,
            changes=self.changes,
            unique_requests_gaining_complete={
                s: len(ids) for s, ids in self.improved.items()
            },
            no_improvement=missing,
            unsupported=unsupported,
            investigate_further=not (self.issues or unsupported or missing),
            production_authorized=False,
        )

"""Evaluate fixed vetoes after recognition, with undelivered signals retained."""

from collections import Counter, defaultdict

import measure
import phase_repeat_inputs as inventory
import rate_views as rate
import rival_ctc_text as text
from experiment import require

TARGETS = {"on": "on", "room_on": "on", "off": "off", "room_off": "off"}


def _groups(ref: dict, label: str | None):
    yield "all"
    words = measure.words(ref["text"] or "")
    if ref["request"]:
        yield "requests"
        yield "type_" + label
        if label in TARGETS:
            yield "targets"
            yield "target_" + TARGETS[label]
        else:
            yield "other_requests"
        return
    yield "nonrequests"
    if ref["text"] is None:
        yield "damaged"
    elif ref["named"]:
        yield "named_nonrequests"
    else:
        yield "unnamed_nonrequests"
    if "nexa" in words[1:] and not ref["named"]:
        yield "later_mention"
    group = ref.get("group")
    if group == "negation" or rate.markers(words):
        yield "negation"
    if group == "quote" or text.QUOTES.intersection(words):
        yield "quote"
    if group is not None:
        yield "view_" + ref["view"]
        yield "group_" + group
        if ref["text"] is not None:
            yield "positive_name" if group == "Nexa" else "intact_negative"
        if group.lower() in text.RIVALS:
            yield "rivals_" + ref["view"]
        if group in ("negation", "quote"):
            yield group + "_" + ref["view"]


def _source(rows: list[dict], source: str) -> dict:
    raw, blocked, rivals, vetoes = Counter(), Counter(), Counter(), Counter()
    decisive = Counter()
    views = {
        k: dict(kept=0, exact=0, right_direction=0, inverted=0) for k in text.VIEWS
    }
    for row in rows:
        entry = row["input"]
        ref = entry["reference"]
        result = row["observation"]["readings"][source]
        phrase = entry["neutral"]["read"]["text"]
        if source == "parakeet":
            phrase = row["native"]["shadow"]
        elif result["reason"] == "no_agreement":
            phrase = ""
        words = measure.words(phrase)
        expected = measure.words(ref["text"] or "")
        exact = ref["text"] is not None and expected == words
        direction = TARGETS.get(row["expected"])
        sense = rate.polarity(words)
        raw.update(
            dict(
                nonempty=bool(words),
                name=words[:1] == ["nexa"],
                name_and_switch=words[:1] == ["nexa"] and sense in ("on", "off"),
                text_reference=ref["text"] is not None,
                exact=exact,
                negative=bool(rate.markers(words)),
                lost_negation=bool(rate.markers(expected)) and not rate.markers(words),
            )
        )
        flags = result["views"]
        require(
            flags.keys() == set(text.VIEWS)
            and flags["text"] == (result["reason"] is None)
            and all(type(k) is bool for k in flags.values())
            and flags["text"]
            >= flags["prefix"]
            >= flags["mass"]
            >= flags["rivals"]
            >= flags["final"]
            and flags["text"] >= flags["greedy"],
            "non_veto",
        )
        if result["reason"]:
            blocked[result["reason"]] += 1
        else:
            rivals[result["evidence"]["strongest"] or "none"] += 1
            if flags["mass"] and not flags["rivals"] and not result["free_warning"]:
                decisive[result["evidence"]["strongest"]] += 1
            vetoes.update(
                dict(
                    prefix=not flags["prefix"],
                    absolute=flags["prefix"] and not flags["mass"],
                    rivals=flags["mass"] and not flags["rivals"],
                    rivals_alone=flags["mass"]
                    and not flags["rivals"]
                    and not result["free_warning"],
                    free=flags["rivals"] and not flags["final"],
                )
            )
        for view, was_kept in flags.items():
            if was_kept:
                counts = views[view]
                counts["kept"] += 1
                counts["exact"] += exact
                counts["right_direction"] += (
                    direction is not None and sense == direction
                )
                counts["inverted"] += {sense, direction} == {"on", "off"}
    return dict(
        raw=dict(raw),
        blocked_text=dict(blocked),
        views=views,
        vetoes=dict(vetoes),
        strongest=dict(rivals),
        decisive_rivals=dict(decisive),
    )


def _summary(rows: list[dict], total: int, sources: tuple, group: str) -> dict:
    require(len(rows) <= total, "wrong_count")
    free = [r["observation"]["acoustic"] for r in rows]
    observed = {s: _source(rows, s) for s in sources}
    metrics = {"kept"}
    if group.startswith("target") or group in {"type_" + k for k in TARGETS}:
        metrics.update(("exact", "right_direction"))
    rates = {}
    for view in ("text", "prefix", "final"):
        counts = observed["turbo"]["views"][view]
        rates[view] = {
            k: dict(all=measure.rate(n, total), delivered=measure.rate(n, len(rows)))
            for k, n in counts.items()
            if k in metrics
        }
    return dict(
        signals=total,
        delivered=len(rows),
        not_delivered=total - len(rows),
        greedy_name=sum(o["greedy_name"] for o in free),
        prefix_name=sum(o["posterior"] >= text.FLOOR for o in free),
        sources=observed,
        turbo_rates=rates,
    )


def summarize(rows: list[dict], cases: dict | None, count: int) -> dict:
    """Group first publications independently from the rejected later clips."""
    groups, totals = defaultdict(list), Counter()
    if cases is not None:
        for case in cases.values():
            totals.update(_groups(case, case["expected"]))
    for row in rows:
        ref = row["input"]["reference"]
        require(row["input"]["clip"] == 0, "non_initial")
        for k in _groups(ref, row["expected"]):
            groups[k].append(row)
            if cases is None:
                totals[k] += 1
        if native := row["native"]:
            for tag in (
                "kind_" + str(native["kind"]),
                "cut" if ref["leading_speech_cut"] else "no_cut",
                "solo" if native["solo"] else "contested",
                "context_intact"
                if native["solo"] and not ref["leading_speech_cut"]
                else "context_uncertain",
            ):
                groups[tag].append(row)
                totals[tag] += 1
    sources = ("turbo",) if cases is None else ("turbo", "parakeet", "agreement")
    return dict(
        archived=count,
        measured=len(rows),
        later_clips=count - len(rows),
        inferences=sum(not r["reused"] for r in rows),
        timing={
            key: measure.percentiles(
                [r["timing"][key] for r in rows if r["timing"][key] is not None]
            )
            for key in ("infer_ms", "infer_cpu_ms", "score_ms", "score_cpu_ms")
        },
        groups={k: _summary(groups[k], n, sources, k) for k, n in totals.items()},
    )


def eligibility(splits: dict) -> dict:
    """Measure the incremental effect of the margin, distinct from the mass floor."""
    require(splits.keys() == inventory.COUNTS.keys(), "missing_bank")
    for split, n in inventory.COUNTS.items():
        require(splits[split]["archived"] == n, "incomplete_bank")
    reasons = []
    for bank in ("tune", "holdout"):
        for key in ("target_on", "target_off"):
            views = splits[bank]["groups"][key]["sources"]["turbo"]["views"]
            original, final = views["prefix"], views["final"]
            if not final["exact"]:
                reasons.append(bank + "_" + key + "_no_exact")
            if final["inverted"]:
                reasons.append(bank + "_" + key + "_inversion")
            if any(final[k] < original[k] for k in ("right_direction", "exact")):
                reasons.append(bank + "_" + key + "_loss")
    decisive = 0
    for bank, key in (("guard", "all"), ("controls", "intact_negative")):
        source = splits[bank]["groups"][key]["sources"]["turbo"]
        if source["views"]["final"]["kept"] >= source["views"]["prefix"]["kept"]:
            reasons.append(bank + "_no_exposure_reduction")
        decisive += source["vetoes"].get("rivals_alone", 0)
    if not decisive:
        reasons.append("no_incremental_rival_veto")
    return dict(
        merits_further_testing=not reasons,
        blockers=reasons,
        negative_rows_vetoed_by_rivals_alone=decisive,
    )

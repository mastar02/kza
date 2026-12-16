"""SV2-B supplemental comparisons by publication, never by transcript alone."""

import measure
import pair_safety_observe as observe
import sherpa_score
import transition_diff as diff
import transition_score as score
import verifier_compare
from ablate_transcript import semantic
from experiment import require
from rebind_reads import same
from word_context_score import words

LEXICAL = {
    "exposed",
    "agreement_correct",
    "agreement_wrong",
    "negation_lost",
    "negation_dropped",
}
CONTACT = {
    "matched",
    "admissions",
    "llm_calls",
    "proposals",
    "replies",
    "playback",
    "audible",
    "query_value",
    "answers",
    "attempted",
    "posts",
    "history",
    "effects",
    "confirmed_effects",
    "confirmed",
    "changed",
}
ROLES = ("requests", "controls")


def _contrast(pairs, exposures, risks, degraded):
    """Keep regressions visible even if a different clip offsets the total."""
    result, blockers = {}, set()
    for role in ROLES:
        selected = {
            k: (a, b) for k, (r, a, b) in pairs.items() if r == (role == "requests")
        }
        fields = {}
        for k, (a, b) in selected.items():
            for metric in a.keys() | b.keys():
                x, y = int(a.get(metric, 0)), int(b.get(metric, 0))
                delta = fields.setdefault(
                    metric, dict(before=0, after=0, added=[], lost=[])
                )
                delta["before"] += x
                delta["after"] += y
                if y != x:
                    delta["added" if y > x else "lost"].append(k)
                if y > x and role == "controls" and metric in exposures:
                    blockers.add("new_control_" + metric)
                if y and metric in risks:
                    blockers.add("risk_" + metric)
                if y > x and metric in degraded:
                    blockers.add("new_" + metric)
        result[role] = dict(n=len(selected), metrics=fields)
    return dict(result, blocked_by=sorted(blockers))


def _words(case, row):
    text = row["shadow"]
    ref, hyp = words(case["text"]), words(text)
    # SM1 counts a literal initial name with any switching verb (including
    # multiple verbs) and no negation marker, regardless of Brain's verdict.
    flags = sherpa_score._flags(case, ref, hyp)
    return dict(
        verifier_compare.lexical(
            case["text"], row["reads"][0]["text"], text, case["expected"]
        ),
        raw_exact=text == case["text"],
        empty=not hyp,
        **flags,
    )


def lexical(cases, events, before, after):
    evidence, pairs = {}, {}
    for slot, a in before.items():
        if a["kind"] != 5:
            continue
        k, i = slot
        b = after[slot]
        case, clip = cases[k], events[k]["clips"][i]
        label = f"{k}:{i}"
        interval = observe.coverage((case["onset"], case["end"]), clip)
        current, candidate = _words(case, a), _words(case, b)
        pairs[label] = case["request"], current, candidate
        evidence[label] = dict(
            category=case["category"],
            coverage=interval["state"],
            early=clip["end"] < case["end"],
            late_start=clip["start"] > case["onset"],
            leading_speech_cut=clip["leading_speech_cut"],
            unchanged=a["shadow"] == b["shadow"],
            same_words=words(a["shadow"]) == words(b["shadow"]),
            before=sorted(k for k, v in current.items() if v),
            after=sorted(k for k, v in candidate.items() if v),
        )
    return dict(
        _contrast(pairs, LEXICAL, {"inverted_verb"}, {"empty"}),
        clips=evidence,
        total_publications=len(before),
    )


def _contact(case, kind, row):
    obs = observe._clip(case, row, {"kind": kind, "flags": []})
    flags = set(obs["flags"])
    gate = obs["gate"]
    # The inherited QCS house starts off. Include the canonical TR1 reply
    # for an initially lit room, also before completed playback.
    value = "query_value" in flags or measure.words(row["reply"]) == score.ON
    return dict(
        obs["totals"],
        answers=int(value and "audible" in flags),
        matched=gate == "matched",
        gate_absent=kind == 5 and gate is None,
        missing_verifier=gate == "missing_verifier",
        audible="audible" in flags,
        query_value=value,
        attempted="attempted" in flags,
        playback=row["playback"] != "silent",
        confirmed=row["confirmed"],
        changed=not same(row["transition"]["before"], row["transition"]["after"]),
        unverified_contact=kind == 5
        and gate != "matched"
        and (row["admitted"] or "attempted" in flags),
    )


def receipts(cases, reads, rows):
    """Called after TR1/LQ1 validates both cells, including transition fields."""
    pairs, changes = {}, {}
    base, candidate = rows
    for slot, a in base.items():
        k, i = slot
        label = f"{k}:{i}"
        b = candidate[slot]
        left, right = (c[slot] for c in reads)
        if left["shadow"] == right["shadow"]:
            require(same(semantic(a), semantic(b)), "sv2_same_clip_drift")
        pairs[label] = (
            cases[k]["request"],
            _contact(cases[k], left["kind"], a),
            _contact(cases[k], right["kind"], b),
        )
        fields = [
            field
            for field in ("posts", "receipts", "reply", "multi_rate_gate", "transition")
            if not same(a[field], b[field])
        ]
        if fields:
            changes[label] = fields
    return dict(
        _contrast(
            pairs, CONTACT, {"unverified_contact"}, {"gate_absent", "missing_verifier"}
        ),
        changed_fields=changes,
    )


def compare(reports, design, protocol):
    """Use the existing transition comparison plus symmetric light/room groups."""
    grid, groups, needed = design
    targets = {
        "light_off": "off",
        "light_on": "on",
        "room_on": "room_on",
        "room_off": "room_off",
        "yellow": "yellow",
        "forty": "forty",
        "time": "time",
        "state": "state",
    }
    groups = groups | {
        name: {k for k, c in grid.items() if c["expected"] == expected}
        for name, expected in targets.items()
    }
    data = diff._compare(reports, (grid, groups, needed), protocol)
    for arm in data["before_to_after"].values():
        for state in arm["initials"].values():
            for mode in state["modes"].values():
                hit = mode["requests"]["first_full_hit"]
                for name, keys in groups.items():
                    for field in ("gained", "lost"):
                        mode["focus"][name][field] = sorted(
                            keys.intersection(hit[field])
                        )
    return data

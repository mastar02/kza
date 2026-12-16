"""Paired token diagnostics. No score or candidate text is handed to a recognizer."""

from collections import Counter

import name_controls as controls
import rate_views as rate
from experiment import require
from third_vote_report import SWITCH_VERBS, surface, words
from word_context_inputs import ARMS, PROFILES

RIVALS = {words(name)[0] for name in controls.NAMES[1:]}
STAGES = ("dual_name", "polarity", "surface", "eligible")
STATES = ("neither", "body", "name", "both")


def initial(tokens):
    return tokens[:1] == ("nexa",)


def body(tokens):
    return tokens[1:] if initial(tokens) else tokens


def direction(tokens):
    verbs = [w for w in tokens if w in SWITCH_VERBS]
    return rate.polarity(verbs) if len(verbs) <= 1 else "multiple"


def gate(plain, park, candidate, clip):
    """First unmet lexical requirement. Never receives the expected answer."""
    readings = (plain, park, candidate)
    folded = [words(t) for t in readings]
    if not all(initial(t) for t in folded[:2]):
        return "dual_name"
    directions = {direction(t) for t in folded}
    if directions not in ({"on"}, {"off"}) or any(map(rate.markers, folded)):
        return "polarity"
    shapes = {surface(t) for t in readings}
    if None in shapes or len(shapes) != 1:
        return "surface"
    if clip["solo"] is not True or clip["leading_speech_cut"] is not False:
        return "cut_or_contested"
    return "eligible"


def verb_gap(ref, hyp, index):
    """Exactly the expected verb position was dropped or substituted."""
    return (
        hyp != ref
        and len(hyp) in (len(ref), len(ref) - 1)
        and hyp[:index] == ref[:index]
        and hyp[index + 1 + len(hyp) - len(ref) :] == ref[index + 1 :]
    )


def lexical(ref, hyp, negative, ending):
    """Equality conditional on slot. An unavailable observation is absent."""
    name = initial(hyp)
    address = name == initial(ref)
    exact_body = body(ref) == body(hyp)
    actual = rate.markers(hyp)
    markers = rate.markers(ref)
    flags = dict(
        name=name,
        name_match=address,
        body=exact_body,
        full=ref == hyp,
        markers_changed=markers != actual,
    )
    if initial(ref):
        # Separate an insertion before the whole reference from replacing Nexa.
        foreign = bool(hyp) and not name
        flags["foreign_prefix_only"] = foreign and hyp[1:] == ref
        flags["foreign_instead_of_name"] = foreign and hyp[1:] == ref[1:]
    if markers:
        flags["negation_lost"] = not actual
        if "nexa" in ref and rate.markers(ref[: ref.index("nexa")]):
            flags["name_missing_after_negative"] = "nexa" not in hyp
            flags["negative_before_name_lost"] = "nexa" in hyp and not rate.markers(
                hyp[: hyp.index("nexa")]
            )
    if ref[0] in RIVALS:
        flags.update(
            rival_initial_lost=hyp[:1] != ref[:1],
            name_on_rival=name,
            rival_replaced=name and ref[0] not in hyp,
        )
    if ending:
        prefix = ref[: -len(ending)]
        flags.update(
            ending=hyp[-len(ending) :] == ending,
            prefix=hyp[: len(prefix)] == prefix,
        )
    if negative:
        exposed = name and not actual and direction(hyp) != "none"
        flags.update(
            exposed=exposed,
            exposed_exact=exposed and (hyp[1:] == ending if ending else exact_body),
        )
    expected = direction(ref)
    if expected in ("on", "off"):
        observed = direction(hyp)
        index = next(i for i, token in enumerate(ref) if token in SWITCH_VERBS)
        flags.update(
            same_direction=expected == observed,
            opposite={expected, observed} == {"on", "off"},
            verb_exact=[w for w in hyp if w in SWITCH_VERBS] == [ref[index]],
            verb_only_gap=verb_gap(ref, hyp, index),
            body_verb_only_gap=verb_gap(body(ref), body(hyp), index - initial(ref)),
        )
    return flags


def evaluate(case, ref, clip, texts, ending=None):
    """Only categories and synthetic identities leave this function."""
    rows = {}
    for arm, raw in texts.items():
        flags = lexical(ref, words(raw), case["negative"], ending)
        if "park" in texts:
            outcome = gate(texts["plain"], texts["park"], raw, clip)
            flags["decision"] = outcome
            flags["plain_name_body"] = initial(words(texts["plain"])) and flags["body"]
            stop = 3 if outcome == "cut_or_contested" else STAGES.index(outcome)
            for i, stage in enumerate(STAGES):
                passed = outcome == "eligible" or i < stop
                flags[stage] = passed
                flags[stage + "_body"] = passed and flags["body"]
                if case["negative"]:
                    flags[stage + "_exposed"] = passed and flags["exposed"]
            # Agreement is not correctness. Keep unanimous errors visible.
            for key in (
                "opposite",
                "negation_lost",
                "name_on_rival",
                "rival_replaced",
                "exposed_exact",
            ):
                if key in flags:
                    flags["eligible_" + key] = flags["eligible"] and flags[key]
        rows[arm] = flags
    case["slots"].append(dict(clip, arms=rows))


def h90(split, cases, readings):
    result = {}
    for key, row in cases.items():
        ref = words(row["text"])
        require(ref and (not row["request"] or initial(ref)), "unexpected_request")
        result[key] = dict(
            split=split,
            id=key,
            sha256=row["sha256"],
            slots=[],
            group="request" if row["request"] else "negative",
            negative=not row["request"],
            initial=initial(ref),
            direction=direction(ref),
        )
    for key, clip, texts in readings:
        require(
            tuple(texts) == ARMS and clip["clip"] == len(result[key]["slots"]),
            "invalid_pair",
        )
        evaluate(result[key], words(cases[key]["text"]), clip, texts)
    return list(result.values())


def intact(readings):
    result = []
    for row, texts in readings:
        require(
            row["view"] in ("whole", "pause") and tuple(texts) == PROFILES,
            "unexpected_control",
        )
        group = row["group"]
        if group in controls.NAMES:
            group = "positive" if group == "Nexa" else "rival"
        ref = words(rate.control_labels(row)["text"])
        ending = words(controls.ENDINGS[row["ending"]])
        case = dict(
            split="controls",
            id=row["id"],
            sha256=row["sha256"],
            slots=[],
            view=row["view"],
            group=group,
            negative=group != "positive",
            initial=initial(ref),
            direction=direction(ref),
            ending=row["ending"],
        )
        evaluate(
            case,
            ref,
            dict(clip=0, samples=row["samples"], pcm16_sha256=row["pcm16_sha256"]),
            texts,
            ending,
        )
        result.append(case)
    return result


def paired(values):
    """n is the applicable denominator. Risk flags use added and removed literally."""
    counts = Counter(values)
    return dict(
        n=counts.total(),
        plain=counts[True, True] + counts[True, False],
        arm=counts[True, True] + counts[False, True],
        added=counts[False, True],
        removed=counts[True, False],
    )


def state(flags):
    return STATES[2 * flags["name_match"] + flags["body"]]


def decomposition(pairs):
    matrix = Counter((state(a), state(b)) for a, b in pairs)
    return {
        "name_match_by_body": {
            left: {right: matrix[left, right] for right in STATES} for left in STATES
        },
        "full_only": {
            k: dict(added=matrix[other, "both"], removed=matrix["both", other])
            for k, other in (("name", "body"), ("body", "name"), ("both", "neither"))
        },
    }


def comparison(cases, arm):
    first = [row["slots"][0]["arms"] for row in cases]
    pairs = [(slot["plain"], slot[arm]) for slot in first]
    metrics = sorted({k for a, _ in pairs for k in a if k != "decision"})
    result = dict(
        paired={k: paired((a[k], b[k]) for a, b in pairs if k in a) for k in metrics},
        **decomposition(pairs),
    )
    for exact, gap in (("full", "verb_only_gap"), ("body", "body_verb_only_gap")):
        result[exact + "_verb_alone"] = dict(
            added=sum(a.get(gap, False) and b[exact] for a, b in pairs),
            removed=sum(a[exact] and b.get(gap, False) for a, b in pairs),
        )
    if pairs and "decision" in pairs[0][0]:
        result["first_exclusion_or_eligible"] = dict(
            Counter(b["decision"] for _, b in pairs)
        )
        if "exposed" in pairs[0][0]:
            result["eligible_exposed_vs_plain_exposed"] = paired(
                (a["exposed"], b["eligible_exposed"]) for a, b in pairs
            )
        else:
            result["eligible_body_vs_plain_full"] = paired(
                (a["full"], b["eligible_body"]) for a, b in pairs
            )
    return result


def any_exposure(cases, arms):
    def seen(row, arm, metric):
        return any(slot["arms"][arm][metric] for slot in row["slots"])

    metrics = ["exposed", "exposed_exact"]
    if "park" in arms:
        metrics += [stage + "_exposed" for stage in STAGES]
    return {
        arm: {
            metric: paired(
                (seen(r, "plain", metric), seen(r, arm, metric)) for r in cases
            )
            for metric in metrics
        }
        for arm in arms
    }


def summary(rows, is_controls=False):
    arms = PROFILES if is_controls else ARMS
    group = {"negative": [r for r in rows if r["negative"]]}
    if is_controls:
        for kind in ("positive", "rival", "quote", "negation"):
            group[kind] = [r for r in rows if r["group"] == kind]
        group["negative_switch"] = [r for r in group["negative"] if r["ending"] <= 1]
    else:
        group["request"] = [r for r in rows if not r["negative"]]
        group["request_off"] = [r for r in group["request"] if r["direction"] == "off"]
    result = {}
    for key, subset in group.items():
        delivered = [r for r in subset if r["slots"]]
        result[key] = dict(
            waves=len(subset),
            unpublished=len(subset) - len(delivered),
            published=len(delivered),
            multiple=sum(len(r["slots"]) > 1 for r in delivered),
            publications=sum(len(r["slots"]) for r in delivered),
            first={arm: comparison(delivered, arm) for arm in arms},
        )
        if key == "negative":
            result[key]["any_published"] = any_exposure(delivered, arms)
    return dict(
        waves=len(rows),
        groups=result,
        gate="unavailable" if is_controls else "lexical_only",
    )

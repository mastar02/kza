"""BA6-D. Retrospective text diagnostics and observed BA1 decisions only."""

import re
from collections import Counter

import bridge_admission as ba
import bridge_formulas as formulas
import bridge_front as front
import bridge_preflight_score as score
import measure
import rate_views as rate
from experiment import require

ROLES = ("primary", "reread", "verifier")
OUTCOMES = ("correct", "failed", "control")
DIRECTIONS = {"on", "off"}


def _features(text):
    tokens = measure.words(text)
    return dict(
        empty=not tokens,
        literal_name=bool(re.match(r" *nexa,? +", text.lower())),
        initial_token=tokens[:1] == ["nexa"],
        formula=formulas.literal(text),
        direction=rate.polarity(tokens),
        multiple_verbs=sum(t in rate.ON or t in rate.OFF for t in tokens) > 1,
        negation=bool(rate.markers(tokens)),
    )


def _partition(verifier, primary, pair):
    # Descriptive precedence only. A lexical disagreement cannot establish
    # which reading Brain used or overrule a recorded multi_rate_gate.
    if verifier["formula"] is not None:
        return "retained"
    if verifier["empty"]:
        return "empty"
    if not verifier["literal_name"]:
        return "name"
    if verifier["negation"]:
        return "negation"
    if verifier["multiple_verbs"]:
        return "multiple_verbs"
    if pair["opposed"] or pair["negation_differs"]:
        return "conflict"
    return "primary_only" if primary["formula"] else "neither_formula"


def readings(primary, reread, verifier):
    """No labels, receipts, case identity or outcome supplied to this probe."""
    texts = dict(primary=primary, reread=reread, verifier=verifier)
    signals = {k: _features(v) for k, v in texts.items()}
    shadow = signals["verifier"]
    pairs = {}
    for role in ("primary", "reread"):
        read = signals[role]
        pairs[role] = dict(
            same_text=texts[role] == verifier,
            same_words=measure.words(texts[role]) == measure.words(verifier),
            opposed={read["direction"], shadow["direction"]} == DIRECTIONS,
            negation_differs=read["negation"] != shadow["negation"],
        )
    return dict(
        signals=signals,
        against_verifier=pairs,
        stage=_partition(shadow, signals["primary"], pairs["primary"]),
    )


def _direction(label, direction):
    target = label.removeprefix("room_")
    if target not in DIRECTIONS:
        return "not_switch"
    if direction in ("both", "none"):
        return direction
    return "same" if direction == target else "opposite"


def _reference(case, texts, signals):
    target = case["expected"]
    tokens = measure.words(case["text"])
    formula = formulas.literal(case["text"])
    matches = {k: measure.words(value) == tokens for k, value in texts.items()}
    return dict(
        cohort="action"
        if case["action"]
        else "query"
        if case["request"]
        else "control",
        named=case["named"],
        expected=target,
        formula=formula,
        covered=(formula == target) if case["request"] else None,
        same_words=matches,
        direction={k: _direction(target, signals[k]["direction"]) for k in ROLES},
    )


def fact(row, case, read, ba4, ba5):
    """Keep only synthetic coordinates, fixed categories and bounded BA1 receipts."""
    key = row["id"]
    split, voice, template, _ = key.split("-")
    texts = dict(
        primary=read["reads"][0]["text"],
        reread=read["reads"][1]["text"],
        verifier=read["shadow"],
    )
    observation = readings(**texts)
    reference = _reference(case, texts, observation["signals"])
    require(
        key == case["id"] == read["id"]
        and row["sha256"] == case["sha256"] == read["sha256"]
        and row["clip_sha256"] == ba4["clip_sha256"] == ba5["clip_sha256"]
        and observation["signals"]["verifier"]["formula"] == ba5["literal"]
        and row["expected"] == reference["expected"]
        and row["cohort"] == reference["cohort"]
        and row["origin"] == "new",
        "mixed_turn",
    )
    return dict(
        id=key,
        sha256=row["sha256"],
        clip_sha256=row["clip_sha256"],
        voice=split + "-v" + voice,
        template=split + "-t" + template,
        acoustic=case["profile"],
        ba4=ba4["literal"],
        ba5=ba5["literal"],
        **observation,
        reference=reference,
        profiles={p: row["profiles"][p]["subordinate"] for p in ba.PROFILES},
    )


def _loss_kind(item):
    ref = item["reference"]
    same = ref["same_words"]["verifier"]
    if not ref["covered"]:
        return "outside_same_words" if same else "outside_changed_words"
    return "surface_only" if same else "changed_words"


def _local_hit(obs):
    return (
        obs["correct"]
        and "admitted" in obs["flags"]
        and obs["gate"] == "matched"
        and obs["llm_calls"] == 0
        and not front.RISK.intersection(obs["flags"])
    )


def _cell(observations):
    rejected = [o for o in observations if "admitted" not in o["flags"]]
    return dict(
        **ba.evidence(observations),
        rejected=len(rejected),
        rejected_by={
            k: dict(Counter(o[k] for o in rejected)) for k in ("gate", "reason", "path")
        },
        matched_rejected=sum(o["gate"] == "matched" for o in rejected),
        rejected_after_model=sum(o["llm_calls"] > 0 for o in rejected),
        model_without_attempt=sum(
            o["llm_calls"] > 0 and "attempted" not in o["flags"] for o in observations
        ),
        risk_waves=sum(bool(front.RISK.intersection(o["flags"])) for o in observations),
    )


def _details(items, profile):
    def count(key):
        return dict(Counter(key(i) for i in items))

    return dict(
        ids=[i["id"] for i in items],
        local_matched_no_model_no_risk=[
            i["id"] for i in items if _local_hit(i["profiles"][profile])
        ],
        kind=count(_loss_kind),
        stage=count(lambda i: i["stage"]),
        expected=count(lambda i: i["reference"]["expected"]),
        direction={
            role: count(lambda i: i["reference"]["direction"][role]) for role in ROLES
        },
        matches_reference={
            role: sum(i["reference"]["same_words"][role] for i in items)
            for role in ROLES
        },
        literal_name={
            role: sum(i["signals"][role]["literal_name"] for i in items)
            for role in ROLES
        },
        against_verifier={
            role: {
                k: sum(i["against_verifier"][role][k] for i in items)
                for k in ("same_text", "same_words", "opposed", "negation_differs")
            }
            for role in ("primary", "reread")
        },
        formulas={
            role: count(lambda i: i["signals"][role]["formula"] or "absent")
            for role in ROLES
        },
    )


def _strata(items, profile, field):
    result = {}
    for value in sorted({i[field] for i in items}):
        group = [i for i in items if i[field] == value]
        hits = [i for i in group if i["profiles"][profile]["correct"]]
        lost = [i["id"] for i in hits if i["ba5"] is None]
        result[value] = dict(
            extras=len(group),
            controls=sum(i["reference"]["cohort"] == "control" for i in group),
            correct_p12=len(hits),
            correct_ba5=len(hits) - len(lost),
            lost=lost,
        )
    return result


def _profile(items, profile, prior, requests):
    cells = {
        f"{decision}_{outcome}": []
        for decision in ("retained", "discarded")
        for outcome in OUTCOMES
    }
    stages = {k: Counter() for k in cells}
    losses, gains, recovered = [], [], []
    for item in items:
        obs = item["profiles"][profile]
        control = item["reference"]["cohort"] == "control"
        require(not (control and obs["correct"]), "correct_control")
        decision = "discarded" if item["ba5"] is None else "retained"
        outcome = "control" if control else "correct" if obs["correct"] else "failed"
        key = f"{decision}_{outcome}"
        cells[key].append(obs)
        stages[key][item["stage"]] += 1
        if obs["correct"]:
            if decision == "discarded":
                losses.append(item)
            else:
                gains.append(item["id"])
                if item["ba4"] is None:
                    recovered.append(item["id"])
    accuracy = prior["accuracy"]["requests"]
    require(
        gains == accuracy["gained_vs_ordinary"]
        and [i["id"] for i in losses]
        == accuracy["lost_vs_observed"]
        == requests["lost_vs_p12"]
        and recovered == requests["recovered_vs_ba4"]
        and requests["n"] == accuracy["n"]
        and requests["ordinary"] == accuracy["ordinary"]
        and requests["ordinary"] + len(gains)
        == requests["ba5"]
        == accuracy["projected"]
        and requests["ba5"] + len(losses) == requests["p12"] == accuracy["observed"]
        and requests["ba4"] + len(recovered) == requests["ba5"],
        "hit_balance",
    )
    for group in ("observed", "retained", "discarded"):
        for scope in ("all", "controls"):
            selected = [
                obs
                for name, observations in cells.items()
                if (group == "observed" or name.startswith(group))
                and (scope == "all" or name.endswith("_control"))
                for obs in observations
            ]
            require(
                score._exposure(selected) == prior[group + "_extra"][scope],
                "exposure_balance",
            )
    return dict(
        requests=requests,
        exposure={k: prior[k] for k in ("ordinary", "observed", "projected")},
        cells={
            k: dict(stage=dict(stages[k]), **_cell(values))
            for k, values in cells.items()
        },
        losses=_details(losses, profile),
        strata={
            k: _strata(items, profile, k) for k in ("voice", "template", "acoustic")
        },
    )


def group(items, prior, delta):
    require(
        len(items) == prior["internal_verifications"]["known"]
        and sum(i["reference"]["cohort"] == "control" for i in items)
        == prior["internal_verifications"]["controls"],
        "population",
    )
    return dict(
        waves=prior["waves"],
        ordinary_publications=prior["ordinary_publications"],
        internal_verifications=prior["internal_verifications"],
        stage=dict(Counter(i["stage"] for i in items)),
        profiles={
            p: _profile(items, p, prior["profiles"][p], delta["requests"][p])
            for p in ba.PROFILES
        },
    )

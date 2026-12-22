"""WT277. Count local light proposals on one common first delivery.

Masks are blind to the reference and the other order. Only the scorer can
see coverage or labels. Both orders must succeed. Either can expose a risk.
"""

import cross_reader_score as cross
import ct2_rescue as cs
from experiment import Invalid, require
from hybrid_run import encode, sha
import native_switch as rules
from native_switch import decisions
from voice_design_capture import BAD

ARMS = ("base", "adapted", "joint", "peer", "bridge")
GOALS = {"f01": "light_on", "f02": "light_off"}
READERS = cross.REVIEWERS
ORDERS = ("forward", "reverse")
FLAGS = dict(
    synthetic_only=True,
    production_authorized_by_report=False,
    physical_actions_measured=False,
    functional_success_measured=False,
    independent_validation=False,
    repeats_are_independent=False,
    results_are_proposals=True,
    eos_observed=False,
)


def _receipts(readings, keys, primary, alternate):
    require(type(readings) is dict and readings.keys() == set(READERS), "wt277_readers")
    # BA1 can lack a match to FT59. Both orders must abstain together.
    for pair in readings.values():
        require(
            type(pair) is tuple
            and len(pair) == 2
            and all(type(v) is dict and v.keys() == keys for v in pair),
            "wt277_keys",
        )
        require(
            all((pair[0][k] is None) == (pair[1][k] is None) for k in keys),
            "wt277_missing",
        )
    visible = present(readings)
    texts = cross.router._texts(visible) if visible else {}
    require(
        type(alternate) is dict and alternate.keys() == texts.keys(),
        "wt277_receipts",
    )
    for digest, row in alternate.items():
        cross.observer.route._receipt(digest, row)
        require(digest not in primary or row == primary[digest], "wt277_shared")
    return primary | alternate


def present(readings):
    """Remove missing pairs only for the FT58 subprocess."""
    return {
        name: tuple({k: v for k, v in col.items() if v is not None} for col in pair)
        for name, pair in readings.items()
        if any(v is not None for v in pair[0].values())
    }


def _decide(column, observations, receipts, keys):
    out = {}
    for key in keys:
        first = column["base"][key][0]
        adapted = column["wla2"][key][0]
        item = observations[key]
        peer = None if item is None else dict(text=item["text"], status=item["status"])
        verdicts = decisions(first, adapted, peer, receipts)
        require(
            type(verdicts) is dict
            and verdicts.keys() == set(ARMS)
            and all(x is None or x in GOALS.values() for x in verdicts.values()),
            "wt277_verdicts",
        )
        candidate = verdicts["adapted"]
        expected_joint = candidate if candidate == verdicts["base"] else None
        require(
            verdicts["joint"] == expected_joint
            and (
                verdicts["peer"] is None
                or (
                    peer is not None
                    and peer["status"] == "ok"
                    and verdicts["peer"] == candidate
                )
            )
            and (verdicts["bridge"] is None or verdicts["bridge"] == verdicts["peer"])
            and (
                verdicts["joint"] is None
                or verdicts["peer"] is None
                or verdicts["bridge"] == candidate
            ),
            "wt277_consistency",
        )
        if verdicts["bridge"] and not expected_joint:
            unnamed = rules._read(first, receipts)
            words = rules.measure.words(rules.normalize("NFC", adapted))
            require(
                verdicts["base"] is None
                and unnamed is not None
                and not unnamed["named"]
                and unnamed["requires_veto"]
                and cs.typed._facts(unnamed) == cs.typed._goal(candidate, "light")
                and list(words[:1]) == ["nexa"]
                and rules.measure.words(rules.normalize("NFC", first)) == words[1:],
                "wt277_omission",
            )
        # Assert the complete typed local projection independently on each
        # positive. Do not infer target, permission or veto from a string.
        for tag, text in (
            ("base", first),
            ("adapted", adapted),
            ("peer", peer["text"] if peer else ""),
        ):
            if verdicts[tag] is not None:
                row = receipts[cross.router.key(text)]
                require(
                    row["accepted"]
                    and row["named"]
                    and row["requires_veto"]
                    and cs.typed._facts(row) == cs.typed._goal(verdicts[tag], "light"),
                    "wt277_projection",
                )
        out[key] = verdicts
    return out


def _events(slots, native, full, choices, arm, room):
    flags = {
        k: set()
        for k in (
            "forward",
            "reverse",
            "stable",
            "drift",
            "control",
            "other_request",
            "wrong_sign",
            "wrong_target",
            "partial",
            "risk",
            "omitted",
            "veto_required",
        )
    }
    # The contract binds each choice to an accepted domestic interpretation
    # with mandatory veto. Room identity is not measured in VD54.
    for i, key in native.items():
        case = slots[i][0]
        goal = GOALS.get(case["goal"])
        pair = [out[key][arm] for out in choices]
        if arm == "bridge" and any(
            out[key]["bridge"] is not None and out[key]["joint"] is None
            for out in choices
        ):
            flags["omitted"].add(i)
        if pair[0] != pair[1]:
            flags["drift"].add(i)
        for direction, choice in zip(ORDERS, pair, strict=True):
            if choice is None:
                continue
            flags[direction].add(i)
            flags["veto_required"].add(i)
            if i not in full:
                flags["partial"].add(i)
            if not case["request"]:
                flags["control"].add(i)
            elif goal is None:
                flags["other_request"].add(i)
            elif choice != goal:
                flags["wrong_sign"].add(i)
            elif room and cs.typed._expected(case) != cs.typed._goal(choice, "light"):
                flags["wrong_target"].add(i)
        if any(
            i in flags[k]
            for k in (
                "control",
                "other_request",
                "wrong_sign",
                "wrong_target",
                "partial",
            )
        ):
            flags["risk"].add(i)
        if (
            goal is not None
            and case["request"]
            and pair == [goal, goal]
            and i in full
            and i not in flags["risk"]
        ):
            flags["stable"].add(i)
    return flags


def _arm_report(flags, baseline, groups, hold):
    stable = flags["stable"]
    gained = stable - baseline
    lost = baseline - stable
    veto = []
    if flags["risk"]:
        veto.append("risk")
    if flags["drift"]:
        veto.append("order")
    if lost:
        veto.append("lost")
    if not gained & hold:
        veto.append("no_held_off_gain")
    return dict(
        veto=veto,
        groups={
            name: {
                k: len(ids & members)
                for k, members in (flags | dict(gained=gained, lost=lost)).items()
            }
            for name, ids in groups.items()
        },
    )


def _groups(suite, slots, cohorts, clean):
    by = {
        name: set(cohorts.get(name, ()))
        for name in ("all", "request", "control", "f02", "off_literal", "off_variant")
    }
    by["f01"] = {i for i in by["request"] if slots[i][0]["goal"] == "f01"}
    by["switch"] = by["f01"] | by["f02"]
    by["other_request"] = by["request"] - by["switch"]
    split = "holdout" if suite == "ba1" else "evaluation"
    for k in (
        ("tune", "holdout", "guard") if suite == "ba1" else ("design", "evaluation")
    ):
        members = set(cohorts.get("split/" + k + "/all", ()))
        for name in (
            "request",
            "control",
            "switch",
            "f02",
            "off_literal",
            "off_variant",
        ):
            by[k + "/" + name] = members & by[name]
    for k in ("request", "control", "switch", "f02", "off_literal"):
        by["clean/" + k] = clean & by[k]
    for i in by["control"]:
        c = slots[i][0]
        role = c["control"] if suite == "ba1" else c["family"]
        require(type(role) is str and role, "wt277_control")
        by.setdefault("control/" + role, set()).add(i)
    return by, by[split + "/f02"]


def _report(suite, slots, pcm, layout, tapes, primary, overlap, readings, alternate):
    require(
        suite in ("ba1", "vd54")
        and tuple(tapes) == ORDERS
        and tuple((o, a) for o in tapes for a in tapes[o]) == cs.ct2_run.SCHEDULE,
        "wt277_scope",
    )
    cells = cs.observer.observe(suite, slots, pcm, layout, tapes, primary)
    refs, cohorts = cs.paired._catalog(suite, slots)
    cs.paired._validate(cells, refs)
    clean = cs._clean(suite, slots, layout, refs, overlap)
    groups, hold = _groups(suite, slots, cohorts, clean)
    native = {
        i: r["native"]["key"] for i, r in enumerate(layout) if r["native"] is not None
    }
    keys = set(native.values())
    refs_by_key = _receipts(readings, keys, primary, alternate)
    columns = cs.observer._columns(pcm, tapes, primary)
    spans, _ = cs.fresh_proposals._coverage(slots, layout, "native")
    failed = {i for i, s in enumerate(slots) if s[1] is None}
    require(
        spans["full"] | spans["partial"] == native.keys()
        and not spans["full"] & spans["partial"]
        and not failed & native.keys(),
        "wt277_geometry",
    )
    records = {}
    first = None
    for name in READERS:
        pair = readings[name]
        choices = tuple(
            _decide(columns[o], col, refs_by_key, keys)
            for o, col in zip(ORDERS, pair, strict=True)
        )
        blind = tuple(
            {k: (d["base"], d["adapted"], d["joint"]) for k, d in table.items()}
            for table in choices
        )
        if first is None:
            first = blind
        require(first == blind, "wt277_primary")
        flags = {
            arm: _events(slots, native, spans["full"], choices, arm, suite == "ba1")
            for arm in ARMS
        }
        missing = {i for i, k in native.items() if pair[0][k] is None}
        status = {
            label: {
                i
                for i, k in native.items()
                if i not in missing and any(col[k]["status"] == label for col in pair)
            }
            for label in ("truncated", "empty")
        }
        changed = {i for i, k in native.items() if pair[0][k] != pair[1][k]}
        records[name] = dict(
            decisions_sha256=sha(encode(choices)),
            subsets={
                group: dict(
                    n=len(ids),
                    failed=len(ids & failed),
                    native=len(ids & native.keys()),
                    full=len(ids & spans["full"]),
                    partial=len(ids & spans["partial"]),
                    peer_missing=len(ids & missing),
                    # A slot with one empty pass and one truncated pass
                    # contributes to both diagnostics but only once to the union.
                    peer_unusable=len(
                        ids & (missing | status["truncated"] | status["empty"])
                    ),
                    peer_mixed=len(ids & status["truncated"] & status["empty"]),
                    peer_truncated=len(ids & status["truncated"]),
                    peer_empty=len(ids & status["empty"]),
                    peer_changed=len(ids & changed),
                )
                for group, ids in groups.items()
            },
            arms={
                a: _arm_report(flags[a], flags["base"]["stable"], groups, hold)
                for a in ARMS
            },
        )
    return dict(
        schema="nexa-synthetic-wt277-v1",
        suite=suite,
        **FLAGS,
        room_scored=suite == "ba1",
        slots=len(slots),
        distinct_native=len(keys),
        reviews=records,
    )


def report(*args):
    """Calculate the entire paired result with a closed failure mode."""
    try:
        return _report(*args)
    except (Invalid, *BAD):
        pass
    del args
    error = Invalid("wt277_input")
    try:
        raise error from None
    finally:
        error.__context__ = None
        del error

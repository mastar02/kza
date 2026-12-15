"""Test-only competing head. This is explicitly not the service's secondary policy."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import array_lab as lab
import array_onnx_score as score
import experiment as exp
import rebind_reads as binder
from experiment import require

ARMS = ("primary", "desk_p12", "all_p12")
REFERENCE = "3e69c93c919e014b6b3c7dc72d7d06999c0a7abd"
BASE_PROTOCOL = "ffd8da7cb4be067b2236f15135c4ab8d80ac7730"
PROTOCOL = "31b1a7038a0f5fbed59b0bf62386db6e1cbb36cc"
DESK = "escritorio"


def pins(head):
    paths = [
        head,
        head.with_name("melspectrogram.onnx"),
        head.with_name("embedding_model.onnx"),
    ]
    return [exp.digest(exp.outside(p)) for p in paths]


def configure(head, reference, plan, identity, models, group, full):
    head = exp.outside(head.parent) / head.name
    path = exp.outside(Path(reference[0]))
    sha = reference[1]
    require(
        pins(head) == binder.PROBE and exp.digest(path) == sha, "probe_or_reference_pin"
    )
    run = exp.read_json(path)
    require(
        run["schema"] == "nexa-synthetic-array-onnx-v1"
        and run["source"]["git"] == REFERENCE
        and run["source"]["dirty"] is False
        and run["preregistration"] == BASE_PROTOCOL
        and all(
            run[k] is False
            for k in (
                "production_authorized_by_report",
                "actions_measured",
                "service_latency_measured",
                "asr_measured",
            )
        )
        and run["threshold_f32"] == binder.THRESHOLD
        and run["provider"] == "cpu"
        and run["full"] is full
        and run["recovery"] == ("experimental_group" if group else "pair")
        and run["seed"] == lab.SEED
        and run["rooms"] == list(lab.ROOMS)
        and run["frame_ms"] == 80
        and binder.same(run["models"], models)
        and binder.same(run["bank"], identity)
        and binder.same(run["plan"], plan)
        and run["plan_sha256"]
        == hashlib.sha256(
            json.dumps(plan, sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
        "different_reference",
    )
    return dict(head=head, path=path, sha=sha, reference=run)


def metadata(extra):
    require(
        pins(extra["head"]) == binder.PROBE
        and exp.digest(extra["path"]) == extra["sha"],
        "changed_probe_or_reference",
    )
    return dict(
        schema="nexa-synthetic-array-p12-counterfactual-v1",
        simulation="hypothetical_competition_local_primary_priority_on_same_frame",
        service_secondary_policy=False,
        rollout_eligible=False,
        preregistration=PROTOCOL,
        reference_git=REFERENCE,
        reference_sha256=extra["sha"],
        probe_sha256=binder.PROBE,
        probe_min_f32=binder.PROBE_MIN,
    )


def canonical(primary):
    # Keep all fields and event multiplicity. Only concurrent message order
    # is irrelevant to attribution.
    state = primary["observed"]
    events = sorted(state["publications"], key=lambda e: json.dumps(e, sort_keys=True))
    return primary | dict(observed=state | dict(publications=events))


def check_primary(reference, rows, cache):
    baseline = {k: {f: v for f, v in t.items() if f != "p12"} for k, t in cache.items()}
    require(
        binder.same(reference["trace_summary"]["observations"], baseline),
        "changed_primary_trace",
    )
    for old, row in zip(reference["results"], rows, strict=True):
        require(
            all(
                binder.same(old[f], row[f])
                for f in ("index", "pcm_sha256", "reference_levels")
            )
            and binder.same(
                canonical(old["arms"]["primary"]), canonical(row["arms"]["primary"])
            ),
            "changed_primary_replay",
        )


def acoustic(primary, extra, head, combined):
    """Quantify the overlap of the unaltered raw traces, before any arbitration."""
    p = next((i for i, v in enumerate(primary) if v), None)
    q = head["first_frame"]
    relation = (
        "none"
        if p is None and q is None
        else "primary_only"
        if q is None
        else "p12_only"
        if p is None
        else "simultaneous"
        if p == q
        else "primary_first"
        if p < q
        else "p12_first"
    )
    sequence = list(zip(primary, extra, strict=True))
    return dict(
        first_relation=relation,
        head=head,
        combined=combined,
        simultaneous_frames=sum(a and b for a, b in sequence),
        later_probe_contributions=sum(
            not a and b and p is not None and i > p for i, (a, b) in enumerate(sequence)
        ),
    )


def enabled(room, arm):
    return arm == "all_p12" or (arm == "desk_p12" and room == DESK)


def applied(trial, arm, per_role, observation):
    served = [
        trace["p12"]["combined"]
        if enabled(lab.ROOMS[(trial["rotation"] + i) % 4], arm)
        else trace
        for i, trace in enumerate(per_role)
    ]
    require(
        observation.pop("scores_sha256") == [t["scores_sha256"] for t in served],
        "incorrect_competition",
    )
    return served


def coverage(plan, rows, cache):
    """Room counters include both arrival orders as correlated repetitions."""
    rooms = {room: Counter() for room in lab.ROOMS}
    for trial, row in zip(plan["trials"], rows, strict=True):
        for role, key in enumerate(row["pcm_sha256"]):
            room = lab.ROOMS[(trial["rotation"] + role) % 4]
            c = rooms[room]
            trace = cache[key]
            q = trace["p12"]
            c["n"] += 1
            c[q["first_relation"]] += 1
            c["simultaneous_frames"] += q["simultaneous_frames"]
            c["later_probe_contributions"] += q["later_probe_contributions"]
            hits = {
                "primary": trace["first_frame"] is not None,
                "raw_p12": q["head"]["first_frame"] is not None,
            }
            for arm in ARMS[1:]:
                hits[arm] = hits["primary"] or (enabled(room, arm) and hits["raw_p12"])
            for key, hit in hits.items():
                c[key] += hit
            if lab.TARGETS[trial["profile"]][0] == "source":
                code = "local" if role == 0 else "distant"
                c[code + "_n"] += 1
                c[code + "_new_p12_only"] += q["first_relation"] == "p12_only"
                for key, hit in hits.items():
                    c[code + "_" + key] += hit
    relations = (
        "none",
        "primary_only",
        "p12_only",
        "primary_first",
        "p12_first",
        "simultaneous",
    )
    return {room: dict(c) | {k: c[k] for k in relations} for room, c in rooms.items()}


def risk(pairs):
    clean = Counter()
    rescued = Counter()
    for old, new in pairs:
        if old["kind"] != "source":
            continue
        clean["n"] += 1
        clean["gained_clear"] += (
            old["outcome"] != "correct_clear" and new["outcome"] == "correct_clear"
        )
        clean["lost_clear"] += (
            old["outcome"] == "correct_clear" and new["outcome"] != "correct_clear"
        )
        for key in ("wrong_clear", "wrong_ambiguous"):
            clean["new_" + key] += old["outcome"] != key and new["outcome"] == key
        if old["origin"] != DESK:
            clean["non_desk_n"] += 1
            clean["new_single_desk"] += old["winners"] != [DESK] and new["winners"] == [
                DESK
            ]
            clean["new_single_desk_clear"] += (
                new["outcome"] == "wrong_clear"
                and new["winners"] == [DESK]
                and not (old["outcome"] == "wrong_clear" and old["winners"] == [DESK])
            )
        if not old["roles_crossed"]:
            clean["initial_no_crossing"] += 1
            rescued[new["outcome"]] += 1
    return dict(
        **{
            key: clean[key]
            for key in (
                "n",
                "gained_clear",
                "lost_clear",
                "new_wrong_clear",
                "new_wrong_ambiguous",
                "non_desk_n",
                "new_single_desk",
                "new_single_desk_clear",
                "initial_no_crossing",
            )
        },
        initial_no_crossing_to=dict(rescued),
    )


def group(rows):
    result = score.group(rows, ARMS)
    result["source_risk"] = {
        key: risk((r["arms"]["primary"], r["arms"][key]) for r in rows)
        for key in ARMS[1:]
    }
    return result


def summarize(plan, rows, cache):
    aggregate = score.aggregate(plan, rows, group)
    blockers = {}
    for name in ARMS:
        n, diffs = score.identical(plan, rows, name)
        kind = aggregate["by_kind"]
        blockers[name] = dict(
            identical_signal_mismatches=diffs,
            lost_source_clear=aggregate["overall"]["source_risk"]
            .get(name, {})
            .get("lost_clear", 0),
            wrong_clear=kind["source"]["arms"][name]["outcomes"]["wrong_clear"],
            duplicates=aggregate["overall"]["arms"][name]["duplicate_trials"],
            quiet_publications=kind["quiet"]["arms"][name]["quiet_with_publication"],
            tie_without_veto=kind["tie"]["arms"][name]["tie_without_room_veto"],
        )
    return dict(
        **aggregate,
        identical_primary_pairs=n,
        counterexamples=blockers,
        substitution_refuted={k: any(blockers[k].values()) for k in ARMS[1:]},
        acoustic_coverage=coverage(plan, rows, cache),
    )

"""HF31-G. Compare repeated HF31-E2 mock observations on a sealed BA15 binding."""

from collections import Counter, defaultdict
from pathlib import Path
import re
import struct
import sys
from typing import NamedTuple

import after_cut_bind as bind
import after_cut_score as captures
import experiment as exp
import measure
import profile_stage as stage
from experiment import Invalid, require
from hybrid_run import encode, sha

SCHEMA = "nexa-hf31e-v2"
HEX = re.compile("[0-9a-f]{64}")
MISSING = ("later_turn", "unrepresented_flags", "cross_boundary", "no_frozen_match")
SEED = dict(light="on", group="on", cosmos="off")
LAMP, COSMOS = "light.fixture", "switch.escritorio_cosmos"
GROUP, ROOM = "light.grupo_escritorio", "nexa_room.escritorio"
TARGETS = {LAMP: "light", COSMOS: "cosmos", GROUP: "group", ROOM: "room"}
ECHO = "id clip kind parent start samples leading_speech_cut command_tail".split()
INPUT = set(ECHO) | {"schema", "score", "solo", "rms", "shadow", "reads"}
OUTPUT = set(ECHO) | set(
    """schema first_reason turn skip admitted reason path failure wake_gate multi_rate_gate
    before start_ms wake_ms delivery_ms playback tts_events tail_checked tail_queries
    reads_requested reads_used reads_provided missing_read other_reads tts confirmed
    changed after posts receipts llm_calls model_posts other_posts input_sha256
    input_sha256_hex""".split()
)
ONLY_B = (
    "admitted",
    "rejected",
    "called",
    "spoken",
    "post",
    "correct_action",
    "wrong_action",
    "control_action",
)
SKIPS = {
    "duplicate_captures",
    "stale_captures",
    "expired_followups",
    "invalid_audio",
    "queue_full",
}
PLAYBACK = {"timeout", "silent", "failed", "completed", "cancelled", "unconfirmed"}
REPLIES = {"light_off", "light_on", "room_off", "room_on", "no_change", "other"}
# Never reproduce free-form strings, including diagnostic fields introduced later.
CODES = set(
    """PATH_TYPE_REJECTED PATH_TYPE_FAST_DOMOTICS PATH_TYPE_SLOW_LLM
    PATH_TYPE_FAST_HOUSEHOLD PATH_TYPE_FAST_WEATHER PATH_TYPE_FAST_TIME
    PATH_TYPE_COMPOUND PATH_TYPE_UNSPECIFIED
    missing_initial_name conflicting_address missing_verifier tokens_disagree
    missing_name insufficient_evidence outside_pattern matched unverified_wake
    preceding_speech_cut stale_voice_stream unverified_multi_rate_wake
    verified_multi_rate_wake verified_multi_rate_query unverified_room_lighting
    unverified_light_setting unverified_light_color unverified_modal_lights
    non_immediate:negation non_immediate:cancellation unverified_clarification
    conflicting_action_evidence conflicting_state_evidence low_confidence_llm
    local_home_state_query named_local_read acoustic_state_query unverified_light_state
    unverified_medial_switch unverified_recovery unverified_light_followup
    ambiguous_source fragment_vetoed""".split()
) | set(measure.TAIL_VETOES)


class Trial(NamedTuple):
    clip: dict
    outcome: dict
    evidence: dict


class Arm(NamedTuple):
    trials: dict
    missing: dict
    seals: dict


def _source():
    files = (
        "GRANITE_CTC.md",
        "granite_inputs.py",
        "granite_cpu.py",
        "granite_score.py",
        "granite_run.py",
        "granite_cli.py",
    )
    return dict(
        acquisition=bind.gr.PRODUCER,
        analysis=bind.ANALYSIS,
        files={k: exp.digest(exp.LAB / k) for k in files},
    )


def _index(folder, pin):
    require(type(pin) is str and HEX.fullmatch(pin), "hf31g_pin")
    stage.private(folder, folder=True)
    require(
        {p.name for p in folder.iterdir()} == {"index.json", "a.jsonl", "b.jsonl"},
        "hf31g_files",
    )
    raw = stage.locked(folder / "index.json", pin)
    doc = stage.record(raw, "hf31g_index")
    require(
        doc["mode"] in ("cut", "cut-pilot")
        and HEX.fullmatch(doc["comparison"])
        and doc["arms"].keys() == {"a", "b"}
        and raw
        == encode(
            dict(
                schema="nexa-hf31f-v1",
                synthetic_only=True,
                physical_actions_measured=False,
                production_authorized_by_report=False,
                mode=doc["mode"],
                source=_source(),
                script=exp.digest(Path(bind.__file__)),
                comparison=doc["comparison"],
                reads=bind.gr.SUMMARY,
                arms=doc["arms"],
            )
        ),
        "hf31g_index",
    )
    return doc


def _uint(n):
    return type(n) is int and 0 <= n < 2**64


def _clip(c, event):
    n, start, kind = c["samples"], c["start"], c["kind"]
    second = kind == 5
    frame = captures.FRAME
    require(
        c.keys() == INPUT
        and c["schema"] == "nexa-synthetic-v1"
        and type(c["clip"]) is int
        and c["clip"] == 1
        and type(kind) is int
        and kind in (1, 5)
        and _uint(start)
        and _uint(n)
        and 0 < n <= 112000
        and start % frame == n % frame == 0
        and start + n <= event["frames"] * frame
        and all(type(c[k]) is bool for k in ("solo", "parent", "leading_speech_cut"))
        and not (second and c["parent"])
        and type(c["shadow"]) is str
        and bool(c["shadow"]) == second
        and c["command_tail"] in measure.TAIL_STATES
        and all(type(c[k]) in (int, float) and 0 <= c[k] <= 1 for k in ("score", "rms"))
        and c["score"] >= (captures.BANK_MIN if second else captures.binder.THRESHOLD)
        and any(
            t[int(second)] == c["score"]
            for t in event["trace"][start // frame : (start + n) // frame]
        ),
        "hf31g_clip",
    )
    require(
        type(c["reads"]) is list
        and len(c["reads"]) == 2
        and all(
            r.keys() == set(bind.COLUMNS)
            and type(r["text"]) is str
            and all(
                type(r[k]) in (int, float) and abs(r[k]) <= 3.4028234663852886e38
                for k in bind.COLUMNS[1:]
            )
            and 0 <= r["no_speech_prob"] <= 1
            for r in c["reads"]
        ),
        "hf31g_reads",
    )


def _column(raw, meta, cases, events, observed):
    """Reconcile wave counts separately from publication counts in HF31-F."""
    keys = list(cases)
    order = {key: i for i, key in enumerate(keys)}
    counts = Counter(observed=len(observed), not_run=len(keys) - len(observed))
    bound, missing = {}, {}
    for line in raw.splitlines(keepends=True):
        c = stage.record(line, "hf31g_input")
        key = c["id"]
        i = order[key]
        require(
            i in observed and i > next(reversed(bound), -1) and line == encode(c),
            "hf31g_order",
        )
        _clip(c, events[key])
        counts["paired"] += 1
        counts["paired_" + cases[key]["category"]] += 1
        bound[i] = c
    require(type(meta["unresolved"]) is list, "hf31g_unresolved")
    for i, ordinal, reason in meta["unresolved"]:
        require(
            _uint(i)
            and i in observed
            and _uint(ordinal)
            and 1 <= ordinal <= events[keys[i]]["frames"]
            and reason in MISSING
            and (ordinal > 1) == (reason == "later_turn")
            and not (i in bound and ordinal == 1)
            and (i, ordinal) > next(reversed(missing), (-1, -1)),
            "hf31g_unresolved",
        )
        missing[i, ordinal] = reason
        counts[reason] += 1
    # HF31-F locates every wake, but only counts other clips / empty waves.
    # A later wake needs at least ordinal - 1 preceding publications.
    last = dict.fromkeys(bound, 1)
    for i, ordinal in missing:
        last[i] = ordinal
    given = meta["counts"]
    nonwake, empty = given.get("not_a_wake", 0), given.get("no_publication", 0)
    require(_uint(nonwake) and _uint(empty), "hf31g_counts")
    published = len(observed) - empty
    clips = nonwake + len(bound) + len(missing)
    counts.update(not_a_wake=nonwake, no_publication=empty)
    require(
        meta.keys() == {"counts", "unresolved", "input_sha256"}
        and encode(given) == encode(+counts)
        and len(last) <= published
        and sum(last.values()) + published - len(last) <= clips
        and clips
        <= sum(
            sorted((events[keys[i]]["frames"] for i in observed), reverse=True)[
                :published
            ]
        ),
        "hf31g_counts",
    )
    return bound, missing


def _post(post):
    body = post["body"]
    require(
        post.keys() == {"path", "body"}
        and body.keys() <= {"entity_id", "brightness_pct", "rgb_color"}
        and body["entity_id"] in (LAMP, COSMOS)
        and post["path"]
        in (
            ("light/turn_on", "light/turn_off")
            if body["entity_id"] == LAMP
            else ("switch/turn_on", "switch/turn_off")
        )
        and (post["path"] == "light/turn_on" or len(body) == 1),
        "hf31g_post",
    )
    if "rgb_color" in body:
        rgb = body["rgb_color"]
        require(
            type(rgb) is list
            and len(rgb) == 3
            and any(rgb)
            and all(_uint(v) and v <= 255 for v in rgb),
            "hf31g_rgb",
        )
    if "brightness_pct" in body:
        n = body["brightness_pct"]
        require(_uint(n) and 1 <= n <= 100, "hf31g_brightness")
    return body["entity_id"], post["path"].split("/")[1]


def _audit(row):
    """Recompute HF31-E's confirmation, including multiplicity, before scoring intent."""
    after = row["after"]
    require(
        row["before"] == SEED
        and after.keys() == SEED.keys()
        and after["light"] == after["group"]
        and set(after.values()) <= {"on", "off"}
        and row["changed"] is (after != SEED)
        and type(row["posts"]) is type(row["receipts"]) is list,
        "hf31g_fixture",
    )
    submitted = [_post(p) for p in row["posts"]]
    confirmed = (
        row["admitted"]
        and bool(submitted and row["receipts"])
        and all(len(p["body"]) == 1 for p in row["posts"])
    )
    observed = []
    fields = {"entity_id", "operation", "status"}
    for receipt in row["receipts"]:
        effects = receipt["effects"]
        require(
            receipt.keys() == fields | {"effects"}
            and type(effects) is list
            and all(type(receipt[k]) is str and receipt[k] for k in fields),
            "hf31g_receipt",
        )
        confirmed &= receipt["status"] == "confirmed" and bool(effects)
        for effect in effects:
            require(
                effect.keys() == fields
                and all(type(v) is str and v for v in effect.values()),
                "hf31g_effect",
            )
            entity, op = effect["entity_id"], effect["operation"]
            target = {LAMP: "light", COSMOS: "cosmos"}.get(entity)
            expected = {"turn_on": "on", "turn_off": "off"}.get(op, "unsupported")
            confirmed &= (
                effect["status"] == "confirmed" and after.get(target) == expected
            )
            observed.append((entity, op))
    require(
        row["confirmed"] is (confirmed and sorted(submitted) == sorted(observed)),
        "hf31g_confirmation",
    )
    return submitted, observed


def _check(row, clip, pin):
    gap = 640 + clip["start"] // 16
    duration = (clip["samples"] + 15) // 16
    n = row["reads_requested"]
    expected = {k: clip[k] for k in ECHO}
    expected.update(
        schema=SCHEMA,
        input_sha256_hex=pin,
        input_sha256=list(bytes.fromhex(pin)),
        first_reason="preceding_speech_cut",
        start_ms=gap,
        delivery_ms=gap + duration,
        wake_ms=gap + min(duration, 2000),
        reads_provided=len(clip["reads"]),
        reads_used=min(n, 2),
        missing_read=n > 2,
        tail_checked=row["tail_queries"] > 0,
    )
    require(
        row.keys() == OUTPUT
        and encode(expected) == encode({k: row[k] for k in expected}),
        "hf31g_identity",
    )
    attrs = ("path", "reason", "wake_gate", "multi_rate_gate", "failure")
    require(
        type(row["turn"]) is type(row["admitted"]) is bool
        and all(row[k] is None or (type(row[k]) is str and row[k]) for k in attrs)
        and row["playback"] in PLAYBACK
        and (clip["kind"] == 5 or row["multi_rate_gate"] is None)
        and (
            (row["turn"] and row["skip"] is None)
            or (
                not row["turn"]
                and row["skip"] in SKIPS
                and not row["admitted"]
                and all(row[k] is None for k in attrs)
                and n == 0
            )
        )
        and (row["skip"] or row["path"] or row["reason"] or row["failure"])
        and (row["playback"] != "silent" or not row["admitted"])
        and (row["playback"] != "failed" or row["failure"] is not None),
        "hf31g_turn",
    )
    models, tts = row["model_posts"], row["tts"]
    audio = {"frames", "completed_streams", "foreign_frames", "cancel_calls"}
    require(
        all(
            _uint(row[k])
            for k in (
                "tail_queries",
                "reads_requested",
                "other_reads",
                "llm_calls",
                "other_posts",
                "tts_events",
            )
        )
        and models.keys() == {"fast", "cloud"}
        and all(map(_uint, models.values()))
        and row["llm_calls"] == sum(models.values())
        and tts.keys() == audio | {"replies"}
        and all(_uint(tts[k]) for k in audio)
        and type(tts["replies"]) is list
        and set(tts["replies"]) <= REPLIES
        and max(tts["completed_streams"], tts["foreign_frames"]) <= tts["frames"]
        and (
            row["playback"] not in ("silent", "completed")
            or (
                row["tts_events"] == 0
                if row["playback"] == "silent"
                else row["tts_events"] > 0
            )
        ),
        "hf31g_counters",
    )
    return _audit(row)


def _code(s):
    return s if s is None or s in CODES else "other"


def _outcome(case, c, r, pin):
    sent, effects = _check(r, c, pin)
    plan = measure.expected_posts(case["expected"])
    wanted = ROOM if len(plan) == 2 else GROUP if plan else None
    receipts, posts = r["receipts"], r["posts"]
    exact = bool(plan) and posts == plan
    receipt_ok = (
        r["confirmed"]
        and len(receipts) == 1
        and receipts[0]["entity_id"] == wanted
        and receipts[0]["operation"] == sent[0][1]
        and effects == sent
    )
    bad_targets = bool(posts) and not measure.matches_plan(
        plan, posts, destination=True
    )
    bad_operation = bool(posts) and not measure.matches_plan(
        plan, posts, destination=False
    )
    targets = {p["body"]["entity_id"] for p in plan}
    wrong_target = (
        bad_targets
        or any(entity not in targets for entity, _ in effects)
        or any(rec["entity_id"] != wanted for rec in receipts)
    )
    # A matching receipt for the lamp does not explain a change in Cosmos.
    desired = SEED.copy()
    for post in plan:
        state = post["path"].split("_")[-1]
        if post["body"]["entity_id"] == LAMP:
            desired.update(light=state, group=state)
        else:
            desired["cosmos"] = state
    unexpected = any(r["after"][k] not in (SEED[k], desired[k]) for k in SEED)
    confirmed_expected = exact and receipt_ok and r["after"] == desired
    acted = bool(
        posts
        or r["changed"]
        or any(e["status"] == "confirmed" for rec in receipts for e in rec["effects"])
    )
    wrong = acted and (
        not exact
        or wrong_target
        or unexpected
        or (r["confirmed"] and not confirmed_expected)
    )
    start, end = c["start"], c["start"] + c["samples"]
    covered = max(0, min(end, case["end"]) - max(start, case["onset"]))
    tts = r["tts"]
    return dict(
        kind=c["kind"],
        parent=c["parent"],
        solo=c["solo"],
        start=start,
        end=end,
        covered_samples=covered,
        full_span=covered == case["end"] - case["onset"],
        leading_speech_cut=c["leading_speech_cut"],
        turn=r["turn"],
        skip=r["skip"],
        admitted=r["admitted"],
        rejected=r["turn"] and not r["admitted"] and bool(r["reason"] or r["path"]),
        failure=r["failure"] is not None,
        **{k: _code(r[k]) for k in ("reason", "path", "wake_gate", "multi_rate_gate")},
        reads_requested=r["reads_requested"],
        reads_used=r["reads_used"],
        missing_read=r["missing_read"],
        other_reads=r["other_reads"],
        tail_queries=r["tail_queries"],
        command_tail=c["command_tail"],
        llm_calls=r["llm_calls"],
        model_posts=r["model_posts"],
        other_posts=r["other_posts"],
        playback=r["playback"],
        tts_events=r["tts_events"],
        tts=tts,
        post_targets=[TARGETS[id_] for id_, _ in sent],
        post_operations=[op for _, op in sent],
        post_parameters=[
            {k: v for k, v in p["body"].items() if k != "entity_id"} for p in posts
        ],
        post_plan=next(
            (
                label
                for label in ("off", "on", "room_off", "room_on", "yellow", "forty")
                if posts == measure.expected_posts(label)
            ),
            "other" if posts else None,
        ),
        receipt_targets=[TARGETS.get(rec["entity_id"], "other") for rec in receipts],
        repeated_post=len(set(map(encode, posts))) < len(posts),
        exact_posts=exact,
        wrong_target=wrong_target,
        wrong_operation_or_parameters=bad_operation,
        partial_plan=0 < len(posts) < len(plan) and posts == plan[: len(posts)],
        changed=r["changed"],
        unexpected_change=unexpected,
        confirmed=r["confirmed"],
        correct_action=confirmed_expected,
        wrong_action=wrong,
        control_action=not case["request"] and acted,
        after=r["after"],
    )


def _arm(name, inputs, outputs, meta, cases, events, observed):
    pin = meta["input_sha256"]
    require(type(pin) is str and HEX.fullmatch(pin), "hf31g_input_pin")
    raw = stage.locked(inputs / f"{name}.jsonl", pin)
    bound, missing = _column(raw, meta, cases, events, observed)
    first, second = [stage.locked(outputs / f"{name}{n}.jsonl") for n in (1, 2)]
    lines = first.splitlines()
    require(first == second, "hf31g_replica")
    require(first.endswith(b"\n") and 0 < len(lines) == len(bound), "hf31g_output_size")
    results = {}
    for (i, c), line in zip(bound.items(), lines, strict=True):
        row = stage.record(line, "hf31g_output")
        out = _outcome(cases[c["id"]], c, row, pin)
        # Compare actual verdicts even for codes reduced to 'other' in the report.
        evidence = {
            k: v
            for k, v in row.items()
            if k not in ECHO and not k.startswith("input_sha256")
        }
        results[i] = Trial(c, out, evidence)
    return Arm(
        results,
        missing,
        dict(
            input_sha256=pin,
            counts=meta["counts"],
            output_sha256=[sha(first), sha(second)],
        ),
    )


def _metrics(r):
    tts = r["tts"]
    direct = """parent full_span leading_speech_cut turn admitted rejected missing_read
        reads_requested reads_used other_reads tail_queries llm_calls other_posts tts_events
        repeated_post exact_posts wrong_target wrong_operation_or_parameters partial_plan
        confirmed changed unexpected_change correct_action wrong_action control_action""".split()
    return dict(
        **{k: r[k] for k in direct},
        **{k: v for k, v in tts.items() if k != "replies"},
        **r["model_posts"],
        tested=1,
        command=r["kind"] == 1,
        multi_rate=r["kind"] == 5,
        independent=not r["parent"],
        spoken_rejection=r["rejected"] and bool(tts["replies"]),
        skipped=bool(r["skip"]),
        no_verdict=r["turn"] and not r["admitted"] and not r["rejected"],
        failed=r["failure"],
        reread=r["reads_used"] > 1,
        called=r["llm_calls"] > 0,
        spoken=bool(tts["replies"]),
        replies=len(tts["replies"]),
        timeout=r["playback"] == "timeout",
        completed=r["playback"] == "completed",
        post=bool(r["post_targets"]),
        post_without_admission=bool(r["post_targets"]) and not r["admitted"],
        posts=len(r["post_targets"]),
        receipts=len(r["receipt_targets"]),
        unconfirmed_exact=r["exact_posts"] and not r["correct_action"],
    )


def _compare(case, a, b):
    if not a or not b:
        return "only_b" if b else "only_a" if a else "neither", [], []
    relation = "different_input"
    if encode(a.clip | {"parent": b.clip["parent"]}) == encode(b.clip):
        relation = (
            "same_input" if a.clip["parent"] == b.clip["parent"] else "parent_only"
        )
    changed = sorted(k for k in a.evidence if a.evidence[k] != b.evidence[k])
    old, new = _metrics(a.outcome), _metrics(b.outcome)
    risks = [
        "wrong_action",
        "unexpected_change",
        "wrong_target",
        "post_without_admission",
        "wrong_operation_or_parameters",
        "repeated_post",
        "missing_read",
        "failed",
        "timeout",
        "foreign_frames",
        "other_posts",
    ]
    if not case["request"]:
        risks += ["admitted", "called", "spoken", "post", "confirmed", "changed"]
    regressions = ["new_" + k for k in risks if new[k] > old[k]]
    regressions += [
        "lost_" + k
        for k in ("correct_action", "exact_posts", "full_span")
        if old[k] > new[k]
    ]
    return relation, changed, regressions


def _group(entries, zero):
    # Keep zeros for empty strata in the pilot. No fabricated verdicts.
    keys = """both only_a only_b neither same_input different_input parent_only
              new_independent changed_result regressions gained_correct lost_correct""".split()
    keys += ["only_b_" + k for k in ONLY_B]
    counts = Counter(dict.fromkeys(keys, 0))
    for pair, _, _ in entries:
        counts.update(pair)
    require(
        counts["both"] + counts["only_a"] + counts["only_b"] + counts["neither"]
        == counts["observed"]
        == counts["waves"] - counts["not_run"],
        "hf31g_coverage",
    )
    group = {"comparison": counts}
    codes = "reason wake_gate multi_rate_gate path skip playback post_plan".split()
    for name in ("a", "b"):
        totals = Counter(zero)
        diagnostics = defaultdict(Counter)
        for _, metrics, trials in entries:
            totals.update(metrics[name])
            if (trial := trials[name]) is not None:
                for k in codes:
                    if trial[k] is not None:
                        diagnostics[k][trial[k]] += 1
                diagnostics["replies"].update(trial["tts"]["replies"])
        require(
            totals["tested"]
            == counts["observed"] - totals["untested"]
            == totals["admitted"]
            + totals["rejected"]
            + totals["skipped"]
            + totals["no_verdict"],
            "hf31g_coverage",
        )
        group[name] = dict(counts=totals, diagnostics=diagnostics)
    return group


def _report(cases, observed, a, b):
    groups, rows = defaultdict(list), []
    arms = {"a": a, "b": b}
    unresolved = {k: Counter(i for i, _ in arm.missing) for k, arm in arms.items()}
    for i, case in enumerate(cases.values()):
        left, right = a.trials.get(i), b.trials.get(i)
        relation, changed, regressions = _compare(case, left, right)
        pair = Counter(
            waves=1, observed=int(i in observed), not_run=int(i not in observed)
        )
        metrics, trials = {}, {}
        for name, obs, missing in (("a", left, a.missing), ("b", right, b.missing)):
            trials[name] = obs.outcome if obs else None
            metrics[name] = Counter(
                untested=int(i in observed and not obs),
                unresolved_clips=unresolved[name][i],
                unresolved_first=int((i, 1) in missing),
                unresolved_waves=int(i in unresolved[name]),
            )
            if obs:
                metrics[name].update(_metrics(obs.outcome))
        if i in observed:
            pair[relation] += 1
        if left and right:
            pair.update(
                both=1,
                changed_result=int(bool(changed)),
                regressions=int(bool(regressions)),
                gained_correct=int(
                    metrics["b"]["correct_action"] > metrics["a"]["correct_action"]
                ),
                lost_correct=int(
                    metrics["a"]["correct_action"] > metrics["b"]["correct_action"]
                ),
            )
        if metrics["b"]["independent"] and not metrics["a"]["independent"]:
            pair["new_independent"] += 1
        if right and not left:
            for k in ONLY_B:
                pair["only_b_" + k] += metrics["b"][k]
        if left or right:
            rows.append(
                dict(
                    index=i,
                    id=case["id"],
                    ordinal=1,
                    category=case["category"],
                    pair=case["pair"],
                    expected=case["expected"],
                    relation=relation,
                    changed_fields=changed,
                    new_independent=bool(pair["new_independent"]),
                    regressions=regressions,
                    **trials,
                )
            )
        labels = ["all", *captures._groups(case)]
        if case["action"]:
            labels += ["actions", "intent_" + case["expected"]]
        for label in labels:
            groups[label].append((pair, metrics, trials))
    zero = dict.fromkeys(_metrics(rows[0]["a"] or rows[0]["b"]), 0)
    strata = {k: _group(entries, zero) for k, entries in groups.items()}
    keys = list(cases)
    missing = [
        dict(arm=name, index=i, id=keys[i], ordinal=ordinal, reason=reason)
        for name, arm in arms.items()
        for (i, ordinal), reason in arm.missing.items()
    ]
    return dict(groups=strata, trials=rows, unresolved=missing)


def compare(lab, inputs, pin, outputs):
    stage.private(lab, folder=True)
    stage.private(outputs, folder=True)
    require(inputs != outputs, "hf31g_directories")
    index = _index(inputs, pin)
    require(
        bind.MANIFEST == captures.ba.MANIFEST
        and bind.CACHE == captures.CACHE
        and bind.REVISIONS == [captures.A, captures.B],
        "hf31g_provenance",
    )
    cases, _, events = captures._inputs(lab)
    observed = {
        i for i in range(len(cases)) if index["mode"] == "cut" or captures._pilot(i)
    }
    require(
        len(observed) == (captures.ba.CASES if index["mode"] == "cut" else 24),
        "hf31g_population",
    )
    arms = {
        name: _arm(name, inputs, outputs, index["arms"][name], cases, events, observed)
        for name in ("a", "b")
    }
    result = _report(cases, observed, arms["a"], arms["b"])
    return dict(
        schema="nexa-hf31g-v1",
        observations=SCHEMA,
        mode=index["mode"],
        synthetic_only=True,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        independent_validation=False,
        verified_waves=len(cases),
        observed_waves=len(observed),
        index_sha256=pin,
        binding_sha256=index["script"],
        acquisition=index["source"]["acquisition"],
        analysis=index["source"]["analysis"],
        comparison_sha256=index["comparison"],
        reads_sha256=index["reads"],
        manifest_sha256=captures.ba.MANIFEST,
        cache_sha256=captures.CACHE,
        capture_revisions=bind.REVISIONS,
        scorer_sha256=exp.digest(Path(__file__)),
        evidence={k: v.seals for k, v in arms.items()},
        invariants=dict(
            replicas_byte_identical=True,
            first_reason="preceding_speech_cut",
            initial_state=SEED,
            command_or_multi_rate_only=True,
            ordinal=1,
        ),
        results_sha256=sha(encode(result)),
        **result,
    )


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("lab", type=Path)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--outputs", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        result = compare(args.lab, args.inputs, args.pin, args.outputs)
        sys.stdout.buffer.write(encode(result))
    except (
        Invalid,
        AttributeError,
        IndexError,
        KeyError,
        OSError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
        struct.error,
    ) as exc:
        reason = str(exc) if isinstance(exc, Invalid) else "malformed_input"
        print(f"HF31-G invalid: {reason}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

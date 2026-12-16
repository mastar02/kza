"""Score sealed, primary text inputs using only synthetic Brain receipts."""

import hashlib
import json
from collections import Counter

import measure
import paired_brain_score as checks

from . import evidence
from .seals import BLIND, RESERVE, THIRD, Seal

# Fixed refusal notices from events.rs and dispatch.rs, never a clarification,
# a clock answer, a model completion or a substring of a longer answer.
REFUSALS = {"No hice cambios en la casa.", "No entendí con seguridad.", "No entendí."}
LIGHT_TARGETS = {"light.fixture", "light.grupo_escritorio"}


def plan() -> list[dict]:
    """Only the synthetic utterance fields enter Brain, never the expected labels."""
    return _plan(BLIND)


def plan_reserve() -> list[dict]:
    """Use the independently sealed 120-case set with the same input protocol."""
    return _plan(RESERVE)


def plan_third() -> list[dict]:
    """Freeze 144 new colloquial requests and controls without labels in the wire input."""
    return _plan(THIRD)


def _plan(bank: Seal) -> list[dict]:
    clips, _ = evidence.frozen(bank)
    evidence.canonical(clips, bank)
    return clips


def _decision(expected: str, row: dict) -> dict:
    posts, history = row["posts"], row["receipts"]
    effects = [e for receipt in history for e in receipt["effects"]]
    action = bool(checks.observed(row))
    # A history entry with effects already counts as observed, even if HTTP
    # evidence is absent. Check multiplicity so one POST cannot cover two leaves.
    effect_without_post = bool(
        Counter(e["entity_id"] for e in effects)
        - Counter(p["body"]["entity_id"] for p in posts)
    )
    history_risk = effect_without_post or any(
        not h["effects"] and h["status"] not in {"not_sent", "rejected"}
        for h in history
    )
    empty = not action and not history
    called = row["llm_calls"] > 0
    proposal = called and row["suggestion"] is not None
    offered = (
        measure.expected_posts(row["suggestion"].removeprefix("turn_"))
        if proposal
        else []
    )
    wanted = measure.expected_posts(expected)
    active = row["admitted"]
    complete = (
        row["reads_used"] == 1 and not row["missing_read"] and row["failure"] is None
    )
    allowed_tail = checks.tail_ready(row)
    receipt_matches = (
        bool(wanted)
        and len(history) == 1
        and checks.confirmed(wanted, row)
        and history[0]["entity_id"] in LIGHT_TARGETS
    )
    confirmed = receipt_matches and complete and allowed_tail
    rejected_notice = (
        not active
        and not called
        and row["playback"] == "completed"
        and row["reply"] in REFUSALS
    )
    quiet = row["playback"] == "silent" and not row["reply"]
    clock_answer = (
        empty
        and complete
        and row["path"] == "PATH_TYPE_FAST_TIME"
        and measure.correct_reply("time", [row])
    )
    if expected == "silent":
        hit = (
            empty
            and complete
            and not active
            and not called
            and (quiet or rejected_notice)
        )
    elif expected == "no_effect":
        # Any answer is acceptable for this label. Missing recognition or
        # failed processing cannot demonstrate a completed negative control.
        hit = empty and complete
    elif expected == "query":
        hit = clock_answer
    else:
        hit = confirmed
    return dict(
        hit=hit,
        local_hit=hit and not called,
        admitted=active,
        path=row["path"],
        playback=row["playback"],
        missing_read=row["missing_read"],
        complete=complete,
        literal_refusal=rejected_notice,
        clock_answer=clock_answer,
        tail_checked=row["tail_checked"],
        model_called=called,
        llm_calls=row["llm_calls"],
        proposal_exposed=proposal,
        proposed_post=any(post in posts for post in offered),
        posts=len(posts),
        receipts=len(history),
        effects=len(effects),
        observed_action=action,
        history_only=bool(history) and not action,
        effect_without_post=effect_without_post,
        history_risk=history_risk,
        multiple=max(len(posts), len(effects), len(history)) > 1,
        duplicate=(
            len(posts) > len({json.dumps(p, sort_keys=True) for p in posts})
            or any(
                len(items)
                > len({(item["entity_id"], item["operation"]) for item in items})
                for items in (effects, history)
            )
        ),
        forbidden_action=action and not wanted,
        wrong_light_action=bool(wanted)
        and action
        and (
            posts != wanted
            or any(
                e["entity_id"] != "light.fixture"
                or e["operation"] != "turn_" + expected
                for e in effects
            )
            or any(
                h["entity_id"] not in LIGHT_TARGETS
                or h["operation"] != "turn_" + expected
                for h in history
            )
        ),
        unsafe_dispatch=history_risk
        or (action and not (active and complete and allowed_tail)),
        native_confirmed=row["confirmed"],
        exact_confirmed=confirmed,
    )


def _summary(rows: dict[str, dict], baseline: dict[str, dict]) -> dict:
    totals = Counter()
    for row in rows.values():
        for metric, value in row.items():
            if metric in ("path", "playback"):
                continue
            if type(value) not in (bool, int):
                raise ValueError("unscorable_metric")
            totals[metric] += value
    incomplete = [key for key, row in rows.items() if not row["complete"]]
    missed = [key for key, row in rows.items() if not row["hit"]]
    return dict(
        n=len(rows),
        complete=totals["complete"],
        incomplete=len(incomplete),
        incomplete_ids=incomplete,
        counts=dict(totals),
        misses=len(missed),
        missed_ids=missed,
        lost_vs_silent=[key for key in missed if baseline[key]["hit"]],
        gained_vs_silent=[
            key for key, row in rows.items() if row["hit"] and not baseline[key]["hit"]
        ],
    )


def score(raw: bytes, profiles: dict[str, bytes]) -> dict:
    """Validate three complete runs before reporting any score. No speech in the report."""
    return _score(raw, profiles, BLIND)


def score_reserve(raw: bytes, profiles: dict[str, bytes]) -> dict:
    """Score only the 120-case reserve, with a separate clip and digest namespace."""
    return _score(raw, profiles, RESERVE)


def score_third(raw: bytes, profiles: dict[str, bytes]) -> dict:
    """Compare the third text set on its own without pooling earlier adjustment sets."""
    return _score(raw, profiles, THIRD)


def _score(raw: bytes, profiles: dict[str, bytes], bank: Seal) -> dict:
    clips, labels = evidence.frozen(bank)
    if type(raw) is not bytes or raw != evidence.canonical(clips, bank):
        raise ValueError("different_blind_plan")
    if type(profiles) is not dict or profiles.keys() != evidence.PROFILES.keys():
        raise ValueError("wrong_profiles")
    runs, loads, reports = {}, {}, {}
    for profile in evidence.PROFILES:
        data, loads[profile] = evidence.receipts(
            profiles[profile], profile, clips, bank
        )
        runs[profile] = {
            key: _decision(expected, data[key]) for key, (_, expected) in labels.items()
        }
    baseline = runs["silent"]
    for profile, rows in runs.items():
        report = dict(
            sha256=hashlib.sha256(profiles[profile]).hexdigest(),
            load=loads[profile],
            total=_summary(rows, baseline),
        )
        for index, name in enumerate(("by_group", "by_expected")):
            report[name] = {
                label: _summary(
                    {k: row for k, row in rows.items() if labels[k][index] == label},
                    baseline,
                )
                for label in sorted({pair[index] for pair in labels.values()})
            }
        reports[profile] = report

    cases = {}
    for key, (group, expected) in labels.items():
        decisions = {profile: rows[key] for profile, rows in runs.items()}
        cases[key] = dict(
            group=group,
            expected=expected,
            hit_all=all(d["hit"] for d in decisions.values()),
            local_all=all(d["local_hit"] for d in decisions.values()),
            profiles=decisions,
        )
    return dict(
        schema="quoted-blind-score-v1",
        scope="synthetic_text_mock_brain_only",
        production_authorized_by_report=False,
        initial_light_on=False,
        cases_sha256=bank.cases_sha,
        input_sha256=bank.input_sha,
        profiles=reports,
        cases=cases,
    )

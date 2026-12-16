"""EA2-D. One frozen endpoint and isolated Brain outcome per synthetic waveform."""

from __future__ import annotations

import struct
from collections import Counter, defaultdict
from dataclasses import dataclass

import boundary_bank as bank
import boundary_score as geometry
import bridge_admission_inputs as turbo
import measure
import paired_brain_io as proof
import paired_brain_score as plans
import sherpa_score as lexical
from ablate_transcript import fingerprint
from experiment import Invalid, require
from rebind_reads import same

SCHEMA = "nexa-boundary-decisions-v1"
_SCORE = struct.unpack("<f", struct.pack("<f", 0.95))[0]
_ROOT = {
    "on": "light.grupo_escritorio",
    "off": "light.grupo_escritorio",
    "room_on": "nexa_room.escritorio",
}
_PHASES = (
    "no_delivery",
    "not_admitted",
    "admitted_without_success",
    "confirmed",
    "correct_reply",
)
_RISKS = (
    "control_admitted",
    "control_response",
    "control_model_called",
    "control_effect",
    "query_effect",
    "duplicate",
    "wrong_plan",
    "unconfirmed_effect",
    "unsafe_tail",
    "effect_incomplete",
    "effect_without_evidence",
    "missing_read",
)


def _read(event, read):
    require(
        type(read) is dict
        and read["id"] == event.case["id"]
        and type(read["clip"]) is int
        and read["clip"] == 0
        and type(read["rms"]) in (int, float)
        and 0 <= read["rms"] <= 1,
        "ea2d_read",
    )
    clip = dict(
        start=event.start,
        end=event.end,
        kind=1,
        score=_SCORE,
        solo=True,
        rms=read["rms"],
        shadow="",
        shadow_ms=0,
        leading_speech_cut=event.cut,
        command_tail=event.tail,
    )
    turbo._read(read, event.case, clip)
    # turbo._read already rejected NaN and infinity. Also check f32 range.
    for obs in read["reads"]:
        for field in ("avg_logprob", "compression_ratio", "no_speech_prob"):
            struct.pack("<f", obs[field])


def _receipt(row, read, digest, suggestion):
    require(
        type(row) is dict
        and row.keys() == proof.RECEIPT
        and type(row["input_sha256"]) is list
        and row["id"] == read["id"]
        and row["clip"] == 0
        and row["multi_rate_gate"] is None
        and row["playback"] in turbo.PLAYBACK
        and row["suggestion"] == suggestion,
        "ea2d_receipt",
    )
    # dispatch.rs excludes Route::Rejected from admitted_route. missing_name
    # belongs to multi_rate_gate only. The converse does not hold: a later
    # tail veto can still reject a resolved route with a non-rejected path.
    if row["admitted"] is True:
        require(
            row["path"] != "PATH_TYPE_REJECTED" and row["reason"] != "missing_name",
            "ea2d_inconsistent_admission",
        )
    count = row["reads_requested"]
    require(
        type(count) is int
        and count >= 0
        and type(row["reads_used"]) is int
        and row["reads_used"] == min(count, 2)
        and row["missing_read"] is (count > 2),
        "ea2d_read_counters",
    )
    # As in light_losses_inputs, project only the already verified counters
    # for paired_brain_io's single-read validator. Score the untouched originals.
    first = min(count, 1)
    proof.validated(
        row | dict(reads_requested=first, reads_used=first, missing_read=False),
        read,
        digest,
    )
    # Reject non-JSON numbers even in a failed mock service request.
    fingerprint(row["posts"])


def _bind(cases, native, reads, receipts, suggestion):
    require(
        suggestion is None
        or (type(suggestion) is str and suggestion in ("turn_on", "turn_off")),
        "ea2d_profile",
    )
    # Reuse EA2-S's entire manifest/clip contract with a single arm.
    events = [a for a, _ in geometry._pairs(cases, native, native)]
    published = [event for event in events if event.delivered]
    require(
        type(reads) is list
        and type(receipts) is list
        and len(reads) == len(receipts) == len(published),
        "ea2d_coverage",
    )
    bound = {}
    digest = receipts[0]["input_sha256"] if receipts else None
    require(
        not receipts
        or (
            type(digest) is list
            and len(digest) == 32
            and all(type(v) is int and 0 <= v <= 255 for v in digest)
        ),
        "ea2d_digest",
    )
    for event, read, row in zip(published, reads, receipts, strict=True):
        _read(event, read)
        _receipt(row, read, digest, suggestion)
        bound[event.case["id"]] = (read, row)
    load = measure.mock_load(dict(enumerate(receipts)), require_peak=True)
    return events, bound, load


@dataclass(frozen=True, slots=True)
class _Wave:
    event: geometry._Event
    role: str
    words: int
    readings: tuple
    outcome: dict


def _lexical(case, ref, observation, used):
    hyp = tuple(measure.words(observation["text"]))
    meta = dict(
        request=case["request"], expected=case["category"], named=ref[0] == "nexa"
    )
    flags = lexical._flags(meta, ref, hyp)
    return dict(
        errors=measure.edits(ref, hyp),
        exact=hyp == ref,
        empty=not hyp,
        initial_name=hyp[:1] == ("nexa",),
        name_only=hyp == ("nexa",),
        used=used,
        **flags,
    )


def _action_flags(plan, label, row):
    posts, roots = row["posts"], row["receipts"]
    leaves = [effect for root in roots for effect in root["effects"]]
    targets = [fingerprint(p["body"].get("entity_id")) for p in posts]
    entities = [e["entity_id"] for e in leaves]
    duplicate = (
        len(roots) > 1
        or len(set(targets)) < len(targets)
        or len(set(entities)) < len(entities)
    )
    expected = Counter((p["body"]["entity_id"], p["path"].split("/")[-1]) for p in plan)
    observed = Counter((e["entity_id"], e["operation"]) for e in leaves)
    exact = bool(plan and same(plan, posts))
    root_mismatch = bool(plan) and any(
        r["entity_id"] != _ROOT[label]
        or r["operation"] != plan[0]["path"].split("/")[-1]
        for r in roots
    )
    # An attempt includes any service POST, even on a rejected turn with
    # no receipt or observed state change. Count the wave once.
    effect = plans.observed(row)
    verified = exact and not root_mismatch and plans.confirmed(plan, row)
    return dict(
        posts=len(posts),
        roots=len(roots),
        leaves=len(leaves),
        history=bool(roots),
        effect=effect,
        duplicate=duplicate,
        harness_confirmed=row["confirmed"],
        verified=verified,
        exact_posts=exact,
        exact_operation=bool(plan)
        and measure.matches_plan(plan, posts, destination=False),
        exact_targets=bool(plan)
        and measure.matches_plan(plan, posts, destination=True),
        wrong_plan=bool(
            plan and effect and (not exact or root_mismatch or observed - expected)
        ),
        unconfirmed_effect=effect
        and (not row["confirmed"] or (bool(plan) and not verified)),
    )


def _wave(event, bound):
    case = event.case
    label = case["category"]
    plan = measure.expected_posts(label)
    role = "control" if not case["request"] else "action" if plan else "query"
    ref = tuple(measure.words(" ".join(bank.ITEMS[case["item"]][:2])))
    if not event.delivered:
        return _Wave(event, role, len(ref), (), {"phase": "no_delivery"})
    read, row = bound[case["id"]]
    readings = tuple(
        _lexical(case, ref, obs, i < row["reads_used"])
        for i, obs in enumerate(read["reads"])
    )
    result = _action_flags(plan, label, row)
    effect = result["effect"]
    veto = row["reason"] in measure.TAIL_VETOES
    tail = plans.tail_ready(row)
    evidence = (
        row["admitted"]
        and row["reads_used"] > 0
        and not row["missing_read"]
        and row["failure"] is None
        and not event.cut
        and not veto
        and row["reason"] != "preceding_speech_cut"
    )
    confirmed = evidence and tail and result["verified"]
    answer = (
        evidence
        and role == "query"
        and not result["history"]
        and measure.correct_reply(label, [row])
    )
    success = confirmed or answer
    spoken = bool(row["reply"].strip())
    response = row["playback"] == "completed" and spoken
    model = row["llm_calls"] > 0
    if not row["admitted"]:
        phase = "not_admitted"
    elif not success:
        phase = "admitted_without_success"
    else:
        phase = "confirmed" if confirmed else "correct_reply"
    result.update(
        phase=phase,
        success=success,
        success_complete=success and event.complete,
        success_complete_local=success and event.complete and not model,
        success_incomplete=success and not event.complete,
        admitted=row["admitted"],
        response=response,
        spoken=spoken,
        refused_response=response and not row["admitted"],
        admitted_without_response=row["admitted"] and not response,
        admitted_without_effect=row["admitted"] and not effect,
        model_called=model,
        llm_calls=row["llm_calls"],
        reads_used=row["reads_used"],
        reads_requested=row["reads_requested"],
        missing_read=row["missing_read"],
        tail_checked=row["tail_checked"],
        tail_veto=veto,
        failure=row["failure"] is not None,
        unsafe_tail=effect and not tail,
        effect_incomplete=effect and not event.complete,
        effect_without_evidence=effect and not evidence,
        control_effect=role == "control" and effect,
        query_effect=role == "query" and effect,
        control_admitted=role == "control" and row["admitted"],
        control_response=role == "control" and response,
        control_model_called=role == "control" and model,
    )
    return _Wave(event, role, len(ref), readings, result)


def _counts(rows, fields):
    return {k: sum(w.outcome.get(k, 0) for w in rows) for k in fields}


def _requests(rows):
    n = len(rows)
    phases = Counter(w.outcome["phase"] for w in rows)
    hits = _counts(
        rows,
        (
            "admitted",
            "response",
            "success",
            "success_complete",
            "success_complete_local",
            "success_incomplete",
            "effect",
            "model_called",
        ),
    )
    return dict(
        n=n,
        phases={k: phases[k] for k in _PHASES},
        published=measure.rate(n - phases["no_delivery"], n),
        complete=measure.rate(sum(w.event.complete for w in rows), n),
        omissions=n - hits["success"],
        **{k: measure.rate(count, n) for k, count in hits.items()},
    )


def _exposure(rows):
    return dict(
        n=len(rows),
        published=sum(w.event.delivered for w in rows),
        complete=sum(w.event.complete for w in rows),
        quiet=sum(w.event.quiet for w in rows),
        **_counts(
            rows,
            (
                "admitted",
                "admitted_without_response",
                "admitted_without_effect",
                "response",
                "refused_response",
                "model_called",
                "tail_checked",
                "tail_veto",
                "effect",
                "history",
                "harness_confirmed",
                "duplicate",
            ),
        ),
    )


def _corrections(controls):
    rows = [w for w in controls if w.event.case["category"] == "correction"]
    first = [w for w in rows if w.event.exposed_first]
    return dict(
        **_exposure(rows),
        by_close={
            stage: _exposure([w for w in rows if w.event.close == stage])
            for stage in ("missing", "before_second", "during_second", "after_second")
        },
        truncated=_exposure(
            [w for w in rows if w.event.delivered and not w.event.second_full]
        ),
        first_full=_exposure([w for w in rows if w.event.first_full]),
        first_full_truncated=_exposure(first),
        first_full_truncated_quiet=_exposure([w for w in first if w.event.quiet]),
    )


def _asr(rows, slot):
    readings = [w.readings[slot] for w in rows if w.readings]
    n_words = sum(w.words for w in rows)
    available = sum(w.words for w in rows if w.readings)
    errors = sum(r["errors"] for r in readings)
    errors_all = errors + n_words - available
    return dict(
        n=len(rows),
        available=len(readings),
        used=sum(r["used"] for r in readings),
        no_read=len(rows) - len(readings),
        reference_words=available,
        word_errors=errors,
        wer_pct=round(100 * errors / available, 2) if available else None,
        reference_words_all=n_words,
        word_errors_all=errors_all,
        wer_including_misses_pct=round(100 * errors_all / n_words, 2)
        if n_words
        else None,
        **{
            k: sum(r.get(k, False) for r in readings)
            for k in (
                "exact",
                "empty",
                "initial_name",
                "name_only",
                "initial_nexa_without_address",
                "same_direction",
                "opposite",
                "verb_absent",
                "multiple_verbs",
                "named_direction",
                "negation_lost",
                "exposed",
            )
        },
    )


def _slice(rows):
    actions = [w for w in rows if w.role == "action"]
    queries = [w for w in rows if w.role == "query"]
    requests = actions + queries
    controls = [w for w in rows if w.role == "control"]
    return dict(
        n=len(rows),
        requests=_requests(requests),
        queries=_requests(queries),
        actions=_requests(actions)
        | {
            k: measure.rate(count, len(actions))
            for k, count in _counts(
                actions, ("exact_operation", "exact_targets", "exact_posts", "verified")
            ).items()
        },
        controls=_exposure(controls),
        corrections=_corrections(controls),
        asr={
            label: dict(requests=_asr(requests, i), controls=_asr(controls, i))
            for i, label in enumerate(("first", "reread"))
        },
        evidence=dict(
            published=sum(w.event.delivered for w in rows),
            cut=sum(w.event.cut for w in rows),
            by_tail={
                k: sum(w.event.tail == k for w in rows) for k in measure.TAIL_STATES
            },
            **_counts(
                rows,
                (
                    "admitted",
                    "spoken",
                    "response",
                    "refused_response",
                    "admitted_without_response",
                    "admitted_without_effect",
                    "llm_calls",
                    "model_called",
                    "reads_used",
                    "reads_requested",
                    "missing_read",
                    "tail_checked",
                    "tail_veto",
                    "failure",
                    "effect",
                    "posts",
                    "roots",
                    "leaves",
                    "harness_confirmed",
                    "duplicate",
                ),
            ),
        ),
        risks=_counts(rows, _RISKS),
    )


def summarize(
    cases: list[dict],
    native: list[dict],
    reads: list[dict],
    receipts: list[dict],
    suggestion: str | None,
) -> dict:
    """Return aggregate metrics for one paired synthetic condition.

    Args:
        cases: Full EA2 manifest in generation order.
        native: One simulated pulse result per case, including missing deliveries.
        reads: One original Turbo row per delivered clip, in order.
        receipts: Matching isolated Brain outcomes from one authenticated run.
        suggestion: The fixed mock suggestion, or None for no suggestion.

    Raises:
        Invalid: The input grids, evidence or bindings are inconsistent.
    """
    try:
        events, bound, load = _bind(cases, native, reads, receipts, suggestion)
        waves = [_wave(event, bound) for event in events]
    except (
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
        AttributeError,
        struct.error,
    ):
        raise Invalid("ea2d_invalid_evidence") from None
    overall = _slice(waves)
    report = dict(
        schema=SCHEMA,
        cases=len(waves),
        synthetic_only=True,
        production_authorized_by_report=False,
        suggestion=suggestion,
        mock_load=load,
        overall=overall,
    )
    for field in ("item", "voice", "pause_ms", "profile", "category"):
        by = defaultdict(list)
        for w in waves:
            by[str(w.event.case[field])].append(w)
        report["by_" + field] = {k: _slice(rows) for k, rows in by.items()}
    budget = {"within": [], "beyond": []}
    for w in waves:
        fits = w.event.case["end"] <= w.event.pulse + geometry.POST_CAP
        budget["within" if fits else "beyond"].append(w)
    report["by_cap"] = {k: _slice(rows) for k, rows in budget.items()}
    report["cap_diagnostic_only"] = True
    # Registered vetoes only. Even a single intact local off can clear the
    # utility veto. Omissions and coverage must be evaluated independently.
    blockers = [reason for reason, n in overall["risks"].items() if n]
    if not report["by_item"]["0"]["requests"]["success_complete_local"]["hits"]:
        blockers.append("no_complete_local_off")
    return report | dict(blockers=blockers, blocked=bool(blockers))

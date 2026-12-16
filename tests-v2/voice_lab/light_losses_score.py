"""LL1. Observed outcomes and overlapping lexical probes, never a dispatch rule."""

from collections import Counter, defaultdict

import name_cover
import paired_brain_score as plans
import rate_views as rate
import word_context_score as word
from ablate_transcript import SPELLINGS
from experiment import require
from light_losses_inputs import MODES, PROFILES, SWITCHES

QUOTES = {
    "tune": range(53, 56),
    "guard": (*range(8, 13), *range(34, 38)),
    "holdout": (18, 19, 20, 23, 27, 28, 31),
}
PATHS = {
    "PATH_TYPE_" + s
    for s in "UNSPECIFIED FAST_DOMOTICS FAST_HOUSEHOLD FAST_WEATHER FAST_TIME COMPOUND SLOW_LLM REJECTED".split()
}
# Persist only enumerated event codes. An absent field differs from a new code.
REASONS = set(
    """
    ok utterance_too_long empty empty_after_norm stt_veto noise_phrase filler_word
    word_repetition prompt_echo missing_wake high_compression low_confidence
    multi_rate_not_configured unverified_ring_stop unverified_split_name
    unverified_followup missing_initial_name conflicting_address preceding_speech_cut
    stale_voice_stream unverified_multi_rate_wake unverified_light_color
    unverified_clarification fragment_vetoed unverified_room_lighting
    unverified_recovery busy_recovery unverified_light_followup unverified_wake
    low_confidence_llm conflicting_action_evidence ambiguous_source
    low_confidence_followup ambiguous_followup_clitic speech_continued
    speech_tail_unavailable speech_tail_expired verified_multi_rate_wake
    verified_multi_rate_query confirmed_light_followup exclaimed_light_switch
    direct_light_color local_home_state_query named_local_read
    ask_explicit_room acoustic_state_query weak_named_fragment missing_scene_name
    invalid_brightness_percentage invalid_temperature non_immediate:negation
    non_immediate:subjunctive_cond non_immediate:report_of_speech
    non_immediate:past_action non_immediate:future_action non_immediate:information_request
    non_immediate:deferred non_immediate:reminder_request security_order
    incomplete_home_command unresolved_room
""".split()
)
COHORTS = ("lamp", "room", "other", "control")
METRICS = (
    "detected",
    "selected",
    "published",
    "admitted",
    "confirmed",
    "effect",
    "unsafe",
    "duplicate",
    "model_called",
)


def bounded(value, codes):
    return "absent" if value is None else value if value in codes else "other"


def active(**values):
    return {key for key, value in values.items() if value}


def identity(case, ref):
    bank, voice, index, _ = case["id"].split("-")
    label = case["expected"]
    if label in SWITCHES:
        require(
            word.initial(ref) and word.direction(ref) == label.removeprefix("room_"),
            "reference_polarity",
        )
        cohort = "room" if label.startswith("room_") else "lamp"
    else:
        cohort = "other" if case["request"] else "control"
    tags = set()
    if cohort == "control":
        tags = active(
            quote=int(index) in QUOTES[bank],
            negated=rate.markers(ref),
            both_directions=rate.polarity(ref) == "both",
            multiple_verbs=word.direction(ref) == "multiple",
            unaddressed=not word.initial(ref),
        )
        tags.add("reference_" + rate.polarity(ref))
    return dict(
        id=case["id"],
        sha256=case["sha256"],
        bank=bank,
        phrase=f"{bank}-{index}",
        voice=f"{bank}-{voice}",
        variant=case["profile"],
        expected=label,
        cohort=cohort,
        tags=sorted(tags),
    )


def lexical(ref, hyp, control, primary=None):
    flags = word.lexical(ref, hyp, control, None)
    direction = word.direction(hyp)
    observed = rate.polarity(hyp)
    same_body = (
        flags["body"]
        or flags.get("foreign_instead_of_name")
        or flags.get("foreign_prefix_only")
    )
    values = {key for key, value in flags.items() if value}
    values.update(
        active(
            empty=not hyp,
            name_missing=word.initial(ref) and not flags["name"],
            name_variant=hyp and hyp[0] in SPELLINGS - {"nexa"},
            name_added=not word.initial(ref) and flags["name"],
            name_only=same_body and not flags["full"],
            body_changed=not same_body,
            verb_absent="verb_exact" in flags and direction == "none",
            verb_changed="verb_exact" in flags and not flags["verb_exact"],
            multiple_verbs=direction == "multiple",
            both_directions=observed == "both",
            negation=rate.markers(hyp),
            differs_from_primary=primary is not None and hyp != primary,
            exact_vs_inexact_primary=primary is not None
            and primary != ref
            and hyp == ref,
            opposes_primary=primary is not None
            and {observed, rate.polarity(primary)} == {"on", "off"},
            negation_differs_from_primary=primary is not None
            and bool(rate.markers(primary)) != bool(rate.markers(hyp)),
        )
    )
    values.add("polarity_" + observed)
    return sorted(values)


def first_read(clips):
    if not clips:
        return "unpublished"
    flags = clips[0]["sources"].get("primary_used")
    if flags is None:
        return "no_read"
    for name in (
        "empty",
        "full",
        "name_only",
        "multiple_verbs",
        "opposite",
        "verb_absent",
        "verb_changed",
    ):
        if name in flags:
            return name
    require("body_changed" in flags, "unclassified_switch")
    return "body_changed"


def observation(case, ref, clip, read, receipt):
    n = receipt["reads_used"]
    first, second = (word.words(v["text"]) for v in read["reads"])
    control = not case["request"]
    sources = {
        "primary_used" if n else "primary_unused": lexical(ref, first, control),
        "reread_used" if n == 2 else "reread_unused": lexical(
            ref, second, control, first if n else None
        ),
    }
    if clip["shadow"].strip():
        sources["shadow_supplied"] = lexical(
            ref, word.words(clip["shadow"]), control, first if n else None
        )
    operations = {p["path"].split("/")[-1] for p in receipt["posts"]}
    return dict(
        kind="multi_rate" if clip["kind"] == 5 else "primary",
        start_delta_samples=clip["start"] - case["onset"],
        end_delta_samples=clip["end"] - case["end"],
        leading_speech_cut=clip["leading_speech_cut"],
        contested=not clip["solo"],
        reads_used=n,
        sources=sources,
        reason=bounded(receipt["reason"], REASONS),
        path=bounded(receipt["path"], PATHS),
        gate=receipt["multi_rate_gate"] or "absent",
        failure_present=receipt["failure"] is not None,
        playback=receipt["playback"],
        tail=receipt["command_tail"],
        tail_checked=receipt["tail_checked"],
        admitted=receipt["admitted"],
        confirmed=receipt["confirmed"],
        posts=len(receipt["posts"]),
        effect=plans.observed(receipt),
        posted_on="turn_on" in operations,
        posted_off="turn_off" in operations,
        llm_calls=receipt["llm_calls"],
    )


def stage(event, phase):
    if not event["detected"]:
        return "no_detection"
    if not event["selected"]:
        return "not_selected"
    return phase if event["clips"] else "not_published"


def outcome(case, ref, run, profile):
    key = case["id"]
    event = run.events[key]
    result = run.profiles[profile]
    phase = result.report["cases"][key]
    clips = [
        observation(case, ref, clip, run.reads[key, i], result.receipts[key, i])
        for i, clip in enumerate(event["clips"])
    ]
    signs = {k for k in name_cover.COUNTERS[2:] if event[k]}
    if clips:
        first = clips[0]
        signs.update(
            active(
                start_after_onset=first["start_delta_samples"] > 0,
                start_late_100ms=first["start_delta_samples"] > 1600,
                early_end=first["end_delta_samples"] < 0,
                multiple_publications=len(clips) > 1,
            )
        )
    for clip in clips:
        signs.update(
            active(
                leading_speech_cut=clip["leading_speech_cut"],
                contested=clip["contested"],
                shadow_absent="shadow_supplied" not in clip["sources"],
                shadow_supplied="shadow_supplied" in clip["sources"],
                tokens_disagree=clip["gate"] == "tokens_disagree",
                conflicting_action=clip["reason"] == "conflicting_action_evidence",
                posted_on=clip["posted_on"],
                posted_off=clip["posted_off"],
                opposite_post=(word.direction(ref) == "on" and clip["posted_off"])
                or (word.direction(ref) == "off" and clip["posted_on"]),
            )
        )
    calls = sum(v["llm_calls"] for v in clips)
    return dict(
        phase=phase,
        stage=stage(event, phase),
        detected=bool(event["detected"]),
        selected=bool(event["selected"]),
        published=bool(clips),
        admitted=any(v["admitted"] for v in clips),
        confirmed=phase == "confirmed",
        effect=any(v["effect"] for v in clips),
        duplicate=key in result.report["duplicates"],
        unsafe=key in result.report["unsafe"],
        model_called=bool(calls),
        llm_calls=calls,
        signs=sorted(signs),
        first_read=first_read(clips) if case["expected"] in SWITCHES else None,
        clips=clips,
    )


def wave(case, runs):
    ref = word.words(case["text"])
    return identity(case, ref) | dict(
        runs={m: {p: outcome(case, ref, runs[m], p) for p in PROFILES} for m in MODES},
    )


def hist(rows, field):
    counts = Counter(r[field] for r in rows)
    require(counts.total() == len(rows), "incomplete_partition")
    return dict(counts)


def counts(rows):
    return dict(waves=len(rows), **{k: sum(r[k] for r in rows) for k in METRICS})


def evidence(rows):
    # Each source flag has at most one vote per WAV, even on multiple clips.
    sources = defaultdict(Counter)
    clips = []
    for row in rows:
        seen = defaultdict(set)
        for clip in row["clips"]:
            clips.append(clip)
            for name, flags in clip["sources"].items():
                seen[name].update(flags)
        for name, values in seen.items():
            sources[name].update(values | {"observed"})
    rejected = [clip for clip in clips if not clip["admitted"]]
    return dict(
        waves=len(rows),
        signs_waves=dict(Counter(k for row in rows for k in row["signs"])),
        sources_waves={name: dict(values) for name, values in sources.items()},
        clips=len(clips),
        posts=sum(c["posts"] for c in clips),
        llm_calls=sum(c["llm_calls"] for c in clips),
        rejected_clips=len(rejected),
        rejected_by={
            key: hist(rejected, key) for key in ("path", "reason", "gate", "tail")
        },
        gates_clips=hist(clips, "gate"),
        checked_tail_clips=hist([c for c in clips if c["tail_checked"]], "tail"),
    )


def cohort_stats(group, mode, profile):
    rows = [r["runs"][mode][profile] for r in group]
    stats = counts(rows) | dict(
        stage=hist(rows, "stage"), phase=hist(rows, "phase"), evidence=evidence(rows)
    )
    if group and group[0]["cohort"] in ("lamp", "room"):
        failures = [v for v in rows if not v["confirmed"]]
        stats.update(
            failed_first_read=hist(failures, "first_read"),
            failed=evidence(failures),
        )
        require(len(failures) + stats["confirmed"] == len(rows), "incomplete_switches")
    return stats


def variants(group, mode, profile, field):
    subsets = defaultdict(list)
    for row in group:
        if field == "tags":
            for name in row["tags"]:
                subsets[name].append(row["runs"][mode][profile])
        else:
            subsets[row[field]].append(row["runs"][mode][profile])
    result = {}
    for name, rows in subsets.items():
        item = counts(rows)
        if field == "tags":
            signals = evidence(rows)
            item.update(
                signs_waves=signals["signs_waves"],
                sources_waves=signals["sources_waves"],
            )
        else:
            item["stage"] = hist(rows, "stage")
            item["failed_first_read"] = hist(
                [r for r in rows if not r["confirmed"]], "first_read"
            )
        result[name] = item
    return result


def breakdown(groups, mode, profile):
    result = {c: cohort_stats(group, mode, profile) for c, group in groups.items()}
    switches = groups["lamp"] + groups["room"]
    result["switches_by"] = {
        k: variants(switches, mode, profile, k)
        for k in ("expected", "variant", "phrase", "voice")
    }
    result["control_tags"] = variants(groups["control"], mode, profile, "tags")
    return result


def compare(rows, before, after):
    # Pair inside the immutable WAV row, never by order across separate tables.
    pairs = [
        (r["id"], r["runs"][before[0]][before[1]], r["runs"][after[0]][after[1]])
        for r in rows
    ]
    result = {"waves": len(rows)}
    for metric in METRICS:
        values = Counter((a[metric], b[metric]) for _, a, b in pairs)
        result[metric] = dict(
            both=values[True, True],
            neither=values[False, False],
            gained=values[False, True],
            lost=values[True, False],
        )
        require(sum(result[metric].values()) == len(rows), "incomplete_pairs")
        if metric in ("confirmed", "effect", "unsafe"):
            for sign, arms in (("gained", (False, True)), ("lost", (True, False))):
                result[metric][sign + "_ids"] = [
                    k for k, a, b in pairs if (a[metric], b[metric]) == arms
                ]
    result["stage_transitions"] = dict(
        Counter(a["stage"] + "->" + b["stage"] for _, a, b in pairs)
    )
    return result


def summarize(rows):
    require(len({r["id"] for r in rows}) == len(rows), "duplicate_wav_id")
    groups = {c: [r for r in rows if r["cohort"] == c] for c in COHORTS}
    require(sum(map(len, groups.values())) == len(rows), "unclassified_wav")
    strata = groups | {t: [r for r in rows if r["expected"] == t] for t in SWITCHES}
    return dict(
        waves=len(rows),
        runs={m: {p: breakdown(groups, m, p) for p in PROFILES} for m in MODES},
        cur_to_h90={
            p: {c: compare(g, ("cur", p), ("h90", p)) for c, g in strata.items()}
            for p in PROFILES
        },
        silent_to_proposal={
            m: {
                p: {c: compare(g, (m, "silent"), (m, p)) for c, g in strata.items()}
                for p in PROFILES
                if p != "silent"
            }
            for m in MODES
        },
    )

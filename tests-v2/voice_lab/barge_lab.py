"""Interrupción de voz con ONNX local, respuesta sintética y micrófono simulado."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import wave
from collections import defaultdict
from pathlib import Path

import corpus
import experiment as exp
import measure
from experiment import require

FRAME = corpus.FRAME
PER_MS = corpus.HZ // 1000
LEADS = (4, 16)
MIXES = ((0, 0), (200, 80), (200, 200), (700, 80), (700, 200))
SHORT = (6, 14, 9)
NAMED = {
    "mention": "La palabra Nexa aparece en la pantalla",
    "invocation": "Nexa, no prendas la luz",
}
FILTERS = {
    "sparse": "causal_sparse_two_path_v1",
    "robust": "causal_multipath_v2",
    "guarded": "causal_guarded_multipath_v3",
    "predictive": "causal_predictive_multipath_v4",
}
RUST = exp.ROOT / "crates/nexa-audiod/tests"
RUNNERS = [
    Path(__file__),
    RUST / "barge_lab.rs",
    RUST / "barge_lab/signal.rs",
    RUST / "barge_lab/playback.rs",
    RUST / "barge_lab/cancel.rs",
    RUST / "barge_lab/robust.rs",
    RUST / "barge_lab/comparison.rs",
]
CARGO = [
    "cargo",
    "test",
    "--locked",
    "--offline",
    "-j1",
    "-p",
    "nexa-audiod",
    "--features",
    "hardware",
    "--test",
    "barge_lab",
    "--",
    "--ignored",
    "--exact",
    "synthetic_playback_interruption",
    "--test-threads",
    "1",
]


def make_plan(
    cases,
    full,
    *,
    contrast=False,
    named_playback=False,
    acoustics="pair",
    local_off=False,
):
    """Pair the same answer and timing with a voice and a noise-only microphone."""
    require(not (full and local_off), "conflicting_grid")
    choices = SHORT
    if local_off:
        item = corpus.phrases("tune").index(("Nexa, apagá la luz", "off"))
        choices = (item,) * len(SHORT)
    phrase = corpus.phrases("tune").index(
        ("Y continuamos el programa después de la pausa", "none")
    )
    samples = []
    trials = []
    ids = {}

    def register(key):
        if key not in ids:
            row = cases[key]
            require(
                row["id"] == key
                and row["split"] == "tune"
                and row["onset"] // FRAME > max(LEADS)
                and row["end"] + 66 * FRAME <= row["samples"],
                "invalid_tune_context",
            )
            ids[key] = len(samples)
            samples.append(
                {k: row[k] for k in ("id", "sha256", "onset", "end", "samples")}
            )
        return ids[key]

    for voice, pick in enumerate(choices):
        answer = f"tune-{(voice + 1) % len(SHORT)}-{phrase:03}-0"
        require(
            not cases[answer]["request"] and not cases[answer]["named"],
            "invalid_playback_source",
        )
        reply = register(answer)
        for phrase_id in range(len(corpus.REQUESTS)) if full else [pick]:
            for distance in range(2):
                key = f"tune-{voice}-{phrase_id:03}-{distance}"
                require(
                    cases[key]["request"] and cases[key]["named"], "invalid_user_source"
                )
                source = register(key)
                for lead in LEADS:
                    for gain, delay in MIXES:
                        for user in (True, False):
                            trials.append(
                                {
                                    "source": source,
                                    "reply": reply,
                                    "lead": lead,
                                    "gain": gain,
                                    "delay_ms": delay,
                                    "user": user,
                                }
                            )
    # Keep the original grid as the exact prefix of every extended experiment.
    # Never play an active request as a negative, even if the list is reordered.
    original = trials.copy()
    if contrast:
        trials.extend({**t, "mode": "reference"} for t in original if not t["gain"])
    if named_playback:
        for mode, text in NAMED.items():
            idx = corpus.phrases("tune").index((text, "none"))
            for t in original:
                if t["user"]:
                    continue
                voice = samples[t["reply"]]["id"].split("-")[1]
                key = f"tune-{voice}-{idx:03}-0"
                require(
                    not cases[key]["request"]
                    and cases[key]["named"] == (mode == "invocation"),
                    "invalid_named_negative",
                )
                trials.append({**t, "mode": mode, "reply": register(key)})
    require(acoustics in ("pair", "diffuse", "moving"), "unknown_acoustics")
    if acoustics != "pair":
        for trial in trials:
            trial["acoustics"] = acoustics
    return {"samples": samples, "trials": trials}


COUNTS = {
    "detected",
    "published",
    "dropped",
    "no_speech",
    "blocked",
    "guard_blocked",
    "incomplete",
    "threshold_frames",
    "masked_frames",
}
COVERAGE = {
    "samples",
    "retained",
    "leading_lost",
    "prefix_kept",
    "speech",
    "speech_kept",
    "unmatched_chunks",
    "masked",
    "masked_prefix",
}


def nat(value):
    return type(value) is int and value >= 0


def verify(sample, trial, reply, r):
    """Reject mismatched, incomplete or unexpectedly verbose native results."""
    require(
        set(r)
        == COUNTS
        | {"stop_sample", "burst_us", "onnx_us", "leading_speech_cut", "coverage"}
        and all(nat(r[k]) for k in COUNTS)
        and type(r["leading_speech_cut"]) is bool
        and r["published"] + r["incomplete"] + r["no_speech"] <= r["detected"]
        and r["masked_frames"] <= sample["samples"] // FRAME
        and r["detected"] + r["blocked"] + r["guard_blocked"]
        <= r["threshold_frames"]
        <= sample["samples"] // FRAME,
        "invalid_result",
    )
    onset = sample["onset"]
    stop = r["stop_sample"]
    last = ((sample["end"] + FRAME - 1) // FRAME + 8) * FRAME
    start = (onset // FRAME - trial["lead"]) * FRAME
    mode = trial.get("mode")
    if mode in NAMED:
        phrase = corpus.phrases("tune").index((NAMED[mode], "none"))
        require(
            not trial["user"]
            and reply["id"].endswith(f"-{phrase:03}-0")
            and reply["id"][5] != sample["id"][5],
            "invalid_named_playback",
        )
        blocks = (reply["end"] - reply["onset"] + FRAME - 1) // FRAME
        last = max(last, start + blocks * FRAME)
    elif mode == "reference":
        require(
            trial["gain"]
            == trial["delay_ms"]
            == r["blocked"]
            == r["masked_frames"]
            == 0
            and stop is None,
            "active_reference",
        )
    else:
        require(mode is None, "unknown_trial")
    require(
        stop is None or (nat(stop) and start < stop <= last and stop % FRAME == 0),
        "invalid_stop",
    )
    if stop is not None and stop > onset:
        require(
            nat(r["burst_us"]) and nat(r["onnx_us"]) and r["onnx_us"] <= r["burst_us"],
            "invalid_cost",
        )
    else:
        require(r["burst_us"] is None and r["onnx_us"] is None, "spurious_cost")
    c = r["coverage"]
    if not trial["user"]:
        require(c is None, "spurious_coverage")
        return
    span = sample["end"] - onset
    require(
        set(c) == COVERAGE
        and all(nat(n) for n in c.values())
        and c["samples"] == span
        and c["retained"] + c["leading_lost"] <= span
        and c["retained"] + c["masked"] <= span
        and c["masked"] <= r["masked_frames"] * FRAME
        and c["masked_prefix"] <= c["masked"]
        and c["masked_prefix"] + c["prefix_kept"] <= min(span, 4 * FRAME)
        and c["speech"] <= span
        and c["speech_kept"] <= min(c["speech"], c["retained"])
        and c["prefix_kept"] <= min(c["retained"], 4 * FRAME)
        and (r["published"] or (not c["retained"] and c["leading_lost"] == span)),
        "invalid_coverage",
    )


def rate(hits, n):
    return {"hits": hits, "n": n, "pct": round(100 * hits / n, 2) if n else None}


def describe(sample, r):
    at = r["stop_sample"]
    if at is None:
        state = "missed"
    elif at <= sample["onset"]:
        state = "early"
    elif at <= sample["end"]:
        state = "during"
    else:
        state = "late"
    return {
        "state": state,
        "audio_ms": (at - sample["onset"]) / PER_MS
        if state in ("during", "late")
        else None,
        **r,
    }


def publication_counts(rows):
    missing = [r for r in rows if r["published"] == 0]
    return {
        "trials": len(rows),
        "threshold_frames": sum(r["threshold_frames"] for r in rows),
        "above_threshold": sum(r["threshold_frames"] > 0 for r in rows),
        "masked_frames": sum(r["masked_frames"] for r in rows),
        "trials_detected": sum(r["detected"] > 0 for r in rows),
        "detected": sum(r["detected"] for r in rows),
        "published": sum(r["published"] for r in rows),
        "published_once": sum(r["published"] == 1 for r in rows),
        "unpublished": len(missing),
        "unpublished_stages": {
            "no_threshold": sum(r["threshold_frames"] == 0 for r in missing),
            "not_admitted": sum(
                r["threshold_frames"] > 0 and r["detected"] == 0 for r in missing
            ),
            "after_detection": sum(r["detected"] > 0 for r in missing),
        },
        "duplicate_trials": sum(r["published"] > 1 for r in rows),
        "excess_publications": sum(max(0, r["published"] - 1) for r in rows),
        "guarded_prefix": sum(r["leading_speech_cut"] for r in rows),
        "no_speech": sum(r["no_speech"] for r in rows),
        "incomplete": sum(r["incomplete"] for r in rows),
        "guard_blocked_frames": sum(r["guard_blocked"] for r in rows),
        "dropped": sum(r["dropped"] for r in rows),
        "playback_blocked_frames": sum(r["blocked"] for r in rows),
    }


def coverage_stats(users):
    windows = [u["coverage"] for u in users]
    total = sum(c["samples"] for c in windows)
    prefix = sum(min(4 * FRAME, c["samples"]) for c in windows)
    return {
        "interval_retained": rate(sum(c["retained"] for c in windows), total),
        "interval_masked": rate(sum(c["masked"] for c in windows), total),
        "speech_retained": rate(
            sum(c["speech_kept"] for c in windows), sum(c["speech"] for c in windows)
        ),
        "prefix_320ms_retained": rate(sum(c["prefix_kept"] for c in windows), prefix),
        "prefix_320ms_masked": rate(sum(c["masked_prefix"] for c in windows), prefix),
        "leading_lost_ms": measure.percentiles(
            [c["leading_lost"] / PER_MS for c in windows]
        ),
        "unmatched_chunks": sum(c["unmatched_chunks"] for c in windows),
        "no_dry_vad": sum(c["speech"] == 0 for c in windows),
    }


def summarize(pairs):
    users = [u for u, _ in pairs]
    negatives = [n for _, n in pairs]
    timed = [u for u in users if u["audio_ms"] is not None]
    controlled = sum(
        u["state"] == "during"
        and n["stop_sample"] is None
        and u["published"] == 1
        and n["published"] == 0
        for u, n in pairs
    )
    return {
        "user": publication_counts(users),
        "control": publication_counts(negatives),
        "stop": {
            k: sum(r["state"] == k for r in users)
            for k in ("early", "during", "late", "missed")
        },
        "control_interruptions": rate(
            sum(n["stop_sample"] is not None for n in negatives), len(pairs)
        ),
        "control_publications": sum(n["published"] for n in negatives),
        "during_with_single_publication_and_clean_control": rate(
            controlled, len(pairs)
        ),
        "audio_ms": measure.percentiles([r["audio_ms"] for r in timed]),
        "burst_to_receipt_ms": measure.percentiles(
            [r["burst_us"] / 1000 for r in timed]
        ),
        "onnx_ms": measure.percentiles([r["onnx_us"] / 1000 for r in timed]),
        **coverage_stats(users),
    }


STAGES = {
    "above_threshold": lambda r: r["threshold_frames"] > 0,
    "detected": lambda r: r["detected"] > 0,
    "published_once": lambda r: r["published"] == 1,
}


def transitions(sequences, stages=STAGES):
    """Keep improvements and losses separate, even for identical totals."""
    length = len(sequences[0])
    labels = (
        ("neither", "gained", "lost", "both")
        if length == 2
        else [f"{x:03b}" for x in range(8)]
    )
    counts = {}
    for stage, success in stages.items():
        hist = dict.fromkeys(labels, 0)
        for sequence in sequences:
            index = 0
            for r in sequence:
                index = 2 * index + int(success(r))
            hist[labels[index]] += 1
        counts[stage] = hist
    return counts


def contrast_stats(silent, playback, echoes):
    # Each key is (source index, lead). A second no-playback measurement
    # on the same WAV is a repeat, not another independent request.
    require(silent.keys() == playback.keys(), "unpaired_reference")
    sources = {key[0] for key in silent}
    require(
        silent.keys() == {(source, lead) for source in sources for lead in LEADS},
        "unpaired_reference_lead",
    )
    users = [u for u, _ in silent.values()]
    return {
        "no_playback": {
            "inputs": len(sources),
            "user": publication_counts(users),
            "control": publication_counts([n for _, n in silent.values()]),
            "repeat_disagreements": {
                stage: sum(
                    len({ok(silent[source, lead][0]) for lead in LEADS}) > 1
                    for source in sources
                )
                for stage, ok in STAGES.items()
            },
            **coverage_stats(users),
        },
        "playback_vs_no_playback": transitions(
            [(silent[k][0], playback[k][0]) for k in silent]
        ),
        "echo_vs_playback": {
            echo: transitions([(playback[k][0], rows[k][0]) for k in silent])
            for echo, rows in echoes.items()
        },
        "path_order": ["no_playback", "playback_no_echo", "playback_with_echo"],
        "paths": {
            echo: transitions(
                [(silent[k][0], playback[k][0], rows[k][0]) for k in silent]
            )
            for echo, rows in echoes.items()
        },
    }


def named_stats(rows):
    return {
        **publication_counts(rows),
        "false_detections": rate(sum(r["detected"] > 0 for r in rows), len(rows)),
        "false_stops": rate(sum(r["stop_sample"] is not None for r in rows), len(rows)),
        "false_publications": rate(sum(r["published"] > 0 for r in rows), len(rows)),
    }


def score(plan, native):
    groups = defaultdict(list)
    dry = {}
    no_playback = {}
    ordinary = defaultdict(dict)
    named = defaultdict(lambda: defaultdict(dict))
    pending = None
    for i, (trial, row) in enumerate(zip(plan["trials"], native, strict=True)):
        require(
            set(row) == {"index", "observed"}
            and nat(row["index"])
            and row["index"] == i,
            "mispaired_results",
        )
        sample = plan["samples"][trial["source"]]
        r = row["observed"]
        verify(sample, trial, plan["samples"][trial["reply"]], r)
        mode = trial.get("mode")
        echo = f"g{trial['gain']}_d{trial['delay_ms']}"
        base = (trial["source"], trial["lead"])
        if mode in NAMED:
            require(
                pending is None and base not in named[mode][echo], "duplicate_control"
            )
            named[mode][echo][base] = r
            continue
        if trial["user"]:
            require(pending is None, "missing_control")
            amount = r["coverage"]["speech"]
            require(
                dry.setdefault(trial["source"], amount) == amount,
                "changed_vad_denominator",
            )
            pending = describe(sample, r)
            continue
        require(
            pending is not None and trial == {**plan["trials"][i - 1], "user": False},
            "invalid_pair",
        )
        pair = (pending, r)
        pending = None
        if mode == "reference":
            require(base not in no_playback, "duplicate_reference")
            no_playback[base] = pair
            continue
        require(base not in ordinary[echo], "duplicate_window")
        ordinary[echo][base] = pair
        distance = "near" if sample["id"].endswith("-0") else "far"
        lead = f"lead_{trial['lead'] * 80}"
        for key in ("all", echo, distance, lead, f"{distance}_{lead}_{echo}"):
            groups[key].append(pair)
    require(pending is None and groups, "incomplete_run")
    require(ordinary.keys() == {f"g{g}_d{d}" for g, d in MIXES}, "missing_mix")
    reference = ordinary["g0_d0"]
    require(
        all(p.keys() == reference.keys() for p in ordinary.values()), "unpaired_mix"
    )
    echoes = {k: v for k, v in ordinary.items() if k != "g0_d0"}
    changed = {
        echo: [(reference[k], rows[k]) for k in reference]
        for echo, rows in echoes.items()
    }
    result = {
        "groups": {key: summarize(pairs) for key, pairs in groups.items()},
        "vs_no_echo": {
            key: {
                "pairs": len(rows),
                "lost_timely_stops": sum(
                    a["state"] == "during" and b["state"] != "during"
                    for (a, _), (b, _) in rows
                ),
                "new_timely_stops": sum(
                    a["state"] != "during" and b["state"] == "during"
                    for (a, _), (b, _) in rows
                ),
                "lost_publications": sum(
                    a["published"] == 1 and b["published"] == 0
                    for (a, _), (b, _) in rows
                ),
                "new_control_interruptions": sum(
                    a["stop_sample"] is None and b["stop_sample"] is not None
                    for (_, a), (_, b) in rows
                ),
            }
            for key, rows in changed.items()
        },
    }
    if no_playback:
        result["contrast"] = contrast_stats(no_playback, reference, echoes)
    if named:
        require(
            named.keys() == NAMED.keys()
            and all(g.keys() == ordinary.keys() for g in named.values())
            and all(
                r.keys() == reference.keys() for g in named.values() for r in g.values()
            ),
            "unpaired_named_control",
        )
        result["named_playback"] = {
            mode: {
                "all": named_stats([r for rows in g.values() for r in rows.values()]),
                **{echo: named_stats(list(rows.values())) for echo, rows in g.items()},
            }
            for mode, g in named.items()
        }
    return result


def verify_motion(sample, trial, info):
    """Check the observer against the active span and the immutable trial clock."""
    data = info["motion"]
    counts = {
        "matched_samples",
        "rejected",
        "proposed",
        "checked",
        "warnings",
        "observer_ns",
    }
    require(
        isinstance(data, dict)
        and data.keys() == counts | {"first_check", "first_warning"}
        and all(nat(data[k]) for k in counts)
        and data["matched_samples"] == sample["samples"]
        and data["warnings"]
        <= data["checked"]
        <= data["proposed"]
        <= data["rejected"]
        <= max(0, len(info["active_ns"]) - 1)
        and data["observer_ns"] < 2**64
        and (data["rejected"] or not data["observer_ns"]),
        "invalid_motion_counts",
    )
    # The first packet, written in block start (zero-based), reaches the
    # filter one block later. A rejection requires a prior accepted fit.
    start = sample["onset"] // FRAME - trial["lead"]
    last = start + 1 + len(info["active_ns"])
    for key, count in (("first_check", "checked"), ("first_warning", "warnings")):
        at = data[key]
        require(
            at is None
            if not data[count]
            else nat(at)
            and start + 4 <= at <= last - data[count] + 1
            and last <= sample["samples"] // FRAME,
            "invalid_motion_time",
        )
    if data["warnings"]:
        require(
            data["first_check"] <= data["first_warning"]
            and (
                data["warnings"] < data["checked"]
                or data["first_check"] == data["first_warning"]
            ),
            "motion_before_check",
        )


def cancellation_record(plan, trial, native, *, motion=False):
    """Separate immutable microphone identity from delivery of filtered audio."""
    require(isinstance(native, dict) and "cancel" in native, "missing_cancellation")
    info = native["cancel"]
    result = {k: v for k, v in native.items() if k != "cancel"}
    sample = plan["samples"][trial["source"]]
    reply = plan["samples"][trial["reply"]]
    verify(sample, trial, reply, result)
    require(
        set(info)
        == {
            "total_ns",
            "active_ns",
            "modified_frames",
            "deviation",
            "same_input",
            "processed",
        }
        | ({"motion"} if motion else set())
        and type(info["same_input"]) is bool
        and nat(info["total_ns"])
        and nat(info["modified_frames"])
        and isinstance(info["active_ns"], list)
        and all(nat(n) for n in info["active_ns"])
        and info["modified_frames"]
        <= len(info["active_ns"])
        <= sample["samples"] // FRAME
        and sum(info["active_ns"]) <= info["total_ns"],
        "invalid_cancellation_cost",
    )
    if motion:
        verify_motion(sample, trial, info)
    if trial.get("mode") == "reference":
        require(not info["active_ns"] and info["same_input"], "active_reference_filter")
    d = info["deviation"]
    expected = sample["end"] - sample["onset"] if trial["user"] else sample["samples"]
    require(
        set(d) == {"samples", "input_error", "output_error"}
        and nat(d["samples"])
        and d["samples"] == expected
        and all(type(x) in (float, int) and 0 <= x <= 4 * expected for x in d.values())
        and (trial["gain"] or d["input_error"] == 0),
        "invalid_deviation",
    )
    raw = result["coverage"]
    processed = info["processed"]
    verify(sample, trial, reply, {**result, "coverage": processed})
    if trial["user"]:
        require(
            all(
                raw[k] == processed[k]
                for k in ("samples", "speech", "masked", "masked_prefix")
            )
            and all(
                raw[k] <= processed[k]
                for k in ("retained", "speech_kept", "prefix_kept")
            )
            and raw["leading_lost"] >= processed["leading_lost"],
            "inflated_unmodified_coverage",
        )
    if not info["modified_frames"]:
        require(
            raw == processed and d["input_error"] == d["output_error"],
            "changed_without_filter",
        )
    return result, info


def cancellation_group(rows, user):
    """Keep voice, ordinary noise and self-naming controls strictly separate."""
    sequences = []
    deviation = [info["deviation"] for _, _, info, _ in rows]
    support = [info["processed"] for _, _, info, _ in rows]
    size = sum(d["samples"] for d in deviation)
    before = sum(d["input_error"] for d in deviation)
    after = sum(d["output_error"] for d in deviation)
    results = {
        "trials": len(rows),
        "samples": size,
        "input_error_rms": math.sqrt(before / size),
        "output_error_rms": math.sqrt(after / size),
        "error_reduction_db": 10 * math.log10(before / after)
        if before and after
        else None,
    }
    if user:
        for old, new, info, sample in rows:
            sequences.append(
                (
                    describe(sample, old),
                    describe(sample, {**new, "coverage": info["processed"]}),
                )
            )
        outcomes = {
            **STAGES,
            "stop_during": lambda r: r["state"] == "during",
            "single_with_speech": lambda r: r["published"] == 1
            and r["coverage"]["speech_kept"] > 0,
        }
        results.update(
            processed_interval_delivered=rate(
                sum(c["retained"] for c in support), size
            ),
            processed_prefix_delivered=rate(
                sum(c["prefix_kept"] for c in support),
                sum(min(4 * FRAME, c["samples"]) for c in support),
            ),
            processed_speech_delivered=rate(
                sum(c["speech_kept"] for c in support),
                sum(c["speech"] for c in support),
            ),
        )
    else:
        sequences = [(old, new) for old, new, _, _ in rows]
        outcomes = {
            "false_stop": lambda r: r["stop_sample"] is not None,
            "false_detection": lambda r: r["detected"] > 0,
            "false_publication": lambda r: r["published"] > 0,
        }
    outcomes["duplicate"] = lambda r: r["published"] > 1
    return {**results, **transitions(sequences, outcomes)}


def trial_group(trial):
    mode = trial.get("mode")
    if mode in NAMED:
        return mode
    kind = "user" if trial["user"] else "control"
    return "reference_" + kind if mode == "reference" else kind


def motion_group(rows, user):
    stopped = dict.fromkeys(
        ("before", "same", "after", "no_warning", "not_evaluable"), 0
    )
    running = dict.fromkeys(("warning", "no_warning", "not_evaluable"), 0)
    leads = []
    unavailable_before = delivered = at_risk = single_speech = exposed_speech = 0
    skipped = dict.fromkeys(("no_rejection", "no_halving", "no_valid_next_block"), 0)
    for r, info in rows:
        data = info["motion"]
        first = data["first_warning"]
        stop = r["stop_sample"]
        state = "no_warning" if data["checked"] else "not_evaluable"
        if not data["checked"]:
            if data["proposed"]:
                skipped["no_valid_next_block"] += 1
            elif data["rejected"]:
                skipped["no_halving"] += 1
            else:
                skipped["no_rejection"] += 1
        if stop is None:
            running["warning" if first is not None else state] += 1
        else:
            require(nat(stop) and stop > 0 and stop % FRAME == 0, "invalid_stop")
            check = data["first_check"]
            unavailable_before += check is None or check * FRAME >= stop
            if first is not None:
                delta = stop - first * FRAME
                state = "before" if delta > 0 else "after" if delta < 0 else "same"
                leads.append(delta // PER_MS)
            stopped[state] += 1
        if r["published"]:
            delivered += 1
            at_risk += first is not None
            if user and r["published"] == 1 and info["processed"]["speech_kept"]:
                single_speech += 1
                exposed_speech += first is not None
    return dict(
        trials=len(rows),
        stopped=stopped,
        no_stop=running,
        not_evaluable_by_cause=skipped,
        stops_without_prior_check=unavailable_before,
        lead_ms=measure.percentiles(leads, signed=True),
        published_trials=delivered,
        warned_with_publication=at_risk,
        **(
            dict(
                single_with_speech=single_speech,
                warned_with_single_speech=exposed_speech,
            )
            if user
            else {}
        ),
        **{
            k: sum(info["motion"][k] for _, info in rows)
            for k in (
                "matched_samples",
                "rejected",
                "proposed",
                "checked",
                "warnings",
                "observer_ns",
            )
        },
    )


def motion_variant(plan, records):
    groups = defaultdict(list)
    for trial, record in zip(plan["trials"], records, strict=True):
        groups[trial_group(trial)].append(record)
    require(
        "user" in groups
        and "control" in groups
        and len(groups["user"]) == len(groups["control"]),
        "missing_motion_pair",
    )
    summary = {
        name: motion_group(items, name in ("user", "reference_user"))
        for name, items in groups.items()
    }
    controls = [summary[k]["stopped"] for k in ("control", *NAMED) if k in summary]
    stops = sum(sum(c.values()) for c in controls)
    missed = stops - sum(c["before"] for c in controls)
    risk = summary["user"]["warned_with_publication"]
    return dict(
        groups=summary,
        control_stops=stops,
        unanticipated_control_stops=missed,
        warned_user_deliveries=risk,
        outcome="rejected"
        if missed or risk
        else "no_control_stops"
        if not stops
        else "study_only",
    )


def cancellation_variant(plan, baseline, records):
    grouped = defaultdict(lambda: defaultdict(list))
    native = []
    for t, row, (new, info) in zip(plan["trials"], baseline, records, strict=True):
        old = row["observed"]
        sample = plan["samples"][t["source"]]
        if t["user"]:
            require(
                old["coverage"]["speech"] == new["coverage"]["speech"],
                "changed_vad_denominator",
            )
        native.append({"index": row["index"], "observed": new})
        kind = trial_group(t)
        for key in ("all", f"g{t['gain']}_d{t['delay_ms']}"):
            grouped[kind][key].append((old, new, info, sample))
    return {
        **score(plan, native),
        "paired": {
            kind: {
                key: cancellation_group(items, kind in ("user", "reference_user"))
                for key, items in groups.items()
            }
            for kind, groups in grouped.items()
        },
    }


def score_cancellation(plan, native, *, echo_filter="sparse", motion=False):
    """Compare the same trials twice. Only feedback differences require a third replay."""
    require(echo_filter in FILTERS, "unknown_echo_filter")
    require(not motion or echo_filter == "predictive", "motion_requires_predictive")
    fields = {"index", "observed", "candidate", "shadow"}
    # Unmarked rows are the original v1 contract. Never infer the filter
    # from a filename or credit the wrong algorithm in mixed output.
    if echo_filter != "sparse":
        fields.add("echo_filter")
    baseline = []
    live = []
    fixed = []
    elapsed = []
    total = 0
    modified = 0
    reruns = 0
    for i, (t, row) in enumerate(zip(plan["trials"], native, strict=True)):
        require(
            set(row) == fields
            and row.get("echo_filter", FILTERS["sparse"]) == FILTERS[echo_filter]
            and nat(row["index"])
            and row["index"] == i,
            "invalid_comparison",
        )
        baseline.append({"index": i, "observed": row["observed"]})
        record = cancellation_record(plan, t, row["candidate"], motion=motion)
        info = record[1]
        elapsed.extend(info["active_ns"])
        total += info["total_ns"]
        modified += info["modified_frames"]
        live.append(record)
        if info["same_input"]:
            require(row["shadow"] is None, "spurious_shadow")
            fixed.append(record)
        else:
            shadow = cancellation_record(plan, t, row["shadow"], motion=motion)
            require(shadow[1]["same_input"], "invalid_shadow_source")
            fixed.append(shadow)
            reruns += 1
    summary = score(plan, baseline)
    summary["cancel_echo"] = {
        "filter": FILTERS[echo_filter],
        "trials": len(baseline),
        "shadow_replays": reruns,
        "cost": {
            "total_ms": total / 1e6,
            "active_frame_ms": measure.percentiles([t / 1e6 for t in elapsed]),
            "max_active_ms": max(elapsed) / 1e6 if elapsed else None,
            "over_80ms": sum(t > 80_000_000 for t in elapsed),
            "modified_frames": modified,
        },
        "closed_loop": cancellation_variant(plan, baseline, live),
        "same_input": cancellation_variant(plan, baseline, fixed),
    }
    if motion:
        summary["cancel_echo"]["motion"] = dict(
            observer="causal_rejected_half_twice_v1",
            same_input=motion_variant(plan, fixed),
            closed_loop=motion_variant(plan, live),
        )
    return summary


def run(a):
    require(a.cancel_echo or a.echo_filter is None, "echo_filter_requires_cancel_echo")
    echo_filter = a.echo_filter or "sparse"
    require(not a.motion or echo_filter == "predictive", "motion_requires_predictive")
    require(not a.report.is_symlink() and not a.report.exists(), "existing_output")
    require(0.01 <= a.threshold <= 1.0, "invalid_threshold")
    bank, output = exp.outside(a.bank), exp.outside(a.report)
    require(not output.is_relative_to(bank), "output_inside_bank")
    version = exp.source()["git"]
    cases, identity = exp.validate_bank(bank)
    require(identity["split"] == "tune", "tune_only")
    plan = make_plan(
        cases,
        a.full,
        contrast=a.contrast,
        named_playback=a.named_playback,
        acoustics=a.acoustics,
        local_off=a.local_off,
    )
    wake = (a.wake or a.models / "wakeword/nexa.onnx").absolute()
    files = {
        "wake": wake,
        "wake/mel": wake.with_name("melspectrogram.onnx"),
        "wake/embedding": wake.with_name("embedding_model.onnx"),
        "vad": (a.models / "vad/silero_vad.onnx").absolute(),
        "ort": a.ort.absolute(),
    }
    require(all(f.is_file() for f in files.values()), "missing_onnx_asset")
    stamps = exp.stamps(files)
    assets = exp.fingerprint(files)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        config = Path(tmp) / "plan.json"
        native = Path(tmp) / "results.jsonl"
        config.write_text(
            json.dumps(plan, sort_keys=True, allow_nan=False), encoding="utf8"
        )
        fingerprint = corpus.digest(config)
        env = exp.environment()
        env.update(
            NEXA_BARGE_BANK=str(bank),
            NEXA_BARGE_PLAN=str(config),
            NEXA_BARGE_RESULTS=str(native),
            NEXA_BARGE_THRESHOLD=str(a.threshold),
            NEXA_BARGE_CANCEL="1" if a.cancel_echo else "0",
            NEXA_BARGE_FILTER=echo_filter,
            NEXA_BARGE_VAD=str(files["vad"]),
            NEXA_BARGE_WAKE=str(wake),
            ORT_DYLIB_PATH=str(files["ort"]),
        )
        if a.motion:
            env["NEXA_BARGE_MOTION"] = "1"
        require(exp.invoke(CARGO, env) == 0, "barge_runner_failed")
        require(
            native.is_file()
            and not native.is_symlink()
            and corpus.digest(config) == fingerprint,
            "invalid_run",
        )
        with native.open(encoding="utf8") as f:
            rows = (json.loads(line) for line in f)
            metrics = (
                score_cancellation(plan, rows, echo_filter=echo_filter, motion=a.motion)
                if a.cancel_echo
                else score(plan, rows)
            )
    require(
        exp.stamps(files) == stamps
        and exp.validate_bank(bank)[1] == identity
        and exp.source()["git"] == version,
        "changed_inputs",
    )
    report = {
        "schema": "nexa-synthetic-barge-v3"
        if a.cancel_echo
        else "nexa-synthetic-barge-v2"
        if a.contrast or a.named_playback
        else "nexa-synthetic-barge-v1",
        "production_authorized_by_report": False,
        "git": version,
        "bank": identity,
        "assets": assets,
        "threshold": a.threshold,
        "acoustics": a.acoustics,
        "runner_sha256": {p.name: corpus.digest(p) for p in RUNNERS},
        "plan_sha256": fingerprint,
        "full": a.full,
        **({"local_off": True} if a.local_off else {}),
        "models": "silero_oww_primary_cpu",
        "frame_ms": 80,
        "plan": plan,
        **metrics,
    }
    with output.open("x", encoding="utf8") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    return metrics["groups"]["all"]


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bank", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--ort", type=Path, required=True)
    parser.add_argument("--wake", type=Path)
    parser.add_argument("--threshold", type=float, default=0.4)
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--full", action="store_true")
    grid.add_argument(
        "--local-off",
        action="store_true",
        help="Probar el mismo apagado local en las tres voces y las dos distancias.",
    )
    parser.add_argument(
        "--acoustics",
        choices=("pair", "diffuse", "moving"),
        default="pair",
        help="Dos trayectos, siete reflexiones o sala variable con deriva y compresión.",
    )
    parser.add_argument(
        "--cancel-echo",
        action="store_true",
        help="Comparar la cancelación causal en lazo cerrado y con la entrada fija de referencia.",
    )
    parser.add_argument(
        "--echo-filter",
        choices=tuple(FILTERS),
        help="Con --cancel-echo, elegir sparse (por defecto), robust, guarded o predictive (validación posterior).",
    )
    parser.add_argument(
        "--motion",
        action="store_true",
        help="Medir avisos de movimiento en sombra con --cancel-echo --echo-filter predictive.",
    )
    parser.add_argument(
        "--contrast",
        action="store_true",
        help="Agregar referencia sin reproducción y contrastes pareados.",
    )
    parser.add_argument(
        "--named-playback",
        action="store_true",
        help="Controles sin usuario en los que el parlante simulado dice Nexa.",
    )
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        data = run(args)
    except (
        exp.Invalid,
        KeyboardInterrupt,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        RuntimeError,
        EOFError,
        wave.Error,
        subprocess.SubprocessError,
    ) as exc:
        reason = (
            exc.args[0]
            if isinstance(exc, exp.Invalid)
            else "invalid_or_missing_evidence"
        )
        print(json.dumps({"status": "error", "reason": reason}), file=sys.stderr)
        return 2
    finally:
        os.umask(previous)
    print(json.dumps({"status": "measured", "all": data}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

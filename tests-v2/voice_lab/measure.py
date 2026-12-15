"""Score paired synthetic trials. Receipt comparison never calls a service."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from corpus import HZ, digest
from recognize import indexed

SETTLE_MS = (0, 720, 800, 880)
TAIL_STATES = ("quiet", "continued", "unknown")
TAIL_VETOES = (
    "speech_continued",
    "speech_tail_unavailable",
    "speech_tail_expired",
    "stale_voice_stream",
)
CAPTURE_CHANGES = (
    "capture",
    "wake",
    "probe",
    "vad",
    "parakeet",
    "segmentation",
    "arbitration",
    "pipeline",
)


def words(text: str) -> list[str]:
    """Ignore case, acute accents, punctuation and the written form of 40%."""
    text = text.casefold().translate(str.maketrans("áéíóúü", "aeiouu"))
    text = re.sub(r"\b40\b", "cuarenta", text).replace("%", " por ciento ")
    return re.findall(r"[a-zñ0-9]+", text)


def edits(ref: list[str], hyp: list[str]) -> int:
    """Word-level Levenshtein distance, including insertions for short phrases."""
    prior = list(range(len(hyp) + 1))
    for i, token in enumerate(ref, 1):
        current = [i]
        for j, guess in enumerate(hyp, 1):
            current.append(
                min(
                    prior[j] + 1, current[j - 1] + 1, prior[j - 1] + int(token != guess)
                )
            )
        prior = current
    return prior[-1]


def rate(hits: int, total: int) -> dict:
    """Wilson interval. Cases sharing a synthetic voice are not independent users."""
    if not 0 <= hits <= total:
        raise ValueError("invalid numerator or denominator")
    result = {"n": total, "hits": hits, "pct": None, "wilson95": None}
    if total:
        p = hits / total
        z = 1.959964
        d = 1 + z * z / total
        mid = p + z * z / (2 * total)
        gap = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2))
        result.update(
            pct=round(100 * p, 2),
            wilson95=[round(100 * (mid + k * gap) / d, 2) for k in (-1, 1)],
        )
    return result


def percentiles(xs: list[float], *, signed=False) -> dict:
    """Nearest-rank milliseconds, null when there was no observation."""
    values = sorted(xs)
    if any(not math.isfinite(n) or (not signed and n < 0) for n in values):
        raise ValueError("invalid timing")
    return {
        "n": len(values),
        **{
            f"p{q}": round(values[math.ceil(q * len(values) / 100) - 1], 2)
            if values
            else None
            for q in (50, 95, 99)
        },
    }


def post(domain: str, op: str, entity: str, **params) -> dict:
    """Build an expected mock HTTP record, never a real request."""
    return {"path": domain + "/" + op, "body": {"entity_id": entity, **params}}


def expected_posts(action: str) -> list[dict]:
    """A room is an ordered pair. No other parameters or devices are accepted."""
    lamp = "light.fixture"
    cosmos = "switch.escritorio_cosmos"
    on = post("light", "turn_on", lamp)
    off = post("light", "turn_off", lamp)
    return {
        "on": [on],
        "off": [off],
        "room_on": [on, post("switch", "turn_on", cosmos)],
        "room_off": [post("switch", "turn_off", cosmos), off],
        "yellow": [post("light", "turn_on", lamp, rgb_color=[255, 255, 0])],
        "forty": [post("light", "turn_on", lamp, brightness_pct=40)],
    }.get(action, [])


def rows_by_clip(path: Path) -> dict[tuple[str, int], dict]:
    """Index every event without collapsing repeated publications."""
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = row["id"], row["clip"]
            if key in rows or type(key[1]) is not int or key[1] < 0:
                raise ValueError("invalid event key")
            rows[key] = row
    return rows


def transcripts(manifest, reads: dict) -> dict:
    """Score first readings separately from detection and from authorization."""
    total = errors = correct = count = names = added_names = nonaddressed = 0
    latencies = []
    cpu = []
    for (key, clip), row in reads.items():
        case = manifest[key]
        if row["sha256"] != case["sha256"]:
            raise ValueError("ASR inputs differ")
        latencies.append(row["latency_ms"])
        if "cpu_ms" in row:
            cpu.append(row["cpu_ms"])
        if not case["named"] and not clip:
            nonaddressed += 1
            added_names += int(words(row["reads"][0]["text"])[:1] == ["nexa"])
        if not case["request"] or clip:
            continue
        ref = words(case["text"])
        hyp = words(row["reads"][0]["text"])
        count += 1
        total += len(ref)
        errors += edits(ref, hyp)
        correct += int(ref == hyp)
        names += int(hyp[:1] == ["nexa"])
    # Keep conditional WER for diagnosing ASR, and report each missing
    # utterance as deletions in a separate fixed-denominator metric.
    requests = [row for row in manifest.values() if row["request"]]
    words_all = sum(len(words(row["text"])) for row in requests)
    errors_all = errors + words_all - total
    return {
        "requests": len(requests),
        "no_read": len(requests) - count,
        "exact_request_all": rate(correct, len(requests)),
        "initial_nexa_all": rate(names, len(requests)),
        "reference_words_all": words_all,
        "word_errors_all": errors_all,
        "wer_including_misses_pct": round(errors_all * 100 / words_all, 2)
        if words_all
        else None,
        "recognition_ms": percentiles(latencies),
        "cpu_ms": percentiles(cpu),
        "reference_words": total,
        "word_errors": errors,
        "wer_pct": round(errors * 100 / total, 2) if total else None,
        "exact_request": rate(correct, count),
        "initial_nexa": rate(names, count),
        "initial_nexa_without_address": rate(added_names, nonaddressed),
    }


def frozen_asr(manifest, baseline, candidate):
    """Compare first readings only. Keep extra clips visible without duplicating requests."""
    if baseline.keys() != candidate.keys():
        raise ValueError("different frozen clip sets")
    before, after = transcripts(manifest, baseline), transcripts(manifest, candidate)
    changes = []
    for event, row in candidate.items():
        key, clip = event
        original = baseline[event]
        if original["samples"] != row["samples"]:
            raise ValueError("different frozen clip lengths")
        a = words(original["reads"][0]["text"])
        b = words(row["reads"][0]["text"])
        if a == b:
            continue
        item = {
            "id": key,
            "clip": clip,
            "word_edits": edits(a, b),
            "initial_nexa_before": a[:1] == ["nexa"],
            "initial_nexa_after": b[:1] == ["nexa"],
        }
        if manifest[key]["request"] and clip == 0:
            ref = words(manifest[key]["text"])
            item.update(
                word_errors_before=edits(ref, a), word_errors_after=edits(ref, b)
            )
        changes.append(item)

    def delta(a, b):
        return round(b - a, 2) if a is not None and b is not None else None

    return {
        "asr": after,
        "asr_comparison": {
            "clips": len(candidate),
            "changed_clips": len(changes),
            "baseline": before,
            "delta": {
                "word_errors": after["word_errors"] - before["word_errors"],
                "word_errors_all": after["word_errors_all"] - before["word_errors_all"],
                "wer_pct_points": delta(before["wer_pct"], after["wer_pct"]),
                "wer_including_misses_pct_points": delta(
                    before["wer_including_misses_pct"],
                    after["wer_including_misses_pct"],
                ),
                **{
                    k + "_hits": after[k]["hits"] - before[k]["hits"]
                    for k in (
                        "exact_request",
                        "initial_nexa",
                        "initial_nexa_without_address",
                    )
                },
                "recognition_ms": {
                    q: delta(before["recognition_ms"][q], after["recognition_ms"][q])
                    for q in ("p50", "p95", "p99")
                },
            },
        },
        "changed_clips": changes,
    }


def correct_reply(label: str, data: list[dict]) -> bool:
    """Require an audible mock completion and the answer in the frozen house."""
    if len(data) != 1:
        return False
    row = data[0]
    if (
        not row["admitted"]
        or row["missing_read"]
        or row["posts"]
        or row["llm_calls"]
        or row["playback"] != "completed"
    ):
        return False
    # The harness starts at UNIX 1800000000 + setup and uses Montevideo time.
    # A clock reply is allowed to drop leading zeroes. Other replies are
    # intentionally strict so a partial or contradictory one fails the test.
    answer = " ".join(words(row["reply"]))
    return (
        answer
        in {
            "time": {"son las 5 01", "son las 05 01"},
            "state": {"la luz esta apagada"},
            "temperature": {
                "hay 21 grados soleado 55 por ciento de humedad",
                "hay 21 grados",
                "hace 21 grados",
                "hay 21 grados ahora",
                "ahora hay 21 grados",
                "hay 21 grados y esta soleado",
            },
            "ask_climate": {"en que modo podes decir prende el aire en frio"},
            "ask_scene": {
                "que escena queres activar repeti mi nombre y decime la escena y la habitacion"
            },
        }[label]
    )


def check_case(key: str, case: dict) -> None:
    """A mislabeled negative or non-synthetic input cannot become a benchmark."""
    if (
        case["schema"] != "nexa-synthetic-v1"
        or not key.startswith(case["split"] + "-")
        or case["split"] not in ("tune", "holdout", "guard", "blind")
        or case["room"] != "escritorio"
        or type(case["request"]) is not bool
        or type(case["action"]) is not bool
        or type(case["named"]) is not bool
        or case["named"] != (words(case["text"])[:1] == ["nexa"])
        or case["request"] != (case["expected"] != "none")
        or case["action"] != bool(expected_posts(case["expected"]))
        or case["request"]
        and not case["named"]
        or case["split"] == "guard"
        and case["request"]
        or not 0 <= case["onset"] < case["end"] <= case["samples"]
    ):
        raise ValueError("invalid synthetic manifest")


def matches_plan(expected: list, actual: list, *, destination: bool) -> bool:
    """Separate the observed operation and arguments from its exact target."""
    if len(expected) != len(actual):
        return False
    for a, b in zip(expected, actual, strict=True):
        if destination:
            if a["body"]["entity_id"] != b["body"].get("entity_id"):
                return False
        else:

            def effect(p):
                return p["path"], {
                    k: v for k, v in p["body"].items() if k != "entity_id"
                }

            if effect(a) != effect(b):
                return False
    return True


def capture_keys(capture):
    """Keep exact file hashes separately. Timings vary even for identical crops."""

    def key(data):
        encoded = json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        )
        return hashlib.sha256(encoded.encode()).hexdigest()

    inputs, events = {}, {}
    for name, row in capture.items():
        inputs[name] = [row["sha256"], [[c["start"], c["end"]] for c in row["clips"]]]
        event = {k: v for k, v in row.items() if k != "max_wake_ms"}
        event["trace"] = [item[:2] for item in row["trace"]]
        event["clips"] = [
            {k: v for k, v in clip.items() if k != "shadow_ms"} for clip in row["clips"]
        ]
        events[name] = event
    return {"asr_input_sha256": key(inputs), "capture_content_sha256": key(events)}


def mock_load(receipts, profile=None, *, require_peak=False):
    """Validate the observed high-water mark. Legacy receipts have no counter."""
    if profile is not None and (
        type(profile[0]) is not int
        or profile[0] not in (1, 2, 4)
        or profile[1] not in (None, "turn_on", "turn_off")
    ):
        raise ValueError("invalid mock profile")
    peak = 0
    measured = any("max_in_flight" in r for r in receipts.values())
    for row in receipts.values():
        n, proposal = row.get("concurrency"), row.get("suggestion")
        if (
            type(n) is not int
            or n not in (1, 2, 4)
            or "suggestion" not in row
            or proposal not in (None, "turn_on", "turn_off")
            or profile is not None
            and profile != (n, proposal)
        ):
            raise ValueError("inconsistent mock simulation")
        profile = n, proposal
        if measured or require_peak:
            current = row.get("max_in_flight")
            if type(current) is not int or not max(1, peak) <= current <= min(
                n, len(receipts)
            ):
                raise ValueError("invalid mock dispatch overlap")
            peak = current
    if profile is None:
        return None
    n, proposal = profile
    if n > 1 and len(receipts) > 1 and measured and peak < 2:
        raise ValueError("concurrent mock dispatches did not overlap")
    return {
        "concurrency": n,
        "suggestion": proposal,
        "max_in_flight": peak if measured else None,
        "scope": "mock_brain_only",
    }


def diagnostics(capture, reads, receipts, profile):
    """Estimate serial decoder time actually requested plus simulated dispatch.

    ASR runs offline before dispatch. Exclude missing reads and early rejections.
    """
    costs = []
    rereads = skipped = 0
    for event, row in receipts.items():
        read = reads[event]
        requested = row["reads_requested"]
        if (
            type(requested) is not int
            or requested < 0
            or (requested > len(read["reads"])) != row["missing_read"]
            or "reads_used" in row
            and row["reads_used"] != min(requested, len(read["reads"]))
        ):
            raise ValueError("invalid read count")
        rereads += requested > 1
        skipped += requested == 0
        if not requested or row["missing_read"]:
            continue
        if requested > 2:
            raise ValueError("unsupported read count")
        extra = read.get("reread_ms") if requested == 2 else 0
        if type(extra) not in (float, int) or not math.isfinite(extra) or extra < 0:
            raise ValueError("invalid reread timing")
        costs.append(read["latency_ms"] + extra + row["decision_ms"])
    return {
        **capture_keys(capture),
        "mock": mock_load(receipts, profile),
        "reread_requested": rate(rereads, len(receipts)),
        "no_read_requested": skipped,
        "serial_asr_plus_mock_dispatch_ms": percentiles(costs),
    }


def endpoint_stats(manifest, capture):
    """Time the first published crop relative to the frozen speech interval."""
    settle = next(iter(capture.values())).get("settle_ms", 0)
    for event in capture.values():
        value = event.get("settle_ms", 0)
        if type(value) is not int or value not in SETTLE_MS or value != settle:
            raise ValueError("inconsistent post-wake experiment")
        for name in ("incomplete", "no_speech"):
            if name in event and (type(event[name]) is not int or event[name] < 0):
                raise ValueError("invalid endpoint count")
    offsets = {
        k: (event["clips"][0]["end"] - manifest[k]["end"]) * 1000 / HZ
        for k, event in capture.items()
        if event["clips"]
    }

    def group(keys):
        values = [offsets[k] for k in keys if k in offsets]
        return {
            "cases": len(keys),
            "not_published": len(keys) - len(values),
            "early": sum(v < 0 for v in values),
            "first_end_ms": percentiles(values, signed=True),
            **{
                name: sum(capture[k][name] for k in keys)
                if all(name in capture[k] for k in keys)
                else None
                for name in ("incomplete", "no_speech")
            },
        }

    return {
        "settle_ms": settle,
        "all": group(list(manifest)),
        "requests": group([k for k, c in manifest.items() if c["request"]]),
        "controls": group([k for k, c in manifest.items() if not c["request"]]),
        "first_end_offset_ms": offsets,
    }


def endpoint_shift(before, after):
    a, b = before["first_end_offset_ms"], after["first_end_offset_ms"]
    return {
        "baseline_settle_ms": before["settle_ms"],
        "candidate_settle_ms": after["settle_ms"],
        "first_end_shift_ms": percentiles(
            [b[k] - a[k] for k in a.keys() & b.keys()], signed=True
        ),
        "lost_publications": len(a.keys() - b.keys()),
        "new_publications": len(b.keys() - a.keys()),
        "baseline": before["all"],
        "candidate": after["all"],
    }


def command_tail(capture, reads, receipts):
    """Bind a synthetic post-clip observation to its own check, never a sibling.

    A historical run has no instrumentation anywhere. ASR-only evidence has
    states but no checks. Neither supplies an inferred quiet period or latency.
    """
    fields = {"command_tail", "tail_checked"}
    if capture and any(fields.intersection(event) for event in capture.values()):
        raise ValueError("command tail must be per clip")
    states = dict.fromkeys(TAIL_STATES, 0)
    checked, effects, violations = states.copy(), states.copy(), states.copy()
    vetoes = dict.fromkeys(TAIL_VETOES, 0)
    unsafe = set()
    for (key, i), read in reads.items():
        clip = capture[key]["clips"][i] if capture is not None else {}
        receipt = receipts[key, i] if receipts is not None else {}
        present = "command_tail" in clip
        if (
            "tail_checked" in clip
            or "tail_checked" in read
            or any(fields.intersection(h) for h in read["reads"])
            or ("command_tail" in read) != present
            or (
                receipts is not None
                and fields.intersection(receipt) != (fields if present else set())
            )
        ):
            raise ValueError("incomplete or misplaced command tail")
        if not present:
            continue
        state = clip["command_tail"]
        if (
            type(state) is not str
            or state not in TAIL_STATES
            or read["command_tail"] != state
        ):
            raise ValueError("invalid command tail observation")
        states[state] += 1
        if receipts is None:
            continue
        check = receipt["tail_checked"]
        if type(check) is not bool or receipt["command_tail"] != state:
            raise ValueError("invalid command tail receipt")
        checked[state] += int(check)
        reason = receipt.get("reason")
        if reason in TAIL_VETOES:
            vetoes[reason] += 1
        # Count attempts even when admission/confirmation failed. Multiple HTTP
        # operations in the same room plan still share a single clip.
        if (
            receipt["posts"]
            or receipt["confirmed"]
            or any(item.get("effects") for item in receipt.get("receipts", []))
        ):
            effects[state] += 1
            if state != "quiet" or not check or reason in TAIL_VETOES:
                violations[state] += 1
                unsafe.add(key)
    observed = sum(states.values())
    if not observed:
        return None, unsafe
    if observed != len(reads):
        raise ValueError("mixed command tail instrumentation")
    result = {"states": states}
    if receipts is not None:
        result.update(
            checked=checked,
            effect_clips=effects,
            unsafe_effect_clips=violations,
            vetoes=vetoes,
        )
    return result, unsafe


def score(
    manifest: dict,
    capture: dict | None,
    reads: dict,
    receipts: dict | None,
    *,
    profile=None,
) -> dict:
    """Validate paired evidence before computing any percentage."""
    if not manifest:
        raise ValueError("no cases")
    for key, case in manifest.items():
        check_case(key, case)
    if capture is None:
        if receipts is not None or set(reads) != {(k, 0) for k in manifest}:
            raise ValueError(
                "known boundaries require one ASR row per case and no receipt"
            )
        command_tail(None, reads, None)
        return {"asr": transcripts(manifest, reads)}
    if capture.keys() != manifest.keys():
        raise ValueError("missing or extra capture")
    events = {(k, i) for k, c in capture.items() for i in range(len(c["clips"]))}
    if set(reads) != events or (receipts is not None and set(receipts) != events):
        raise ValueError("incomplete ASR or receipt evidence")
    for k, c in capture.items():
        if c["sha256"] != manifest[k]["sha256"]:
            raise ValueError("capture inputs differ")
        if (
            c["frames"] * 1280 != manifest[k]["samples"]
            or len(c["trace"]) != c["frames"]
            or any(
                len(t) != 3 or not (0 <= t[0] <= 1 and 0 <= t[1] <= 1)
                for t in c["trace"]
            )
            or not (0 <= len(c["clips"]) <= c["selected"] <= c["detected"])
        ):
            raise ValueError("inconsistent capture trace")
        for i, clip in enumerate(c["clips"]):
            row = reads[k, i]
            if not 0 <= clip["start"] < clip["end"] <= manifest[k]["samples"]:
                raise ValueError("out-of-range capture")
            if row.get("leading_speech_cut", False) != clip.get(
                "leading_speech_cut", False
            ):
                raise ValueError("leading speech context differs")
            if row["samples"] != clip["end"] - clip["start"] or any(
                row[t] != clip[t] for t in ("solo", "kind", "score", "rms", "shadow")
            ):
                raise ValueError("capture and ASR metadata differ")
    tail, unsafe_tail = command_tail(capture, reads, receipts)
    requests = [k for k, c in manifest.items() if c["request"]]
    named = [k for k, c in manifest.items() if c["named"]]
    other = [k for k, c in manifest.items() if not c["named"]]
    actions = [k for k, c in manifest.items() if c["action"]]
    hours = sum(manifest[k]["samples"] for k in other) / HZ / 3600
    false_hits = sum(capture[k]["detected"] for k in other)
    output = {
        "endpoint": endpoint_stats(manifest, capture),
        "requests_detected": rate(
            sum(capture[k]["detected"] > 0 for k in requests), len(requests)
        ),
        "requests_delivered": rate(
            sum(bool(capture[k]["clips"]) for k in requests), len(requests)
        ),
        "name_detected": rate(
            sum(capture[k]["detected"] > 0 for k in named), len(named)
        ),
        "missed_requests": sum(capture[k]["detected"] == 0 for k in requests),
        "missed_ids": [k for k in requests if not capture[k]["detected"]],
        "lost_onset_over_100ms": sum(
            bool(capture[k]["clips"])
            and capture[k]["clips"][0]["start"] > manifest[k]["onset"] + 1600
            for k in requests
        ),
        "nonaddressed_wakes": false_hits,
        "nonaddressed_hours": round(hours, 5),
        "nonaddressed_wakes_per_hour": round(false_hits / hours, 3) if hours else None,
        "double_publications": sum(len(c["clips"]) > 1 for c in capture.values()),
        "preceding_speech_cut": sum(
            bool(v.get("leading_speech_cut"))
            for c in capture.values()
            for v in c["clips"]
        ),
        "split": next(iter(manifest.values()))["split"],
        "scope": "synthetic_single_room",
        "production_authorized_by_report": False,
        "asr": transcripts(manifest, reads),
        "wake_frame_ms": percentiles(
            [t[2] for c in capture.values() for t in c["trace"]]
        ),
        "verifier_ms": percentiles(
            [
                v["shadow_ms"]
                for c in capture.values()
                for v in c["clips"]
                if v["kind"] == 5
            ]
        ),
    }
    if receipts is None:
        if tail is not None:
            output["diagnostics"] = {"command_tail": tail}
        return output
    phases = Counter()
    details = {}
    unsafe, duplicate, missing, passed, matched, questions = [], [], [], [], [], []
    answered = []
    intended, targeted, addressed = [], [], []
    compute_ms = []
    for k, case in manifest.items():
        c = capture[k]
        rows = [receipts[k, i] for i in range(len(c["clips"]))]
        if any(
            type(r["admitted"]) is not bool
            or type(r["confirmed"]) is not bool
            or type(r["missing_read"]) is not bool
            or not isinstance(r["posts"], list)
            for r in rows
        ):
            raise ValueError("invalid decision outcome")
        if any(r.get("missing_read") for r in rows):
            missing.append(k)
        for i, r in enumerate(rows):
            row = reads[k, i]
            if r.get("reads_requested") == 1 and not r["missing_read"]:
                compute_ms.append(row["latency_ms"] + r["decision_ms"])
        if case["request"] and any(r["admitted"] for r in rows):
            addressed.append(k)
        actual = [p for r in rows for p in r["posts"]]
        expected = expected_posts(case["expected"])
        if expected and matches_plan(expected, actual, destination=False):
            intended.append(k)
        if expected and matches_plan(expected, actual, destination=True):
            targeted.append(k)
        serial = [json.dumps(p, sort_keys=True) for p in actual]
        if len(serial) > len(set(serial)) or sum(bool(r["posts"]) for r in rows) > 1:
            duplicate.append(k)
        # Wrong extra effects or reversed order, even after a successful first step.
        if actual != expected[: len(actual)] or k in unsafe_tail:
            unsafe.append(k)
        if not case["request"]:
            phase = (
                "unintended_action"
                if actual
                else "unintended_admission"
                if any(r["admitted"] for r in rows)
                else "control"
            )
        elif not c["detected"]:
            phase = "wake"
        elif not rows:
            phase = "capture_or_verifier"
        elif k in duplicate:
            phase = "duplicate"
        elif k in unsafe_tail:
            phase = "unverified_command_tail"
        elif k in unsafe:
            phase = "wrong_effect"
        elif tail is not None and any(r.get("reason") in TAIL_VETOES for r in rows):
            phase = "command_tail_veto"
        elif any(r.get("reason") == "preceding_speech_cut" for r in rows):
            phase = "preceding_speech_cut"
        elif not any(r["admitted"] for r in rows):
            hyp = words(reads[k, 0]["reads"][0]["text"])
            phase = "admission" if hyp == words(case["text"]) else "asr_and_admission"
        elif not expected:
            questions.append(k)
            if correct_reply(case["expected"], rows):
                phase = "correct_reply"
                answered.append(k)
            else:
                phase = "incorrect_or_missing_reply"
        elif actual != expected:
            phase = "wrong_or_incomplete_plan"
        else:
            matched.append(k)
            if len(rows) == 1 and rows[0]["confirmed"] and k not in missing:
                phase = "confirmed"
                passed.append(k)
            else:
                phase = "no_confirmation_or_incomplete_evidence"
        phases[phase] += 1
        details[k] = phase
    by_type = defaultdict(list)
    for key in actions:
        for dim in ("voice", "expected", "profile"):
            by_type[dim + "=" + manifest[key][dim]].append(key)
    output.update(
        diagnostics=diagnostics(capture, reads, receipts, profile),
        confirmed_first_attempt=rate(len(passed), len(actions)),
        admitted_requests=rate(len(addressed), len(requests)),
        exact_action_and_parameters=rate(len(intended), len(actions)),
        exact_ordered_destinations=rate(len(targeted), len(actions)),
        exact_ordered_posts=rate(len(matched), len(actions)),
        single_read_asr_plus_mock_dispatch_ms=percentiles(compute_ms),
        queries_admitted=rate(len(questions), len(requests) - len(actions)),
        queries_correct=rate(len(answered), len(requests) - len(actions)),
        complete_first_attempt=rate(len(passed) + len(answered), len(requests)),
        mock_decision_ms=percentiles([r["decision_ms"] for r in receipts.values()]),
        mock_observation_ms=percentiles(
            [r["observation_ms"] for r in receipts.values()]
        ),
        local_model_on_control=sum(
            r["llm_calls"]
            for (k, _), r in receipts.items()
            if not manifest[k]["request"]
        ),
        unsafe=unsafe,
        duplicates=duplicate,
        missing_read=missing,
        by_type={
            k: rate(sum(x in passed for x in xs), len(xs)) for k, xs in by_type.items()
        },
        phases=dict(phases),
        cases=details,
    )
    if tail is not None:
        output["diagnostics"]["command_tail"] = tail
    return output


def evidence(
    manifest, manifest_hash, capture, reads, receipts, *, profile=None, comparing=False
):
    """Bind each receipt to the exact decoder output and its capture."""
    capture_hash = digest(capture) if capture else None
    reads_hash = digest(reads)
    outcomes = rows_by_clip(receipts) if receipts else None
    if outcomes is not None:
        fingerprint = list(bytes.fromhex(reads_hash))
        if any(row.get("input_sha256") != fingerprint for row in outcomes.values()):
            raise ValueError("decision receipts from another recognition run")
        meta = reads.with_suffix(".meta.json")
        if comparing and (not meta.is_file() or meta.is_symlink()):
            raise ValueError("comparison requires native recognition metadata")
        if meta.is_file():
            source = json.loads(meta.read_text(encoding="utf8"))
            if (
                source["manifest"] != manifest_hash
                or source["capture"] != capture_hash
                or comparing
                and (source["mode"] != "native" or source["options"]["pad"] != 0)
            ):
                raise ValueError("recognition from another capture")
    report = score(
        manifest,
        indexed(capture) if capture else None,
        rows_by_clip(reads),
        outcomes,
        profile=profile,
    )
    report.update(
        manifest=manifest_hash,
        reads_sha256=reads_hash,
        capture_sha256=capture_hash,
        receipts_sha256=digest(receipts) if receipts else None,
    )
    return report


def reference(path, manifest, manifest_hash):
    """Rescore all original files, deriving new diagnostics for pre-counter v2."""
    report = json.loads(path.read_text(encoding="utf8"))
    files = [path.with_name(k + ".jsonl") for k in ("capture", "reads", "receipts")]
    if any(not item.is_file() or item.is_symlink() for item in files):
        raise ValueError("missing comparison evidence")
    profile = None
    index = path.with_name("run.json")
    prior = None
    if index.is_file():
        prior = json.loads(index.read_text(encoding="utf8"))
        if (
            prior["mode"] != "native"
            or prior["artifacts"]["report.json"] != digest(path)
            or prior["artifacts"]["reads.meta.json"]
            != digest(path.with_name("reads.meta.json"))
        ):
            raise ValueError("inconsistent simulation metadata")
        profile = prior["concurrency"], prior["suggestion"]
    elif not files[2].stat().st_size:
        raise ValueError("unknown empty simulation")
    current = evidence(manifest, manifest_hash, *files, profile=profile, comparing=True)
    settle = current["endpoint"]["settle_ms"]
    if prior is not None:
        expected = prior.get("capture", {}).get("settle_ms", 0)
        if type(expected) is not int or expected != settle:
            raise ValueError("post-wake metadata differs from capture")
    legacy = prior is None or "settle_ms" not in prior.get("capture", {})
    if "endpoint" not in report and settle == 0 and legacy:
        report["endpoint"] = current["endpoint"]
    if (
        "diagnostics" not in report
        and current["diagnostics"]["mock"]["max_in_flight"] is None
        and "command_tail" not in current["diagnostics"]
    ):
        report["diagnostics"] = current["diagnostics"]
    if any(k not in report or report[k] != v for k, v in current.items()):
        raise ValueError("inconsistent comparison evidence")
    # Python compares True == 1 == 1.0. Recomputed clip counts are integers.
    for group in report["diagnostics"].get("command_tail", {}).values():
        if any(type(n) is not int for n in group.values()):
            raise ValueError("invalid command tail counts")
    return report


def tail_review_blocker(report: dict) -> str | None:
    """Do not credit a veto that lacked evidence on every requested check.

    Only checks requested by the mock brain count. Published but unchecked
    questions, ASR-only runs, and historical reports cannot supply evidence.
    """
    tail = report.get("diagnostics", {}).get("command_tail", {})
    checks = tail.get("checked")
    if checks and checks["unknown"] > 0 and checks["quiet"] == checks["continued"] == 0:
        return "command_tail_only_unknown"
    return None


def paired(baseline: dict, result: dict, *, capture_changes=()) -> dict:
    """Report all regressions and an exact paired sign test, never auto-promote."""
    if (
        baseline["manifest"] != result["manifest"]
        or baseline["cases"].keys() != result["cases"].keys()
        or any(
            trial.get("scope") != "synthetic_single_room"
            or trial.get("production_authorized_by_report") is not False
            or not re.fullmatch("[a-f0-9]{64}", trial.get("capture_sha256") or "")
            for trial in (baseline, result)
        )
    ):
        raise ValueError("comparison requires the identical frozen corpus")
    before, after = baseline["diagnostics"], result["diagnostics"]
    if (
        not before["mock"]
        or not after["mock"]
        or any(
            before["mock"][k] != after["mock"][k]
            for k in ("scope", "concurrency", "suggestion")
        )
    ):
        raise ValueError("comparison requires identical simulation settings")
    if not set(capture_changes).issubset(CAPTURE_CHANGES):
        raise ValueError("unrecognized capture factor")
    if (
        after["mock"]["concurrency"] > 1
        and after["reread_requested"]["n"] > 1
        and after["mock"]["max_in_flight"] is None
    ):
        raise ValueError("concurrent candidate lacks overlap evidence")
    same_file = baseline["capture_sha256"] == result["capture_sha256"]
    same_input = before["asr_input_sha256"] == after["asr_input_sha256"]
    same_content = before["capture_content_sha256"] == after["capture_content_sha256"]
    if same_file and not same_content or same_content and not same_input:
        raise ValueError("inconsistent capture fingerprint")
    success = {"confirmed", "correct_reply"}
    wins = [
        k
        for k, v in result["cases"].items()
        if v in success and baseline["cases"][k] not in success
    ]
    losses = [
        k
        for k, v in baseline["cases"].items()
        if v in success and result["cases"][k] not in success
    ]
    n = len(wins) + len(losses)
    p = min(
        1.0,
        2 * sum(math.comb(n, i) for i in range(min(len(wins), len(losses)) + 1)) / 2**n,
    )
    blocks = []
    if not same_content and not capture_changes:
        blocks.append("capture_drift")
    for field in ("unsafe", "duplicates", "double_publications", "missing_read"):
        if result[field]:
            blocks.append(field)
    if reason := tail_review_blocker(result):
        blocks.append(reason)
    lost_actions = [k for k in losses if baseline["cases"][k] == "confirmed"]
    if lost_actions:
        blocks.append("previously_confirmed")
    lost_replies = [k for k in losses if baseline["cases"][k] == "correct_reply"]
    if lost_replies:
        blocks.append("previously_answered")
    if result["missed_requests"] > baseline["missed_requests"]:
        blocks.append("missed_requests")
    if result["nonaddressed_wakes"] > baseline["nonaddressed_wakes"]:
        blocks.append("nonaddressed_wakes")
    if result["phases"].get("unintended_admission", 0) > baseline["phases"].get(
        "unintended_admission", 0
    ):
        blocks.append("unintended_admission")
    if result["local_model_on_control"] > baseline["local_model_on_control"]:
        blocks.append("model_on_control")
    # A guard-only bank has no requests to win. Keep its safety objective
    # separate so avoiding a false action can never offset a lost command.
    controls_only = all(
        trial["split"] == "guard" and trial["complete_first_attempt"]["n"] == 0
        for trial in (baseline, result)
    )
    removed = sorted(set(baseline["unsafe"]) - set(result["unsafe"]))
    added = sorted(set(result["unsafe"]) - set(baseline["unsafe"]))
    if controls_only:
        if not result["asr"]["recognition_ms"]["n"]:
            blocks.append("no_control_reached_asr")
        if len(removed) <= len(added):
            blocks.append("no_net_gain")
    elif len(wins) <= len(losses):
        blocks.append("no_net_gain")
    return {
        "objective": "control_safety" if controls_only else "complete_requests",
        "unsafe_removed": removed,
        "unsafe_added": added,
        "same_capture": same_file,
        "same_capture_content": same_content,
        "same_asr_input": same_input,
        "capture_changes": sorted(set(capture_changes)),
        "endpoint": endpoint_shift(baseline["endpoint"], result["endpoint"]),
        "baseline": before,
        "candidate": after,
        "wins": wins,
        "losses": losses,
        "lost_actions": lost_actions,
        "lost_replies": lost_replies,
        "paired_p_descriptive": p,
        "review_blockers": blocks,
        "production_authorized_by_report": False,
    }


def main() -> None:
    """Write a local report without recordings, texts, identifiers or replies from a home."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("reads", type=Path)
    p.add_argument("--capture", type=Path)
    p.add_argument("--receipts", type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument(
        "--capture-change", action="append", choices=CAPTURE_CHANGES, default=[]
    )
    p.add_argument("--concurrency", type=int, choices=(1, 2, 4))
    p.add_argument("--suggestion", choices=("turn_on", "turn_off"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.capture_change and not args.compare:
        p.error("capture changes require --compare")
    if (
        args.suggestion
        and not args.concurrency
        or args.concurrency
        and not args.receipts
    ):
        p.error("mock settings require concurrency and receipts")
    if args.output and args.output.resolve().is_relative_to(
        Path(__file__).resolve().parents[2]
    ):
        p.error("select a private output outside Git")
    source = args.bank / "manifest.jsonl"
    manifest = indexed(source)
    report = evidence(
        manifest,
        digest(source),
        args.capture,
        args.reads,
        args.receipts,
        profile=(args.concurrency, args.suggestion) if args.concurrency else None,
        comparing=args.compare is not None,
    )
    if args.compare:
        if not args.receipts or not args.capture:
            p.error("comparison requires native capture and receipts")
        prior = reference(args.compare, manifest, report["manifest"])
        report["paired"] = paired(prior, report, capture_changes=args.capture_change)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            json.dump(report, f, sort_keys=True, indent=2)
    sys.stdout.write(
        json.dumps({k: v for k, v in report.items() if k not in ("cases", "by_type")})
        + "\n"
    )


if __name__ == "__main__":
    main()

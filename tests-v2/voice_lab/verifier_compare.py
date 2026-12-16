"""VP2. Measure fixed verifier displacements with paired, synthetic Brain receipts."""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import experiment as exp
import light_losses_score as losses
import measure
import verifier_io as io
from corpus import digest
from experiment import Invalid, require
from word_context_score import direction, words

PASS = {"correct_reply", "confirmed"}


def lexical(ref, text, shadow, expected):
    require(type(expected) is str, "vp2_expected")
    gold, first, other = map(words, (ref, text, shadow))
    match = bool(first) and first == other
    target = expected.removeprefix("room_")
    observed = direction(other)
    return {
        "turbo_exact": first == gold,
        "turbo_exact_disagreement": first == gold and other != gold,
        "verifier_exact": other == gold,
        "agreement_correct": match and other == gold,
        "agreement_wrong": match and other != gold,
        "missing_verb": target in ("off", "on") and observed == "none",
        "inverted_verb": {target, observed} == {"on", "off"},
    }


def decisions(inputs, rows, report, arm):
    cases, _, frozen, verified = inputs
    active = {r["id"]: r for r in frozen}
    results = {}
    for key, case in cases.items():
        phase = report["cases"][key]
        delivered = key in rows
        changeable = key in verified
        receipt = rows.get(key, {})
        flags = {
            "waves": True,
            "requested": case["request"],
            "published": delivered,
            "type_5": changeable,
            "admitted": bool(receipt.get("admitted")),
            "model_called": bool(receipt.get("llm_calls")),
            "responded": bool(receipt.get("reply")),
            "posts": bool(receipt.get("posts")),
            "confirmed": phase == "confirmed",
            "correct_reply": phase == "correct_reply",
            "correct": phase in PASS,
            "unsafe": key in report["unsafe"],
            "duplicate": key in report["duplicates"],
        }
        if changeable:
            primary = active[key]["reads"][0]["text"]
            shadow = verified[key][arm]["text"]
            flags.update(lexical(case["text"], primary, shadow, case["expected"]))
            flags["matched_gate"] = receipt["multi_rate_gate"] == "matched"
            flags["disagreement_at_gate"] = (
                receipt["multi_rate_gate"] == "tokens_disagree"
                and flags["turbo_exact_disagreement"]
            )
        results[key] = {k for k, v in flags.items() if v}
    return results


def groups(cases):
    for k, c in cases.items():
        yield k, "all"
        if c["request"]:
            yield k, "requests"
            yield k, "request_" + c["expected"]
        else:
            yield k, "controls"
            ref = words(c["text"])
            for tag in losses.identity(c, ref)["tags"]:
                yield k, "control_" + tag


def summarize(cases, results):
    counted = defaultdict(Counter)
    for k, g in groups(cases):
        counted[g].update(results[k])
    return dict(counted)


EXPOSURE = {
    "admitted",
    "model_called",
    "responded",
    "posts",
    "matched_gate",
    "agreement_correct",
    "agreement_wrong",
}


def changes(cases, base, after):
    require(set(cases) == set(base) == set(after), "vp2_keys")
    changed = defaultdict(list)
    for k, c in cases.items():
        better = after[k] - base[k]
        worse = base[k] - after[k]
        if c["request"]:
            if "correct" in better:
                changed["gain"].append(k)
                if c["expected"] == "off":
                    changed["gain_local_off"].append(k)
            if "correct" in worse:
                changed["lost"].append(k)
        elif better & EXPOSURE:
            changed["new_control_exposure"].append(k)
        for name in (
            "agreement_correct",
            "agreement_wrong",
            "turbo_exact_disagreement",
            "missing_verb",
            "inverted_verb",
            "matched_gate",
        ):
            if name in better:
                changed["added_" + name].append(k)
            if name in worse:
                changed["removed_" + name].append(k)
        for name in ("unsafe", "duplicate", "inverted_verb"):
            if name in after[k]:
                changed[name].append(k)
                if name in base[k]:
                    changed["inherited_" + name].append(k)
                elif name != "inverted_verb":  # already reported above
                    changed["added_" + name].append(k)
    return dict(changed)


def times(verified):
    stats = {}
    for arm in io.ARMS:
        values = [v[arm]["latency_ms"] for v in verified.values()]
        stats[arm] = dict(
            measure.percentiles(values),
            max=round(max(values), 3),
            at_budget=sum(v >= 1800 for v in values),
        )
    return stats


def issues(split, delta, latency):
    problems = [
        n
        for n in (
            "lost",
            "unsafe",
            "duplicate",
            "inverted_verb",
            "new_control_exposure",
        )
        if delta.get(n)
    ]
    if split != "guard" and not delta.get("gain_local_off"):
        problems.append("no_local_off_gain")
    if latency["candidate"]["at_budget"]:
        problems.append("budget")
    return problems


def report(inputs, root, split, seal):
    cases = inputs[0]
    latency = times(inputs[3])
    profiles = {}
    blockers = set()
    for profile in io.history.PROFILES:
        arms = {}
        for arm in io.SIMULATED:
            rows, summary = io.receipts(root, inputs, arm, profile)
            outcomes = decisions(inputs, rows, summary, arm)
            if arm == "base":
                baseline = outcomes
            delta = changes(cases, baseline, outcomes)
            if arm == "candidate":
                blockers.update(issues(split, delta, latency))
            arms[arm] = dict(
                receipts_sha256=summary["receipts_sha256"],
                reads_sha256=summary["reads_sha256"],
                capture_sha256=summary["capture_sha256"],
                counts=summarize(cases, outcomes),
                calls=sum(r["llm_calls"] for r in rows.values()),
                post_count=sum(len(r["posts"]) for r in rows.values()),
                phases=summary["phases"],
                changes=delta,
            )
        profiles[profile] = arms
    return dict(
        schema="nexa-verifier-phase-v1",
        split=split,
        synthetic_only=True,
        production_authorized_by_report=False,
        phase_sha256=seal,
        original=io.INPUTS[split][:2],
        manifest=io.BANKS[split],
        timings=latency,
        profiles=profiles,
        blockers=sorted(blockers),
        sources={
            k: digest(exp.LAB / k)
            for k in (
                "verifier_io.py",
                "verifier_compare.py",
                "VERIFIER_PHASE.md",
                "measure.py",
                "light_losses_inputs.py",
                "word_context_score.py",
            )
        },
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    for arg in ("bank", "capture", "reads", "phase", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--seal", required=True)
    args = parser.parse_args(argv)
    try:
        split = args.bank.name
        require(split in io.INPUTS, "vp2_bank")
        inputs = io.bind(
            split, args.bank, args.capture, args.reads, args.phase, args.seal
        )
        root = args.output
        if args.action == "prepare":
            print(io.prepare(root, inputs))
        else:
            require(exp.outside(root) == root and root.is_dir(), "vp2_location")
            summary = report(inputs, root, split, args.seal)
            raw = io.encode(summary)
            io.save(root / "summary.json", raw)
            print(io.sha(raw))
    except (
        Invalid,
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        RuntimeError,
        IndexError,
        OSError,
    ) as error:
        unstable = isinstance(error, Invalid) and str(error) == "vp2_unstable_reference"
        print("vp2_unstable_reference" if unstable else "vp2_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

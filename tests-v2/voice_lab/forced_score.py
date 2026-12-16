"""FA1: paired synthetic prefix evidence. Pure evaluator, no model or actuation."""

from __future__ import annotations

import math
import re
import struct
from collections import defaultdict
from dataclasses import dataclass, fields, replace

import off_contrast_bank as bank
from experiment import require
from off_contrast_probe import Evidence

RATIOS = (2, 10, 100, 1000)
STATES = ("neither", "control_only", "target_only", "both")
CHANGES = ("target_gained", "target_lost", "contrast_added", "contrast_removed")
TURBO_FLAGS = {"named", "exact", "no", "missing_off_form", "starts_off"}
OFF = {"apaga", "apagame", "apagar"}
FORMS = OFF | {"a_pagar", "a_parar", "payment", "on", "other", "empty"}
IPA_KEYS = {field.name for field in fields(Evidence)}


@dataclass(frozen=True)
class Signal:
    neutral: bool
    margin: float
    mass: float
    unique: bool

    def passes(self, ratio):
        return self.unique and self.margin >= math.log(ratio)

    def decisions(self, selected):
        fixed = self.passes(10)
        result = {
            "turbo": self.neutral,
            "margin": fixed,
            "veto": self.neutral and fixed and self.mass >= 0.9,
        }
        if selected is not None:
            result["fit_margin"] = self.passes(selected)
        return result


def _signal(logp, neutral):
    """The only inputs used at inference, independent of pair, identity and text."""
    require(
        type(logp) is list
        and len(logp) == 20
        and all(
            type(x) is float and math.isfinite(x) and -10000 <= x <= 0 for x in logp
        )
        and type(neutral) is bool,
        "invalid_prefix_scores",
    )
    high = max(logp)
    weights = [math.exp(x - high) for x in logp]
    return Signal(
        neutral,
        max(logp[:3]) - max(logp[3:]),
        math.fsum(weights[:3]) / math.fsum(weights),
        logp.count(high) == 1,
    )


def _baseline(ipa, turbo):
    require(
        type(ipa) is dict
        and ipa.keys() == IPA_KEYS
        and all(
            type(ipa[k]) in (int, float) and 0 <= ipa[k] <= 1
            for k in IPA_KEYS - {"named", "previous"}
        ),
        "invalid_ipa",
    )
    Evidence(**ipa)
    require(
        type(turbo) is dict
        and turbo.keys() == TURBO_FLAGS | {"form", "polarity"}
        and all(type(turbo[k]) is bool for k in TURBO_FLAGS)
        and type(turbo["form"]) is str
        and turbo["form"] in FORMS
        and turbo["polarity"] in ("both", "on", "off", "none")
        and turbo["missing_off_form"] == (turbo["polarity"] in ("on", "none"))
        and (turbo["form"] not in OFF or not turbo["missing_off_form"])
        and (turbo["form"] != "on" or turbo["polarity"] in ("both", "on"))
        and turbo["starts_off"] == (turbo["named"] and turbo["form"] in OFF),
        "invalid_turbo",
    )


def _check(waves, baseline, rows):
    require(
        type(waves) is dict
        and type(baseline) is type(rows) is list
        and len(waves) == len(baseline) == len(rows) == 960
        and all(
            type(v) is str and re.fullmatch("[0-9a-f]{64}", v) for v in waves.values()
        ),
        "invalid_inputs",
    )
    bank.check_grid(waves)
    # The grid forces 20 equal pairs. No other reuse, even across splits.
    require(len(set(waves.values())) == 940, "unexpected_wave_reuse")
    pairs = {"fit": [], "validation": []}
    for case, ref, row in zip(bank.grid(), baseline, rows, strict=True):
        require(
            type(ref) is type(row) is dict
            and ref.keys() == {"id", "wave", "ipa", "turbo"}
            and row.keys() == {"id", "wave", "logp"}
            and ref["id"] == row["id"] == case.key
            and ref["wave"] == row["wave"] == waves[case.key],
            "unpaired_input",
        )
        _baseline(ref["ipa"], ref["turbo"])
        signal = _signal(row["logp"], ref["turbo"]["starts_off"])
        if case.target:
            target, first = case, signal
            left, scores = ref, row["logp"]
        else:
            if case.group == "removed_quote":
                require(
                    left["ipa"] == ref["ipa"]
                    and left["turbo"] == ref["turbo"]
                    and struct.pack("!20d", *scores)
                    == struct.pack("!20d", *row["logp"]),
                    "changed_twin_reading",
                )
            pairs[case.split].append((target, first, signal))
    return pairs


def _tags(case):
    _, _, fit, validation = bank.PAIRS[case.pair]
    complement = fit if case.split == "fit" else validation
    division = "shared_complement" if fit == validation else "changed_complement"
    yield "all"
    yield division
    yield "complement/" + complement
    yield "contrast/" + case.group
    dimensions = (
        "form/" + case.form,
        "profile/" + case.profile,
        "voice/" + str(case.voice),
    )
    yield from dimensions
    if case.primary:
        yield "primary"
        yield "primary/" + division
        for tag in dimensions:
            yield "primary/" + tag
    elif case.group == "removed_quote":
        yield "removed_quote"
    else:
        yield "infinitive"


def _pair(case, target, control):
    counted = case.group != "removed_quote"
    methods, changes = {}, {}
    for name, yes in target.items():
        crossed = control[name]
        methods[name] = STATES[2 * yes + crossed]
        if name != "turbo":
            flags = (
                counted and yes and not target["turbo"],
                counted and target["turbo"] and not yes,
                crossed and not control["turbo"],
                control["turbo"] and not crossed,
            )
            changes[name] = [k for k, v in zip(CHANGES, flags, strict=True) if v]
    return {
        "target_counted": counted,
        "methods": methods,
        "changes": changes,
    }


def _summary(pairs):
    methods = {
        name: dict.fromkeys((*STATES, "targets", "controls"), 0)
        for name in pairs[0]["methods"]
    }
    changes = {name: dict.fromkeys(CHANGES, 0) for name in pairs[0]["changes"]}
    for pair in pairs:
        for name, outcome in pair["methods"].items():
            counts = methods[name]
            counts[outcome] += 1
            counts["targets"] += pair["target_counted"] and outcome in (
                "target_only",
                "both",
            )
            counts["controls"] += outcome in ("control_only", "both")
        for name, events in pair["changes"].items():
            for event in events:
                changes[name][event] += 1
    return {
        "pairs": len(pairs),
        "counted_targets": sum(p["target_counted"] for p in pairs),
        "methods": methods,
        "changes": changes,
    }


def _exclusive(group, name):
    return (
        group["methods"][name]["target_only"] - group["methods"]["turbo"]["target_only"]
    )


def _relative_blocks(full, primary, name):
    blocks = []
    if _exclusive(primary, name) <= 0:
        blocks.append("no_primary_improvement")
    for key in ("target_lost", "contrast_added"):
        if full["changes"][name][key]:
            blocks.append(key)
    return blocks


def _calibrate(fit):
    """Choose only on the fit split. No validation scores enter this function."""
    trials, ranks = [], []
    for ratio in RATIOS:
        full, primary = [], []
        for case, a, b in fit:
            target = {"turbo": a.neutral, "trial": a.passes(ratio)}
            control = {"turbo": b.neutral, "trial": b.passes(ratio)}
            pair = _pair(case, target, control)
            full.append(pair)
            if case.primary:
                primary.append(pair)
        total, main = _summary(full), _summary(primary)
        blocks = _relative_blocks(total, main, "trial")
        gained = main["changes"]["trial"]["target_gained"]
        if not gained:
            blocks.append("no_primary_target_gain")
        if not blocks:
            ranks.append(
                (
                    _exclusive(main, "trial"),
                    gained,
                    total["changes"]["trial"]["contrast_removed"],
                    ratio,
                )
            )
        trials.append({"ratio": ratio, "all": total, "primary": main, "blocks": blocks})
    return {"trials": trials, "selected_ratio": max(ranks)[-1] if ranks else None}


def _checks(reports, name):
    result = {}
    for split, groups in reports.items():
        full, main = groups["all"], groups["primary"]
        blocks = _relative_blocks(full, main, name)
        relative = not blocks
        if full["methods"][name]["controls"]:
            blocks.append("residual_controls")
        if _exclusive(groups["primary/changed_complement"], name) <= 0:
            blocks.append("no_changed_complement_improvement")
        result[split] = {
            "relative": relative,
            "sensitivity_gain": main["methods"][name]["targets"]
            > main["methods"]["turbo"]["targets"],
            "blocks": blocks,
        }
    result["relative_both"] = all(item["relative"] for item in result.values())
    result["consider_another_test"] = all(not result[s]["blocks"] for s in reports)
    return result


def score(waves, baseline, rows):
    """Require the verified inputs of FORCED_SCORE.md in bank.grid() order."""
    splits = _check(waves, baseline, rows)
    calibration = _calibrate(splits["fit"])
    selected = calibration["selected_ratio"]
    reports, details = {}, {}
    for split, pairs in splits.items():
        groups = defaultdict(list)
        for case, a, b in pairs:
            result = _pair(case, a.decisions(selected), b.decisions(selected))
            details[case.key] = {
                "control_id": replace(case, target=False).key,
                **result,
            }
            for tag in _tags(case):
                groups[tag].append(result)
        reports[split] = {tag: _summary(group) for tag, group in groups.items()}
    return {
        "schema": "nexa-forced-score-v1",
        "synthetic_only": True,
        "production_authorized_by_report": False,
        "calibration": calibration,
        "checks": {
            name: _checks(reports, name) for name in reports["fit"]["all"]["changes"]
        },
        "reports": reports,
        "pairs": details,
    }

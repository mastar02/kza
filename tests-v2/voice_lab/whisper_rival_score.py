"""WLA5. Compare whole observed texts on frozen first deliveries only.

The two rules see the four readings and logits of one PCM interval. Labels
and coverage enter only when counting gains, losses and reasons for rejection.
Never interpret this as a calibration or an authorization rule.
"""

from collections import Counter
import numpy as np

import initial_ctc as ctc
import measure
import rival_ctc_paths as paths
import rival_ctc_text as rival
import whisper_lateral_score as lateral
from experiment import Invalid, require
from ma1_score import ERRORS

RULES = ("contrast", "anchor")
ARMS = ("current", "observe", "veto")
OBJECTS = {("la", "luz"), ("el", "escritorio")}


def _words(text):
    return tuple((rival.folded(text) or "").split())


def _anchor(first, base, wla1, proposal):
    old = _words(first)
    if (
        len(old) != 4
        or old[:1] != ("nexa",)
        or old.count("nexa") != 1
        or old[2:] != proposal[2:]
        or rival.CLAUSES.intersection(old)
        or _words(wla1) != proposal
    ):
        return False
    direction = "off" if proposal[1] in rival.OFF else "on"
    neutral = set(measure.words(first)) | set(measure.words(base))
    return not lateral.PAYMENT.intersection(neutral) and all(
        lateral.GUARD.get(w, direction) == direction for w in neutral
    )


def choose(first, base, wla1, wla2, logits):
    """Keep the complete original on every abstention. Never splice strings."""
    old = (first, first)
    checks = Counter(delivered=1)
    if not all(pair[1] for pair in (base, wla1, wla2)) or not measure.words(first):
        return old, checks
    checks["finished"] = 1
    base, wla1, candidate = base[0], wla1[0], wla2[0]
    proposal = _words(candidate)
    if (
        len(proposal) != 4
        or proposal[2:] not in OBJECTS
        or any(
            rival.proposal(candidate, other) != (None, 1)
            for other in (first, base, wla1)
        )
    ):
        return old, checks
    checks["eligible"] = 1
    result = rival.evaluate(logits, candidate, first)["readings"]["turbo"]
    views = result["views"]
    for name in rival.VIEWS:
        checks["ctc_" + name] = int(views[name])
    if not views["final"]:
        return old, checks
    anchor = _anchor(first, base, wla1, proposal)
    checks["anchored"] = int(anchor)
    return (candidate, candidate if anchor else first), checks


def _validate(bank, keys, matrices):
    require(
        list(bank.keys) == keys and len(keys) == len(matrices) == len(bank.pcm),
        "wla5_alignment",
    )
    for signal, matrix in zip(bank.pcm, matrices, strict=True):
        require(
            type(matrix) is np.ndarray
            and matrix.shape == (ctc.steps(len(signal)), paths.WIDTH)
            and matrix.dtype == np.dtype("<f4")
            and np.isfinite(matrix).all(),
            "wla5_logits",
        )


def _project(bank, readings, columns, matrices, reverse):
    proposals = {name: {arm: {} for arm in ARMS} for name in RULES}
    # Keep zeroes explicit when an arm has no eligible hypotheses.
    fields = (
        "delivered",
        "finished",
        "eligible",
        "anchored",
        *("ctc_" + v for v in rival.VIEWS),
    )
    stats = {arm: Counter(dict.fromkeys(fields, 0)) for arm in ARMS}
    # A crop may be used in several arms. Reuse a decision only for the
    # identical interval, neutral text and traversal of the frozen decoders.
    cache = {}
    for arm in ARMS[::-1] if reverse else ARMS:
        for key in reversed(columns[arm]) if reverse else columns[arm]:
            row = columns[arm][key]
            i = bank.slots[arm][key]
            first = row["reads"][0]["text"]
            if (i, first) not in cache:
                cache[i, first] = choose(
                    first, *(readings[name][i] for name in lateral.READERS), matrices[i]
                )
            texts, counts = cache[i, first]
            stats[arm].update(counts)
            for name, text in zip(RULES, texts, strict=True):
                proposals[name][arm][key] = text
    return proposals, {arm: dict(counts) for arm, counts in stats.items()}


def _blockers(groups, changes, name):
    reasons = set(lateral._blockers(groups, changes, name))
    for field in (
        "partial_changed",
        "missed_changed",
        "changed_base_payment",
        "changed_turbo_payment",
    ):
        if changes["all"][field]:
            reasons.add(field)
    return sorted(reasons)


def summarize(bank, readings, keys, matrices, *, reverse=False):
    try:
        _validate(bank, keys, matrices)
        cases, runs, tables = bank.batch
        groups, columns = lateral.score._prepare(cases, runs, tables)
        lateral._check(bank, readings, runs, columns)
        texts, funnel = _project(bank, readings, columns, matrices, reverse)
        scripts = {tuple(measure.words(cases[k]["text"])) for k in groups["requests"]}
        scores, changes, blocked, per_arm = {}, {}, {}, {}
        for name in RULES:
            scores[name] = lateral.score._report(
                cases,
                runs,
                groups,
                columns,
                texts[name],
                kind=name,
                schema=f"nexa-synthetic-whisper-ctc-{name}-score-v1",
                lexical=True,
            )
            changes[name] = {
                arm: lateral._changes(
                    bank,
                    columns,
                    readings,
                    scripts,
                    groups,
                    name,
                    arm,
                    texts[name][arm],
                )
                for arm in ARMS
            }
            per_arm[name] = {
                arm: _blockers(result, changes[name][arm], name)
                for arm, result in scores[name]["arms"].items()
            }
            blocked[name] = sorted(set().union(*per_arm[name].values()))
        return dict(
            scores=scores,
            changes=changes,
            blocked_by=blocked,
            blocked_by_arm=per_arm,
            funnel=funnel,
        )
    except ERRORS:
        raise Invalid("wla5_score") from None

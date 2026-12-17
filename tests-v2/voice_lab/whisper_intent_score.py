"""WIC1. Directional evidence on synthetic WLA1 waves and publications only.

Correct direction says nothing about the device, room, invocation or authority.
Whole waves have no Turbo comparator. First-complete is a subset of first, never
a search for a later usable cut. All includes repeated contacts per arm.
"""

import unicodedata

import numpy as np

import measure
import q17_score as q17
import rate_views as rate
import spanish_adapter_inputs as inputs
import spanish_adapter_score as sc
from experiment import Invalid, require

SIGNALS = 2119
ACOUSTIC = ("class", "strict")
METHODS = (*ACOUSTIC, "agreement")
CLIP = (*METHODS, "turbo")
GROUPS = ("switches", "controls", "other_requests")
# BA9 off_here plus its MA1 analogue. The qualified light in KS2 pair 3
# and MA1 pair 14 also has expected="off", but names a room explicitly.
LOCAL_OFF = {
    "ks2": {0, 1, 2},
    "lq1": {0, 3, 4, 6},
    "ma1": {0, 2, 4, 13, 15, 16, 19},
}
FLAGS = (
    "correct_direction",
    "abstain",
    "opposite",
    "unexpected",
    "partial_proposal",
    "risky",
)


def _votes(logits):
    """Only the order off, on, reject. Ties and rejection always abstain."""
    require(
        type(logits) is np.ndarray
        and logits.shape == (SIGNALS, 3)
        and logits.dtype == np.dtype("<f4")
        and logits.dtype.metadata is None
        and np.isfinite(logits).all(),
        "wic1_logits",
    )
    # Widen before subtraction even at opposite finite f32 extremes. The
    # largest shifted score is zero; underflow of a tail is harmless.
    delta = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    with np.errstate(under="ignore"):
        confidence = 1 / np.exp(delta).sum(axis=1)
    unique = (delta == 0).sum(axis=1) == 1
    votes = []
    for i, j in enumerate(logits.argmax(axis=1)):
        direction = ("off", "on", None)[j] if unique[i] else None
        votes.append((direction, direction if confidence[i] >= 0.95 else None))
    return votes


def _turbo(text):
    """Q17 case, accent and punctuation folding after Unicode composition.

    Only an initial nexa token, a single SC2 direction (including the plural)
    and no rate_views negation marker. No semantic or grammatical repair.
    """
    words = tuple(measure.words(unicodedata.normalize("NFC", text)))
    if sc.word.initial(words) and not rate.markers(words):
        return sc._single(words)
    return None


def _flags(expected, choice, complete):
    if choice is None:
        return {"abstain"}
    if expected is None:
        result = {"unexpected"}
    else:
        result = {"correct_direction" if choice == expected else "opposite"}
    if not complete:
        result.add("partial_proposal")
    if result != {"correct_direction"}:
        result.add("risky")
    return result


def _publication(c, expected, votes):
    direct, strict = votes[c["index"]]
    turbo = _turbo(c["turbo"])
    agreed = strict if strict == turbo else None
    values = direct, strict, agreed, turbo
    return c["complete"], {
        k: _flags(expected, v, c["complete"]) for k, v in zip(CLIP, values, strict=True)
    }


def _wave(row, votes):
    target = row["expected"].removeprefix("room_")
    expected = target if target in ("on", "off") else None
    groups = {"controls"}
    if row["request"]:
        groups = {"switches" if expected else "other_requests"}
    if row["expected"] == "off" and row["pair"] in LOCAL_OFF[row["suite"]]:
        groups.add("local_off")
        if row["pair"] == sc.LITERAL_PAIR[row["suite"]]:
            groups.add("off_literal")
    whole = {
        m: _flags(expected, v, True)
        for m, v in zip(ACOUSTIC, votes[row["whole"]], strict=True)
    }
    arms = {a: [_publication(c, expected, votes) for c in row[a]] for a in q17.ARMS}
    return groups, whole, arms


def _table(items, methods=CLIP):
    flags = {m: [row[m] for row in items] for m in methods}
    out = {
        m: dict(n=len(items), **q17._counts(values, FLAGS))
        for m, values in flags.items()
    }
    if "turbo" in flags:
        for m in METHODS:
            out[m + "_vs_turbo"] = q17._change(flags["turbo"], flags[m], FLAGS)
    return out


def _any_control(cuts):
    # A control abstains only if all of its publications do so. A risk on
    # two publications still counts once, including after a safe first cut.
    result = {}
    for m in CLIP:
        found = set().union(*(r[m] for _, r in cuts))
        if "unexpected" in found:
            found.discard("abstain")
        result[m] = found
    return result


def _group(waves, group):
    part = [w for w in waves if group in w[0]]
    out = dict(n=len(part), whole=_table([w[1] for w in part], ACOUSTIC))
    for arm in q17.ARMS:
        pubs = [arms[arm] for _, _, arms in part if arms[arm]]
        first = [cuts[0] for cuts in pubs]
        view = out[arm] = dict(
            published=len(pubs),
            missing=len(part) - len(pubs),
            multiple=sum(len(cuts) > 1 for cuts in pubs),
            first=_table([r for _, r in first]),
            first_complete=_table([r for complete, r in first if complete]),
            all=_table([r for cuts in pubs for _, r in cuts]),
        )
        if group == "controls":
            view["any_control"] = _table([_any_control(cuts) for cuts in pubs])
    return out


def _alerts(bank, arm, method):
    """Risk and loss vetoes are absolute, without pooling across banks or arms."""
    whole = arm == "whole"
    cuts = {g: bank[g]["whole"] if whole else bank[g][arm]["all"] for g in GROUPS}
    warnings = []
    if cuts["switches"][method]["opposite"]:
        warnings.append("opposite")
    for group in ("controls", "other_requests"):
        if cuts[group][method]["unexpected"]:
            warnings.append("unexpected_" + group)
    if whole:
        return warnings
    if any(c[method]["partial_proposal"] for c in cuts.values()):
        warnings.append("partial_proposal")
    if cuts["switches"][method + "_vs_turbo"]["lost"]["correct_direction"]:
        warnings.append("lost_correct_direction")
    if method == "agreement":
        # Risk is a union per publication, not a sum of overlapping flags.
        if not any(c[method + "_vs_turbo"]["lost"]["risky"] for c in cuts.values()):
            warnings.append("no_risk_reduction")
    else:
        local = bank["local_off"][arm]["first_complete"]
        if local[method]["correct_direction"] <= local["turbo"]["correct_direction"]:
            warnings.append("no_local_off_gain")
    return warnings


def summarize(rows, logits):
    """Compare fixed votes, without selecting signals by reference or Turbo.

    The four main outcomes partition n; risky and partial_proposal overlap.
    A correct direction on a partial is still a veto. Gains and losses refer
    to the presence of each flag, including undesirable ones. An agreement
    can only remove Turbo proposals, so it must reduce risk, not add hits.
    """
    try:
        votes = _votes(logits)
        require(type(rows) is tuple, "wic1_rows")
        inputs._check_rows(rows, SIGNALS)
        # Exhaust SC2's shared ordinal, label and clip validation. Placeholder
        # strings never enter the directional comparison.
        empty = ("",) * SIGNALS
        banks = {}
        start = 0
        for name, checked in sc._waves(rows, empty, empty):
            waves = [_wave(r, votes) for r in rows[start : start + len(checked)]]
            start += len(waves)
            banks[name] = {
                g: _group(waves, g) for g in (*GROUPS, "local_off", "off_literal")
            }
        blocked = {
            method: [
                f"{name}.{arm}.{reason}"
                for name, bank in banks.items()
                for arm in (q17.ARMS if method == "agreement" else ("whole", *q17.ARMS))
                for reason in _alerts(bank, arm, method)
            ]
            for method in METHODS
        }
        return dict(
            waves=len(rows),
            signals=SIGNALS,
            banks=banks,
            blocked_by=blocked,
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
        )
    except (
        Invalid,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        raise Invalid("wic1_score") from None

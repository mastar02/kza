"""AP956. Synthetic BA1 whole waves and original BA14 publications.

The caller authenticates the inventory, order, margins and frame counts.
A missing score means fewer than eight frames. Nothing here identifies the
origin of a clip, authorizes an action or measures a household effect.
"""

from collections import Counter
from math import isfinite
from typing import get_args

from corpus import EFFECTS
from experiment import require
import function_journey as fj
from function_journey_types import Goal
from sherpa_score import _grid

_GROUPS = (
    "all",
    "requests",
    "off",
    "other_requests",
    *get_args(Goal),
    "controls",
    *get_args(fj.Control),
)
_OFF = ("f02", "f04")


def _groups(key, case):
    require(
        type(case) is dict
        and all(type(k) is str for k in case)
        and all(type(case.get(k)) is str for k in ("id", "split", "expected"))
        and case.get("schema") == "nexa-synthetic-v1"
        and case["id"] == key
        and type(case.get("named")) is bool,
        "ap956_case",
    )
    tags = fj._annotation(case)
    request = tags["goal"] is not None
    require(
        case.get("request") is request
        and case.get("action") is (case["expected"] in EFFECTS)
        and (not request or case["named"])
        and all(
            k in case and type(case[k]) is type(v) and case[k] == v
            for k, v in tags.items()
        ),
        "ap956_role",
    )
    if not request:
        return "all", "controls", tags["control"]
    goal = tags["goal"]
    return "all", "requests", "off" if goal in _OFF else "other_requests", goal


def _finite(x):
    return type(x) is float and isfinite(x)


def _pair(counts):
    # Rows are whole-wave alarms. An unavailable view cannot be a negative.
    return dict(
        both=counts[True, True],
        gained=counts[False, True],
        lost=counts[True, False],
        neither=counts[False, False],
        omitted_positive=counts[True, None],
        omitted_negative=counts[False, None],
    )


def _threshold(rows, cut):
    first, any_clip = Counter(), Counter()
    alarms = duplicates = extra = later_only = first_unscored_later_alarm = 0
    for wave, deliveries in rows:
        whole = wave > cut
        initial = (
            None if not deliveries or deliveries[0] is None else deliveries[0] > cut
        )
        observed = [x > cut for x in deliveries if x is not None]
        count = sum(observed)
        first[whole, initial] += 1
        any_clip[whole, bool(count) if observed else None] += 1
        alarms += count
        duplicates += count > 1
        extra += max(0, count - 1)
        later_only += count > 0 and initial is False
        first_unscored_later_alarm += count > 0 and initial is None
    return dict(
        wave=sum(w > cut for w, _ in rows),
        first=first[True, True] + first[False, True],
        any=any_clip[True, True] + any_clip[False, True],
        clip_alarms=alarms,
        duplicate=duplicates,
        extra_alarms=extra,
        later_only=later_only,
        first_unscored_later_alarm=first_unscored_later_alarm,
        vs_first=_pair(first),
        vs_any=_pair(any_clip),
    )


def _panel(groups, cutoff):
    panel = {}
    for name, rows in groups.items():
        sizes = [(len(seq), seq.count(None)) for _, seq in rows]
        panel[name] = dict(
            n=len(rows),
            published=sum(n > 0 for n, _ in sizes),
            unpublished=sum(not n for n, _ in sizes),
            multiple=sum(n > 1 for n, _ in sizes),
            publications=sum(n for n, _ in sizes),
            short_clips=sum(m for _, m in sizes),
            all_short=sum(n == m > 0 for n, m in sizes),
            partial=sum(0 < m < n for n, m in sizes),
            first_available=sum(bool(seq) and seq[0] is not None for _, seq in rows),
            any_available=sum(n > m for n, m in sizes),
            margin=_threshold(rows, 0.0),
            strict=_threshold(rows, cutoff),
        )
    return panel


def _veto(total, threshold):
    veto = {}
    for view in ("wave", "first", "any"):
        false = sum(total[k][threshold][view] for k in ("controls", "other_requests"))
        reasons = {}
        if false:
            reasons["false_alarm"] = false
        if not total["off"][threshold][view]:
            reasons["no_off_alarm"] = 1
        veto[view] = reasons
    return veto


def report(cases, waves, clips, cutoff):
    """Compare alarms at >0 and >cutoff, never pooling views or thresholds.

    Groups overlap. Each view counts waves, including at most one false alarm
    per negative wave. Publications, short_clips, clip_alarms and extra_alarms
    count individual clips. Duplicate counts waves with multiple alarms.
    First always means ordinal one. Any uses at least one measured clip,
    with incomplete series flagged separately. Later_only requires a measured
    negative first clip. Missing first scores have their own later alarm count.

    In each paired comparison, gains and losses use only measured pairs.
    Omitted positives and negatives refer to the whole wave. Vetoes apply
    to the combined splits. No off alarm is a lack of positive evidence even
    if all target clips were absent. Earlier vetoes remain in force.
    """
    require(_finite(cutoff) and cutoff >= 0, "ap956_cutoff")
    require(
        type(cases) is type(waves) is type(clips) is dict
        and cases
        and all(type(k) is str for d in (cases, waves, clips) for k in d)
        and list(cases) == list(waves) == list(clips),
        "ap956_inventory",
    )
    valid = {k for split in fj.SPLITS for k, _ in _grid(split)}
    require(cases.keys() <= valid, "ap956_identity")
    splits = {s: {g: [] for g in _GROUPS} for s in fj.SPLITS}
    total = {g: [] for g in _GROUPS}
    for k, case in cases.items():
        groups = _groups(k, case)
        w, seq = waves[k], clips[k]
        require(_finite(w), "ap956_wave")
        require(
            type(seq) is tuple and all(x is None or _finite(x) for x in seq),
            "ap956_clips",
        )
        for group in groups:
            splits[case["split"]][group].append((w, seq))
            total[group].append((w, seq))
    combined = _panel(total, cutoff)
    return dict(
        synthetic_only=True,
        production_authorized_by_report=False,
        by_split={s: _panel(groups, cutoff) for s, groups in splits.items()},
        total=combined,
        veto={name: _veto(combined, name) for name in ("margin", "strict")},
    )

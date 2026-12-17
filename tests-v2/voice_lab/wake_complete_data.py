"""WN5. Split entire text families before conditioning or transforming training audio."""

from collections import Counter
from dataclasses import dataclass
from itertools import chain

import numpy as np

from experiment import require
from hybrid_run import encode, sha
import wake_address_data as old
import wake_complete_model as model
import wake_complete_window as endpoint
import wake_sequence_fit as base

HOLD = (1, 9, 17)
XROLES = (
    "on",
    "off",
    "on_polite",
    "off_polite",
    "past",
    "state",
    "payment",
    "rival",
    "quote",
    "negative",
    "retract",
    "continuation",
)
CUT = 0.99
F = endpoint.FRAME


@dataclass
class Split:
    train: list
    held: list
    diagnostics: list
    inventory: dict
    exposures: set
    windows: set


def _entries(first, extra):
    for i, (example, raw) in enumerate(first):
        line = example.line
        role = line.role
        expected = role if role in ("on", "off") else "reject"
        require(
            type(line.group) is int
            and 0 <= line.group < 60
            and role in old.ROLES
            and line.label == expected,
            "wn5_base",
        )
        part = "held" if line.group in base.model.HOLD else "train"
        yield "wn2", i, part, role, expected, raw
        if part == "train":
            yield "wn4a", i, part, role, expected, old.noise.apply(raw, i)
    for i, (e, raw) in enumerate(extra):
        expected = {
            "on": "on",
            "off": "off",
            "on_polite": "on",
            "off_polite": "off",
        }.get(e.role, "reject")
        require(
            type(e.group) is int
            and 0 <= e.group < 24
            and e.role in XROLES
            and e.label == expected,
            "wn5_extra",
        )
        part = "held" if e.group in HOLD else "train"
        yield "wn5x", i, part, e.role, expected, raw


def _exposures(pcm):
    require(
        type(pcm) is bytes
        and 0 < len(pcm) <= 2 * endpoint.FIT_MAX
        and len(pcm) % 2 == 0,
        "wn5_format",
    )
    padded = pcm + bytes(-len(pcm) % (2 * F))
    return {sha(pcm), sha(padded), sha(padded + bytes(2 * F * endpoint.EXTRA))}


def features(clip):
    require(
        type(clip) is np.ndarray
        and clip.ndim == 1
        and clip.dtype == np.float32
        and len(clip) % F == 0
        and 0 < len(clip) <= F * (endpoint.BUDGET + old.front.BEFORE)
        and np.isfinite(clip).all()
        and clip.min() >= -1
        and clip.max() < 1,
        "wn5_clip",
    )
    x = base.model.features(clip)
    model._window(x)
    return x


def _extract(session, rows):
    exposures, seen = set(), set()
    counts, schedule = Counter(), []
    groups = {"train": [], "held": []}
    windows = {k: Counter() for k in groups}
    missing = {k: Counter() for k in groups}
    usable = {k: Counter() for k in groups}
    diagnostics = []
    attempts = {k: Counter() for k in groups}
    for src, i, part, role, label, pcm in rows:
        pins = _exposures(pcm)
        require(pins.isdisjoint(exposures) and (src, i) not in seen, "wn5_repeat")
        exposures.update(pins)
        seen.add((src, i))
        counts[src, part, role] += 1
        attempts[part][label] += 1
        tr, clip = endpoint.window(session, pcm, fit=True)
        x = window_pin = None
        if clip is not None:
            x = features(clip)
            window_pin = sha(clip.astype("<f4", copy=False).tobytes())
            windows[part][window_pin] += 1
            groups[part].append((x, label))
            usable[part][label] += 1
        else:
            missing[part][tr["reason"]] += 1
        schedule.append([src, i, part, role, label, sha(pcm), tr, window_pin])
        if part == "held":
            diagnostics.append((src, role, label, x))
    require(windows["train"].keys().isdisjoint(windows["held"]), "wn5_window_leak")
    all_windows = set(chain.from_iterable(windows.values()))
    inventory = dict(
        entries=len(schedule),
        schedule_sha256=sha(encode(schedule)),
        exposure_sha256=sha(encode(sorted(exposures))),
        windows_sha256=sha(encode(sorted(all_windows))),
        repetitions={k: sum(v.values()) - len(v) for k, v in windows.items()},
        missing={k: dict(v) for k, v in missing.items()},
        eligible={k: dict(v) for k, v in attempts.items()},
        usable={k: dict(v) for k, v in usable.items()},
    )
    return Split(
        groups["train"], groups["held"], diagnostics, inventory, exposures, all_windows
    ), counts


def prepare(root, pin, producer):
    import wake_complete_bank as bank

    first = base.bank(root)
    extra = bank.verified(root, pin, producer)
    require(len(first) == 3240 and len(extra) == 1728, "wn5_banks")
    split, counts = _extract(old.front.engine(root), _entries(first, extra))
    expected = Counter(
        {
            (source, part, role): n
            for source, part, n, roles in (
                ("wn2", "train", 324, old.ROLES),
                ("wn2", "held", 36, old.ROLES),
                ("wn4a", "train", 324, old.ROLES),
                ("wn5x", "train", 126, XROLES),
                ("wn5x", "held", 18, XROLES),
            )
            for role in roles
        }
    )
    for part, size, rows in (("held", 540, split.held), ("train", 7344, split.train)):
        valid = len(rows)
        require(
            valid == sum(split.inventory["usable"][part].values())
            and valid + sum(split.inventory["missing"][part].values()) == size
            and sum(split.inventory["eligible"][part].values()) == size,
            "wn5_accounting",
        )
    require(
        counts == expected
        and len(split.diagnostics) == 540
        and split.inventory["entries"] == 7884
        and all(
            set(split.inventory["usable"][k]) == set(model.LABELS)
            for k in ("train", "held")
        ),
        "wn5_inventory",
    )
    return split


def decision(probs):
    require(
        type(probs) is tuple
        and len(probs) == 3
        and all(type(p) is float and 0 <= p <= 1 for p in probs)
        and abs(1 - sum(probs)) <= 1e-6,
        "wn5_probabilities",
    )
    return "on" if probs[0] >= CUT else "off" if probs[1] >= CUT else "reject"


def diagnostic(split, judge):
    totals = Counter()
    by_role = {}
    observations = []
    for src, role, label, x in split.diagnostics:
        probs = None if x is None else judge(x)
        prediction = "missing" if x is None else decision(probs)
        observations.append([src, role, label, probs])
        if label == "reject":
            key = {"missing": "unobserved_control", "reject": "refused_control"}.get(
                prediction, "exposed"
            )
        elif prediction == label:
            key = "correct_direction"
        else:
            key = {"missing": "unobserved_request", "reject": "refused_request"}.get(
                prediction, "inverted"
            )
        counts = by_role.setdefault(src, {}).setdefault(role, Counter())
        for group in (totals, counts):
            group["n"] += 1
            group["closed"] += int(x is not None)
            group["eligible"] += int(label != "reject")
            group[key] += 1
    return dict(
        scores_sha256=sha(encode(observations)),
        total=dict(totals),
        by_role={s: {k: dict(v) for k, v in a.items()} for s, a in by_role.items()},
    )

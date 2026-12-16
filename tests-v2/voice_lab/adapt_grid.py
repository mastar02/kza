"""SC2-G. Whole-wave paired wake diagnostics. No model fitting or selection."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from pathlib import Path

import numpy as np

import corpus
import ctc_crops
import experiment as exp
import measure
import rate_views
import spanish_inputs
import wake_contrast as wake
from adapt_window import FUTURE, PAST
from corpus import FRAME, HZ, digest
from experiment import Invalid, require
from light_losses_score import QUOTES

ARMS = ("p12", "adapted", "union", "intersection")
GROUPS = (
    "all",
    "requests",
    "off",
    "off_here",
    "off_escritorio",
    "room_off",
    "controls",
    "unnamed",
    "named_nonorders",
    "negated",
    "quotes",
)
PROFILES = ("near", "far", "pause", "overlap")
TAIL = 800 * HZ // 1000


def _inventory(bank, split):
    profiles = PROFILES[:2] if split == "tune" else PROFILES
    grid = exp.expected_grid(split, corpus.phrases(split), profiles)
    names = {"manifest.jsonl", *(k + ".wav" for k in grid)}
    require(
        bank.is_dir()
        and exp.outside(bank) == bank
        and {p.name for p in bank.iterdir()} == names,
        "sc2g_inventory",
    )
    files = {n: bank / n for n in names}
    require(
        all(
            not p.is_symlink() and p.is_file() and p.stat().st_nlink == 1
            for p in files.values()
        ),
        "sc2g_alias",
    )
    return exp.stamps(files)


def _bank(bank, split):
    before = _inventory(bank, split)
    pin = ctc_crops.BANKS[split]
    require(digest(bank / "manifest.jsonl") == pin, "sc2g_manifest")
    cases, info = exp.validate_bank(bank)
    require(
        info == dict(split=split, cases=len(cases), manifest_sha256=pin)
        and all(
            type(c[k]) is int
            for c in cases.values()
            for k in ("samples", "onset", "end")
        )
        and _inventory(bank, split) == before,
        "sc2g_validation",
    )
    return cases, info, before


def _pcm(fd, case, stamps):
    name = case["id"] + ".wav"
    data = spanish_inputs._pcm(fd, name, case["samples"], case["sha256"], stamps[name])
    pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / np.float32(32768)
    # A bytes-backed view also forbids turning writability back on in a callback.
    return np.frombuffer(pcm.tobytes(), dtype=np.float32)


def _window(item, frames):
    require(
        type(item) is dict and item.keys() == {"anchor", "decision", "margin"},
        "sc2g_observation",
    )
    anchor, decision, margin = item["anchor"], item["decision"], item["margin"]
    require(
        anchor is None or type(anchor) is int and 0 <= anchor < frames,
        "sc2g_anchor",
    )
    if anchor is None or anchor + FUTURE > frames:
        require(decision is None and margin is None, "sc2g_incomplete")
    else:
        require(
            type(decision) is int
            and decision == anchor + FUTURE
            and type(margin) is float
            and math.isfinite(margin),
            "sc2g_decision",
        )
    return item.copy()


def _pair(pcm, observe, stream, head):
    frames = len(pcm) // FRAME
    observed = _window(observe(pcm.view()), frames)
    scores = hashlib.sha256()
    count = 0

    def tap(vectors):
        nonlocal count
        value = head(vectors)
        scores.update(struct.pack("<f", value))
        count += 1
        return value

    vectors = stream(pcm)
    require(len(vectors) == frames, "sc2g_p12_length")
    reference = wake.scan(vectors, tap)
    require(count == frames - wake.fit.WINDOW + 1, "sc2g_p12_length")
    return dict(window=observed, p12=reference, p12_scores_sha256=scores.hexdigest())


def _crossings(row):
    a = row["p12"]["first"]
    w = row["window"]
    b = w["decision"] if w["margin"] is not None and w["margin"] > 0 else None
    present = [k for k in (a, b) if k is not None]
    return dict(
        p12=a,
        adapted=b,
        union=min(present, default=None),
        intersection=max(present) if len(present) == 2 else None,
    )


def _tags(case):
    yield "all"
    ref = measure.words(case["text"])
    if case["request"]:
        yield "requests"
        if case["expected"] == "room_off":
            yield "off"
            yield "room_off"
        elif case["expected"] == "off":
            yield "off"
            yield "off_escritorio" if "escritorio" in ref else "off_here"
        return
    yield "controls"
    yield "named_nonorders" if case["named"] else "unnamed"
    if rate_views.markers(ref):
        yield "negated"
    if int(case["id"].split("-")[2]) in QUOTES[case["split"]]:
        yield "quotes"


def _states(keys, arm, cases, first):
    times = {k: first[k][arm] * FRAME for k in keys if first[k][arm] is not None}
    early = {k for k, t in times.items() if t <= cases[k]["onset"]}
    late = {k for k, t in times.items() if t > cases[k]["end"] + TAIL}
    return dict(
        any=set(times), premature=early, late=late, timely=set(times) - early - late
    )


def _group(keys, cases, first, rows):
    windows = [rows[k]["window"] for k in keys]
    diffs = [
        (first[k]["adapted"] - first[k]["p12"]) * 80
        for k in keys
        if first[k]["intersection"] is not None
    ]
    result = dict(
        n=len(keys),
        window=dict(
            no_anchor=sum(w["anchor"] is None for w in windows),
            short_tail=sum(
                w["anchor"] is not None and w["decision"] is None for w in windows
            ),
            decisions=sum(w["decision"] is not None for w in windows),
            left_padded=sum(
                w["decision"] is not None and w["anchor"] < PAST for w in windows
            ),
            tied_margin=sum(w["margin"] == 0 for w in windows),
        ),
        paired=dict(
            both=len(diffs),
            neither=sum(first[k]["union"] is None for k in keys),
            p12_first=sum(d > 0 for d in diffs),
            adapted_first=sum(d < 0 for d in diffs),
            same_frame=diffs.count(0),
            delta_ms=measure.percentiles(diffs, signed=True),
        ),
    )
    states = {arm: _states(keys, arm, cases, first) for arm in ARMS}
    base = states["p12"]
    result["paired"].update(
        p12_only=len(base["any"] - states["adapted"]["any"]),
        adapted_only=len(states["adapted"]["any"] - base["any"]),
        both_timely=len(base["timely"] & states["adapted"]["timely"]),
    )
    for arm, state in states.items():
        result[arm] = dict(
            any=len(state["any"]),
            missed=len(keys) - len(state["any"]),
            timely=len(state["timely"]),
            premature=len(state["premature"]),
            late=len(state["late"]),
            any_added=len(state["any"] - base["any"]),
            any_removed=len(base["any"] - state["any"]),
            timely_gained=len(state["timely"] - base["timely"]),
            timely_lost=len(base["timely"] - state["timely"]),
            premature_added=len(state["premature"] - base["premature"]),
            late_added=len(state["late"] - base["late"]),
            timely_from_onset_ms=measure.percentiles(
                [
                    (first[k][arm] * FRAME - cases[k]["onset"]) / 16
                    for k in state["timely"]
                ]
            ),
        )
    return result


def _blockers(split, groups, arm):
    req, off = groups["requests"][arm], groups["off"][arm]
    checks = {
        "lost_timely_request": req["timely_lost"],
        "new_premature": req["premature_added"],
        "new_late": req["late_added"],
        "new_unnamed": groups["unnamed"][arm]["any_added"],
        "new_named_nonorder": groups["named_nonorders"][arm]["any_added"],
        "no_off_gain": groups["off"]["n"]
        and off["timely_gained"] <= off["timely_lost"],
        "no_unseen_voice_gain": split == "holdout"
        and req["timely_gained"] <= req["timely_lost"],
    }
    return [code for code, blocked in checks.items() if blocked]


def _summarize(info, cases, rows):
    require(rows.keys() == cases.keys(), "sc2g_rows")
    first = {k: _crossings(rows[k]) for k in cases}
    evidence = hashlib.sha256()
    groups = {g: [] for g in GROUPS}
    for k, c in cases.items():
        evidence.update(
            (
                json.dumps(
                    [k, c["sha256"], rows[k]],
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            ).encode()
        )
        for group in _tags(c):
            groups[group].append(k)

    def aggregate(profile):
        return {
            name: _group(
                [k for k in keys if profile is None or cases[k]["profile"] == profile],
                cases,
                first,
                rows,
            )
            for name, keys in groups.items()
        }

    totals = aggregate(None)
    split = info["split"]
    return dict(
        schema="nexa-synthetic-sc2-grid-v1",
        synthetic_only=True,
        opens_reserve=False,
        production_authorized_by_report=False,
        bank=info,
        results_sha256=evidence.hexdigest(),
        groups=totals,
        profiles={
            p: aggregate(p)
            for p in PROFILES
            if any(c["profile"] == p for c in cases.values())
        },
        blockers={arm: _blockers(split, totals, arm) for arm in ARMS[1:]},
    )


def evaluate(root: Path, split: str, observe, reverse: bool) -> dict:
    """Score a complete pinned bank. Reverse only the traversal of whole waves."""
    require(type(split) is str and split in ("tune", "guard", "holdout"), "sc2g_split")
    require(
        (HZ, FRAME, PAST, FUTURE, wake.fit.WINDOW) == (16000, 1280, 5, 15, 12)
        and wake.GATE_F32 == float(np.float32(0.9)),
        "sc2g_contract",
    )
    require(type(reverse) is bool and callable(observe), "sc2g_arguments")
    try:
        require(
            isinstance(root, Path) and root.is_absolute() and exp.outside(root) == root,
            "sc2g_root",
        )
        bank, assets = root / split, root / "assets"
        cases, info, stamps = _bank(bank, split)
        fixed = wake.fixed_inputs(assets, False)
        paths, _, _ = fixed
        stream = wake.Stream(paths)
        head = wake.detector(paths[wake.REFERENCE])
        rows = {}
        fd = os.open(bank, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for key in reversed(cases) if reverse else cases:
                pcm = _pcm(fd, cases[key], stamps)
                rows[key] = _pair(pcm, observe, stream, head)
        finally:
            os.close(fd)
        require(
            wake.fixed_inputs(assets, False) == fixed
            and _bank(bank, split) == (cases, info, stamps),
            "sc2g_changed",
        )
        return _summarize(info, cases, rows)
    except Invalid:
        raise
    except Exception:
        raise Invalid("sc2g_failed") from None

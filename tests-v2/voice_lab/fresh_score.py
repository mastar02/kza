"""HF2. Paired first crossings on the complete synthetic grid, in memory."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections import Counter

import fresh_wake as bank
import hybrid_wake as hf
import measure
from experiment import require

SCHEMA = "nexa-fresh-score-v1"
RECIPE = "e31da81800bdbe435ee3e6ca7d66b1069482296f469e2fb1936a2724e70fb7fd"
ARMS = ("p12", "supplement", "lm1")
SAMPLES_MS = 16
GRACE = 800 * SAMPLES_MS
_TIMES = ("source_start", "source_end", "end", "room_end", "mix_end", "samples")
_TV = ("background_start", "background_onset", "background_end", "overlap_samples")
_MARKS = ("missing", "no_name", "before", "during", "after", "end_unknown")


def _fields(obj, keys):
    return (
        type(obj) is dict
        and all(type(key) is str for key in obj)
        and obj.keys() == set(keys)
    )


def _index(x):
    return type(x) is int and 0 <= x < 2**32


def _gain(x, limit):
    return type(x) is float and math.isfinite(x) and 0 < x <= limit


def _marks(meta, pause):
    start, stop = meta["source_start"], meta["source_end"]
    onset, end = meta["onset"], meta["end"]
    left, right = meta["name_onset"], meta["name_end"]
    mention = meta["group"] == "mention"
    # Each call to synth returns at least 320 samples. Its active interval
    # can be shorter, including arbitrarily much leading/trailing silence.
    require(
        start <= onset < end <= stop and stop - start >= 320,
        "hf2_target",
    )
    # A feasible splice must leave enough samples for the next fragment
    # and its last active sample. A mention has a separate prefix as well.
    first_stop = max(start + 320, onset + 1)
    last_start = min(stop - 320, end - 1)
    if mention or pause:
        require(first_stop + 320 * mention + pause <= last_start, "hf2_splice")
    if meta["group"] == "phonetic":
        require(left is None and right is None, "hf2_rival_marks")
        return
    require(
        _index(left) and (left >= first_stop if mention else left == onset),
        "hf2_name_start",
    )
    if mention or pause:
        require(
            _index(right) and left < right and right + pause <= last_start,
            "hf2_name_end",
        )
    else:
        require(right is None, "hf2_continuous_name")


def _case(case, meta, recipe):
    item, voice = case.item, case.voice
    profile = bank.PROFILES.index(case.profile)
    tv = case.profile == "tv_mix"
    phase = (113 + 71 * voice + 43 * case.pair + 320 * profile) % bank.FRAME
    pause = bank.PAUSES[(voice + case.pair) % 4] if case.profile == "pause_echo" else 0
    expected = dict(
        schema=bank.SCHEMA,
        id=case.key,
        voice=voice,
        item=item,
        pair=case.pair,
        group=case.group,
        intent=case.intent,
        text=recipe["items"][item]["text"],
        profile=case.profile,
        named=case.group in ("request", "named_nonorder"),
        request=case.group == "request",
        phase=phase,
        onset=bank.LEAD * bank.FRAME + phase,
        length_scale=round(
            bank.VOICES[voice][2] * recipe["profiles"][profile]["length_factor"], 6
        ),
        pause_ms=pause,
    )
    fields = (
        *expected,
        *_TIMES,
        "seed",
        "name_onset",
        "name_end",
        "direct_gain",
        "mix_gain",
        "pcm_sha256",
    )
    if tv:
        fields += (*_TV, "background_voice", "background_gain")
    require(
        _fields(meta, fields)
        and all(type(meta[k]) is type(v) and meta[k] == v for k, v in expected.items())
        and type(meta["seed"]) is list
        and all(type(n) is int for n in meta["seed"])
        and meta["seed"] == [*bank.SEED, voice, case.pair, profile]
        and type(meta["pcm_sha256"]) is str
        and re.fullmatch("[a-f0-9]{64}", meta["pcm_sha256"])
        and all(_index(meta[k]) for k in _TIMES)
        and _gain(meta["mix_gain"], 1.0)
        and _gain(meta["direct_gain"], recipe["direct_limit"] / bank.EDGE),
        "hf2_metadata",
    )
    _marks(meta, pause * SAMPLES_MS)
    if tv:
        require(
            all(_index(meta[k]) for k in (*_TV, "background_voice"))
            and meta["background_voice"] == (voice + 1) % len(bank.VOICES)
            and _gain(meta["background_gain"], recipe["background_limit"] / bank.EDGE),
            "hf2_tv",
        )
        background = meta["onset"] - recipe["background_lead_ms"] * SAMPLES_MS
        overlap = min(meta["end"], meta["background_end"]) - meta["onset"]
        require(
            meta["background_start"] <= meta["background_onset"] == background
            and 0 < meta["overlap_samples"] <= overlap,
            "hf2_tv_extent",
        )
    echo = 0 if case.profile == "brisk" else bank.ECHOES[-1][0] * SAMPLES_MS
    padding = meta["samples"] - bank.TAIL * bank.FRAME - meta["mix_end"]
    require(
        meta["room_end"] == meta["source_end"] + echo
        and meta["mix_end"] == max(meta["room_end"], meta.get("background_end", 0))
        and meta["samples"] % bank.FRAME == 0
        and 0 <= padding < bank.FRAME,
        "hf2_extent",
    )


def _first(row, samples):
    require(
        _fields(row, ("frames", "first"))
        and _index(row["frames"])
        and row["frames"] * bank.FRAME == samples
        and _fields(row["first"], hf.ARMS)
        and all(
            t is None or (_index(t) and hf.WARMUP < t <= row["frames"])
            for t in row["first"].values()
        ),
        "hf2_row",
    )
    first = row["first"]
    a, b, union, candidate, symmetric = (first[k] for k in hf.ARMS)
    # The P12 branch of the symmetric detector is a subset of P12. Crossing
    # both individual gates within a live six-frame history guarantees support.
    never = row["frames"] + 1
    require(
        (union or never) == min(a or never, b or never)
        and (candidate or never) == min(a or never, symmetric or never)
        and (symmetric or never) >= (union or never)
        and (
            not (a and b)
            or abs(a - b) >= hf.RECENT
            or (symmetric or never) <= max(a, b)
        ),
        "hf2_incoherent",
    )
    return first


def _event(meta, first):
    if first is None:
        return dict(first=None, timing="missing", name="missing")
    end = bank.FRAME * first
    if end <= meta["onset"]:
        timing = "premature"
    elif end <= meta["end"] + GRACE:
        timing = "in_window"
    else:
        timing = "late"
    if meta["name_onset"] is None:
        name = "no_name"
    elif end <= meta["name_onset"]:
        name = "before"
    elif meta["name_end"] is None:
        name = "end_unknown"
    elif end <= meta["name_end"]:
        name = "during"
    else:
        name = "after"
    return dict(first=first, timing=timing, name=name)


def _changes(item):
    a, b = item["arms"]["p12"], item["arms"]["supplement"]
    if a["first"] == b["first"]:
        return []
    # Supplement contains P12. Differences can only add or advance a crossing.
    new = a["first"] is None
    changes = ["new_crossing" if new else "advanced"]
    if b["timing"] == "premature" or b["name"] == "before":
        changes.append("unsafe_advance")
    if item["group"] == "request":
        if b["timing"] == "in_window" and a["timing"] != "in_window":
            changes.extend(["timely_gained", "new_timely" if new else "late_to_timely"])
        if a["timing"] == "in_window" and b["timing"] != "in_window":
            changes.append("timely_lost")
    elif new:
        changes.append("new_" + item["group"])
    return changes


def _slice(items):
    n = len(items)
    calls = [item for item in items if item["group"] == "request"]
    arms = {}
    for arm in ARMS:
        stamps = [item["arms"][arm] for item in items]
        timing = Counter(s["timing"] for s in stamps)
        marks = Counter(s["name"] for s in stamps)
        timely = [c for c in calls if c["arms"][arm]["timing"] == "in_window"]
        arms[arm] = {
            "crossed": measure.rate(n - timing["missing"], n),
            **{
                k: measure.rate(timing[k], n)
                for k in ("premature", "in_window", "late")
            },
            "name": {k: marks[k] for k in _MARKS},
            "request_crossed": measure.rate(
                sum(c["arms"][arm]["first"] is not None for c in calls), len(calls)
            ),
            "timely_requests": measure.rate(len(timely), len(calls)),
            "timely_after_onset_ms": measure.percentiles(
                [
                    (c["arms"][arm]["first"] * bank.FRAME - c["onset"]) / SAMPLES_MS
                    for c in timely
                ]
            ),
        }
    deltas = []
    for call in calls:
        a, b = call["arms"]["p12"], call["arms"]["supplement"]
        if a["timing"] == b["timing"] == "in_window":
            deltas.append((b["first"] - a["first"]) * bank.FRAME / SAMPLES_MS)
    counts = Counter(change for item in items for change in item["changes"])
    return dict(
        n=n,
        requests=len(calls),
        arms=arms,
        paired={k: counts[k] for k in _CHANGES},
        timely_delta_ms=measure.percentiles(deltas, signed=True),
    )


def _pairs(items):
    matched = {}
    for item in items:
        if item["group"] in ("request", "phonetic"):
            key = (item["voice"], item["pair"], item["profile"])
            matched.setdefault(key, {})[item["group"]] = item["arms"]
    result = {}
    for arm in ARMS:
        counts = Counter(
            (
                pair["request"][arm]["timing"] == "in_window",
                pair["phonetic"][arm]["first"] is not None,
            )
            for pair in matched.values()
        )
        result[arm] = dict(
            n=len(matched),
            request_only=counts[True, False],
            rival_only=counts[False, True],
            both=counts[True, True],
            neither=counts[False, False],
        )
    return result


_RISKS = (
    "timely_lost",
    "unsafe_advance",
    "new_phonetic",
    "new_mention",
    "new_named_nonorder",
)
_CHANGES = (
    "new_crossing",
    "advanced",
    "timely_gained",
    "new_timely",
    "late_to_timely",
    *_RISKS,
)


def summarize(cases, rows):
    """Validate the entire HF2 grid and compare the only registered candidate."""
    recipe = bank.recipe()
    raw = json.dumps(recipe, sort_keys=True, separators=(",", ":"), allow_nan=False)
    grid = list(bank.grid())
    keys = [case.key for case in grid]
    require(
        hashlib.sha256(raw.encode()).hexdigest() == RECIPE
        and bank.FRAME == hf.FRAME == 1280
        and (hf.WARMUP, hf.RECENT, hf.CAP, hf.ODDS) == (11, 6, 0.99, 19.0)
        and hf.GATE == struct.unpack("<f", struct.pack("<f", 0.9))[0]
        and hf.ARMS == ("p12", "lm1", "union", "supplement", "symmetric")
        and len(set(keys)) == len(keys) == 512
        and all(_fields(data, keys) and list(data) == keys for data in (cases, rows)),
        "hf2_grid",
    )
    by_id = {}
    for case in grid:
        key = case.key
        meta = cases[key]
        _case(case, meta, recipe)
        first = _first(rows[key], meta["samples"])
        item = {
            k: meta[k]
            for k in (
                "voice",
                "item",
                "pair",
                "profile",
                "group",
                "intent",
                "onset",
                "end",
                "name_onset",
                "name_end",
            )
        }
        item["arms"] = {arm: _event(meta, first[arm]) for arm in ARMS}
        item["changes"] = _changes(item)
        by_id[key] = item
    require(len({m["pcm_sha256"] for m in cases.values()}) == 512, "hf2_reused_pcm")
    changes = {
        kind: [key for key, item in by_id.items() if kind in item["changes"]]
        for kind in _CHANGES
    }
    blocked = {kind: changes[kind].copy() for kind in _RISKS if changes[kind]}
    blockers = list(blocked)
    if not changes["new_timely"]:
        blockers.append("no_new_timely")
    items = list(by_id.values())
    result = dict(
        schema=SCHEMA,
        synthetic_only=True,
        production_authorized_by_report=False,
        opens_reserve=False,
        cases=len(items),
        reference="p12",
        candidate="supplement",
        diagnostic="lm1",
        blockers=blockers,
        blocked_ids=blocked,
        changes=changes,
        summary=_slice(items),
        rival_pairs=_pairs(items),
        by_id=by_id,
    )
    for label in ("group", "voice", "profile", "intent"):
        groups = {}
        for item in items:
            groups.setdefault(str(item[label]), []).append(item)
        result["by_" + label] = {k: _slice(bucket) for k, bucket in groups.items()}
    return result

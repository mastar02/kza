"""FT59-A. Reconstruct the exact synthetic FJ2 (.52) order publications in RAM.

The independent baseline seal binds the merged readings, not the audio. The
caller supplies the 16 acquisition seals. Each unique crop is resolved against
the original BA1 wave and pinned by the publication's unpadded f32le digest.
No assumptions about admission, intelligibility or authorization are needed.
"""

from pathlib import Path

import numpy as np

from experiment import require
from hybrid_run import encode, sha
import journey_crops as crops
from journey_identity import digest
import journey_inputs as inputs
from journey_onset import _geometry
import journey_pair as pair
import journey_run as run

BINARY = "fd2013b4b53466d7675ab14b5b7574569058a5af"
BASELINE = "b9b7ababf8afae487c026ce0608e8ce52a70e96202dce57bc73762f262096940"
_GROUPS = (
    ("reference", ("ref53f",), 80, 44),
    ("variant", ("var53f0", "var53f1"), 142, 88),
    ("control", tuple(f"ctl53f{i}" for i in range(13)), 982, 180),
)


def _plan(specs):
    require(type(specs) is list and len(specs) == len(_GROUPS), "ft59a_groups")
    seen = set()
    plan = []
    for group, (_, labels, _, _) in zip(specs, _GROUPS, strict=True):
        require(type(group) is list and len(group) == len(labels), "ft59a_batches")
        entries = []
        for value, label in zip(group, labels, strict=True):
            require(type(value) is str, "ft59a_spec")
            name, _, pin = value.partition("=")
            require(name == label and digest(pin) and pin not in seen, "ft59a_pin")
            seen.add(pin)
            entries.append((label, pin))
        plan.append(entries)
    return plan


def _baseline(root, cases, plan):
    readings = {}
    for entries, (arm, _, size, _) in zip(plan, _GROUPS, strict=True):
        specs = [f"{name}={pin}" for name, pin in entries]
        meta, _, group = pair._series(root, cases, specs)
        keys = [k for k, c in cases.items() if c["cohort"] == arm]
        require(
            meta["binary"] == BINARY
            and dict(meta["options"], batch=0) == dict(inputs.DEFAULTS, arm=arm)
            and len(keys) == size
            and list(group) == keys,
            "ft59a_series",
        )
        readings.update(group)
    require(
        readings.keys() == cases.keys() and sha(encode(readings)) == BASELINE,
        "ft59a_baseline",
    )
    return {k: readings[k] for k in cases}


def _publication(root, case, row, reading, pcm):
    require(
        row["case"] == reading["condition"] and row["case"]["id"] == case["id"],
        "ft59a_binding",
    )
    commands = []
    for i, event in enumerate(row["events"]):
        if event["event"] == "publication":
            kind = event["body"]["kind"]
            require(type(kind) is int and kind in (1, 2, 3, 5), "ft59a_kind")
            if kind in (1, 5):
                commands.append(i)
    bits = reading["bits"]
    require(len(commands) <= 1 and bits["command"] is bool(commands), "ft59a_count")
    if not commands:
        return None

    # The absolute event index may follow one or more ambient publications.
    index = commands[0]
    pub = row["events"][index]["body"]
    tracks = crops._tracks(root, case, "solo")
    interval = crops._intervals(case, row, tracks)[index]
    require(
        interval["status"] == "unique"
        and pub["room"] == case["room"] == "escritorio"
        and bits["desk"] is True
        and bits["coverage"] is interval["complete"]
        and type(pub["leading_speech_cut"]) is bool
        and type(pub["ambiguous"]) is bool
        and bits["ambiguous"] is pub["ambiguous"],
        "ft59a_location",
    )
    geometry = _geometry(case, row["case"], pub, interval)
    begin, end = geometry["begin"], geometry["end"]
    raw = tracks[pub["room"]][0][begin:end].tobytes()
    key = pub["pcm_sha256"]
    require(sha(raw) == key, "ft59a_pcm")
    # Back each immutable view with just the delivered bytes, never the full WAV.
    pcm.setdefault(key, np.frombuffer(raw, dtype="<f4"))
    return dict(
        key=key,
        kind=pub["kind"],
        begin=begin,
        end=end,
        complete=interval["complete"],
        leading_cut=pub["leading_speech_cut"],
        ambiguous=pub["ambiguous"],
    )


def load(root: Path, specs: list[list[str]]):
    """Return cases, distinct PCM, per-case delivery or None, and FJ2 readings.

    All mappings follow BA1 case order, with PCM keyed at its first use.
    A source ambiguity bit is preserved even when the interval itself is unique.
    """
    with run._evidence():
        plan = _plan(specs)
        cases = inputs.bank(root)
        baseline = _baseline(root, cases, plan)
        ledger = dict.fromkeys(cases)
        pcm = {}
        # _series authenticates and scores but intentionally drops the raw
        # events. Reopen the same sealed batches without repeating inference.
        for entries, (arm, _, _, expected) in zip(plan, _GROUPS, strict=True):
            count = 0
            for n, (label, pin) in enumerate(entries):
                _, rows, _, idx = run.verified(
                    root, root / ("fj1-" + label), pin, cases
                )
                options = dict(inputs.DEFAULTS, arm=arm, batch=n)
                require(
                    idx["binary"]["test"] == inputs.TEST
                    and idx["binary"]["git"] == BINARY
                    and encode(idx["options"]) == encode(options)
                    and [r["case"] for r in rows] == inputs.schedule(cases, options),
                    "ft59a_schedule",
                )
                for row in rows:
                    key = row["case"]["id"]
                    entry = _publication(root, cases[key], row, baseline[key], pcm)
                    ledger[key] = entry
                    count += entry is not None
            require(count == expected, "ft59a_inventory")
        ordered = {e["key"]: pcm[e["key"]] for e in ledger.values() if e is not None}
        return cases, ordered, ledger, baseline

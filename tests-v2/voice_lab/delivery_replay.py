"""FT59-I. A sealed panel of five offline readers and one native observation.

The engine that made the original synthetic first pass did *not* get a
second try. Its single result is held fixed for comparison with each order
of the independent readers. These are paired directions, not two trials.
No executable or model runs here. Only the test-house pins are accepted.
"""

from pathlib import Path

import delivery_bank as bank
import delivery_native as native
import delivery_reads as offline
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
import transfer_reads
from voice_design_capture import BAD
import voice_design_pass as vd

PRODUCER = "7c9fe479d6b11b1c050d62529d13e397305fe936"
SOURCE = "895d9d487d35d7f12c3c176aee251c0d4bd6f6b3aff2752774decc81d2418b0e"
LEDGER = "64ea1ccce25e906df61e683a720758b9d2070ecbe78ac9d3d484525f49446a4d"
ORIGINAL = "82c222229d5db469ecb18d4541ea401a52bc6d651f1df653b3dacf40d38414d7"
SCORE = "d2a4c3c23380a9d4a78f11f4985ca6891e7831d887093e80e22e4eb25bc9d39d"
ALTERNATIVES = tuple(n for n in transfer_reads.NAMES if n != "turbo")


def _digest(value):
    return sha(encode(value))


def _original(root, cases, pcm, ledger):
    raw = native.load(root, offline.SPECS, cases, ledger)
    require(list(raw) == list(pcm) and _digest(raw) == ORIGINAL, "ft59i_original")
    primary = {}
    for key, text in raw.items():
        item = dict(text=text, status="ok" if text.strip() else "empty", tokens=None)
        vd._check("turbo", item)
        primary[key] = item
    require(_digest(offline._score(cases, ledger, primary)) == SCORE, "ft59i_score")
    return primary


def _producer_source(current):
    """Match the sealed FT59 reader, including its original binary registry."""
    source = dict(current, reader=dict(current["reader"], git=PRODUCER))
    # WK475 split out a separate launcher. Replay reads sealed journeys without
    # launching them. Only the complete 1c81a3f3 inventory maps back to V60.
    inventory = _digest(source)
    if inventory == "12b2a7b144f18b918c1a2abfdae0b61c4898e637d68c0a47055e7d120ee0fd0c":
        modules = dict(
            source["modules"],
            journey_run="25bc106effe7fcaf2991d03947ac613107c9594d39746b564f7fbb4c145ad6fd",
        )
        source = dict(source, modules=modules)
        inventory = _digest(source)
    # FJ2 and the subsequent build registrations extend only NATIVES.
    # Pin each complete source, never a registry subset or a module in isolation.
    # Preserve the live inventory for the final drift check.
    if inventory in (
        "e7df9925cbf1fce43836edac35ab83bd3f0e6fea5f50f94e9380b3d527f493d6",
        "b8249b38aabcd131dafa0f952ea22adadf4e0cd1bf10b666188cf8d625af7fc2",
        "acfc4499c4cb69f0b45dc3136f8030b66cf8d05a0d5b8ebe08aae15477b0dda4",
        "0a8a2d8016c3bbc285d66b3178f198c875a15a2746891c05b58c467057c16c97",
    ):
        modules = dict(
            source["modules"],
            journey_pair="5dff6cd870544467e4d503b99bb1f046f6f95d02cbf28d828530cbf79d354ae5",
        )
        source = dict(source, modules=modules)
    require(_digest(source) == SOURCE, "ft59i_source")
    return source


def _load(root, pins):
    stage.private(root, folder=True)
    current = offline._source()
    version = _digest(current)
    source = _producer_source(current)
    cases, pcm, ledger, baseline = bank.load(root, offline.SPECS)
    require(
        _digest(baseline) == offline.BASELINE and _digest(ledger) == LEDGER,
        "ft59i_inputs",
    )
    inputs = cases, pcm, ledger
    original = _original(root, *inputs)
    readings = {"turbo": (original, original)}
    products = []
    for name, pin in pins.items():
        folder = root / ("ft59r-" + name)
        engine, run = offline._stored(folder, pin, name, source)
        require(_digest(engine) == offline.CONTEXT[name], "ft59i_engine")
        files = offline._outputs(source, name, engine, inputs, run)
        products.append((folder, pin, files))
        # Reuse the exact record after authenticating the complete pass.
        a, b = run["passes"]
        readings[name] = (
            {r["key"]: r["read"] for r in a},
            {r["key"]: r["read"] for r in reversed(b)},
        )
    keys = list(pcm)
    require(
        all(list(v) == keys for pair in readings.values() for v in pair), "ft59i_grid"
    )
    del inputs, pcm
    c2, p2, l2 = offline._inventory(root)
    require(
        list(c2.items()) == list(cases.items())
        and list(p2) == keys
        and encode(list(l2.items())) == encode(list(ledger.items()))
        and original == _original(root, c2, p2, l2),
        "ft59i_drift",
    )
    for folder, pin, files in products:
        vd._verify(folder, pin, files)
    require(version == _digest(offline._source()), "ft59i_version")
    return cases, ledger, baseline, readings


def load(root: Path, pins: dict):
    """Read one or more alternatives, always paired with the native first pass."""
    require(
        isinstance(root, Path)
        and type(pins) is dict
        and 0 < len(pins) <= len(ALTERNATIVES)
        and all(
            type(k) is str
            and k in ALTERNATIVES
            and type(v) is str
            and vd.PINS.fullmatch(v)
            for k, v in pins.items()
        )
        and len(set(pins.values())) == len(pins),
        "ft59i_pins",
    )
    try:
        return _load(root, {n: pins[n] for n in ALTERNATIVES if n in pins})
    except (OSError, *BAD):
        raise Invalid("ft59i_invalid") from None

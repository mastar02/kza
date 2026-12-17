"""BA15-I. Authenticate one new synthetic cache and both ordered capture passes.

The native observation has no screen. Its timing is retained in every replay.
VAD and subordinate scores are cache-only, not columns of the event trace.
"""

from pathlib import Path
import re
import struct

import addressed_bank as bank
import addressed_probe as probe
import experiment as exp
import live_cache as cache
import live_inputs as live
import rearm_proof_inputs as evidence
import rebind_reads as binder
from endpoint_reads import ORT, VAD
from experiment import Invalid, require

MANIFEST = "44f21b682cc3f2bfa4d59a0a6354276092737caab9b622905e32c32f369e5dcf"
BANK = "ba15-bank-a"
CASES, FRAMES = 1152, 143349
NATIVE, REPLAY = "rc51ba15n1", "rc51ba15r1"


def _cases(root):
    for name in (BANK, "ba15-bank-b"):
        bank.verify(root, root / name, MANIFEST)
    raw = cache.read(root / BANK, "manifest.jsonl", MANIFEST)
    cases = live.stream.mapping(raw)
    require(
        len(cases) == CASES
        and sum(c["samples"] for c in cases.values()) == FRAMES * evidence.FRAME
        and all(c["clipped"] == 0 for c in cases.values()),
        "ba15_population",
    )
    return cases


def _inventory(root, spec, expected):
    require(
        type(spec) is tuple
        and len(spec) == 4
        and all(type(x) is str for x in spec)
        and spec[0] == expected
        and all(re.fullmatch(r"[0-9a-f]{64}", spec[i]) for i in (1, 3))
        and re.fullmatch(r"[0-9a-f]{40}", spec[2]),
        "ba15_producer",
    )
    name, seal, commit, binary = spec
    folder = root / name
    native = name == NATIVE
    stems = (
        ["native-" + BANK]
        if native
        else [
            f"{label}-{BANK}-{arm}"
            for label, arms in zip(
                live.PASSES, (live.home.ARMS, reversed(live.home.ARMS)), strict=True
            )
            for arm in arms
        ]
    )
    files = [stem + ext for stem in stems for ext in cache.RUN]
    if native:
        files.append(BANK + ".json")
    pins = cache.inventory(folder, seal, files, commit, binary)
    # The optional stdout logs are not inputs. Never open or hash them.
    extras = {p.name for p in folder.iterdir()} - {"CHECKSUMS", *pins}
    require(extras <= {stem + ".log" for stem in stems}, "ba15_listing")
    return pins


def _run(folder, pins, label, arm, *, source, cases, key, pin, clock, native=False):
    events, meter, usage = live.load(
        folder,
        pins,
        label,
        arm,
        source,
        cases,
        dict(manifest_sha256=MANIFEST),
        key,
        pin,
        native=native,
    )
    require(list(events) == list(clock), "trace_inventory")
    for k, event in events.items():
        # The transfer to _parity is only defined for zero or one delivery.
        require(len(event["clips"]) <= 1, "ba15_multiple_deliveries")
        actual = clock[k]
        require(
            len(actual) == event["frames"]
            and binder.same(event["trace"], actual)
            and binder.same(event["max_wake_ms"], max(t[2] for t in actual)),
            "trace_mismatch",
        )
    return events, meter, usage


def _inputs(root, native, replay):
    cases = _cases(root)
    original = _inventory(root, native, NATIVE)
    repeated = _inventory(root, replay, REPLAY)
    # Both inventories require exactly the same pinned asset list.
    live.check_assets(root, root / NATIVE)
    adapters = {p: exp.digest(exp.ROOT / p) for p in binder.ADAPTERS}
    require(list(adapters.values()) == cache.format_v1.NEW_ADAPTERS, "adapter_source")
    pin = original[BANK + ".json"]
    archive = cache._archive(root / NATIVE, BANK + ".json", pin)
    key = archive["key"]
    require(
        key["ort"] == ORT
        and key["vad"] == VAD
        and type(archive["waves"]) is list
        and len(archive["waves"]) == CASES
        and all(
            type(w["signal"]["frames"]) is list and type(w["scores"]) is list
            for w in archive["waves"]
        ),
        "ba15_cache",
    )
    # live.load also checks requested and stored head identities, adapters,
    # policy, architecture, manifest and aggregate timings via check_cache.
    bound = dict(
        source=dict(runners=adapters),
        cases=cases,
        key=key,
        pin=pin,
        clock=live._clock(archive),
    )
    base, _, cost = _run(
        root / NATIVE, original, "native-" + BANK, "observe", native=True, **bound
    )
    for wave, event in zip(archive["waves"], base.values(), strict=True):
        wav = cache.read(root / BANK, event["id"] + ".wav", event["sha256"])
        # Both banks required canonical 44-byte headers. Verify the f32le
        # digest of every frame and the whole clip, plus all four heads.
        evidence.signal(wave, event, wav[44:])

    seals = dict(
        manifest=MANIFEST,
        cache=pin,
        native=list(native),
        replay=list(replay),
        native_files=original,
        replay_files=repeated,
    )
    return bound, base, cost, seals


def load(root: Path, native: tuple, replay: tuple):
    """Return the exact labels, forward events and two-pass aggregate evidence."""
    try:
        bound, base, native_cost, seals = _inputs(root, native, replay)
        cases = bound["cases"]
        runs, meters, costs, parity = [], [], {}, {}
        for label in live.PASSES:
            run, checks, usage = {}, {}, {}
            for arm in live.home.ARMS:
                run[arm], meter, usage[arm] = _run(
                    root / REPLAY,
                    seals["replay_files"],
                    f"{label}-{BANK}-{arm}",
                    arm,
                    **bound,
                )
                if arm != "current":
                    checks[arm] = meter
            runs.append(run)
            meters.append(checks)
            costs[label] = usage
            parity[label] = live.home._parity(cases, base, run["observe"])
        comparison = probe.compare(cases, tuple(runs), tuple(meters))
        return (
            cases,
            runs[0],
            dict(
                comparison=comparison,
                native_observe=parity,
                native_cost=native_cost,
                replay_cost=costs,
                frames=FRAMES,
                seals=seals,
            ),
        )
    except (
        AttributeError,
        IndexError,
        KeyError,
        OSError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
        struct.error,
    ):
        raise Invalid("ba15_inputs") from None

"""AC991. Bind the full synthetic BA1 inventory to FT58 and GP789 in memory."""

from dataclasses import dataclass
import json
from pathlib import Path

import bridge_proof_inputs as capture
from experiment import Invalid, require
from fresh_bank import to_wave
import function_journey as fj
import guard_pressure as gp
from hybrid_run import encode, sha
import journey_inputs as journey
import live_cache
import live_inputs as live
from name_cover import native_score
import sherpa_score
import ssl_guard as guard
import template_prefix_run as banks
import transfer_acoustics as acoustic


@dataclass(frozen=True, slots=True, repr=False)
class Bank:
    cases: dict
    waves: dict[str, bytes]
    frames: dict[str, tuple[acoustic.Frame, ...]]
    events: dict[str, dict]

    def binding(self) -> str:
        """Recompute all ordered views, including absences and both native clocks."""

        def records(view):
            # Hash one row at a time rather than duplicating the full trace.
            return [[key, sha(encode(row))] for key, row in view.items()]

        # Only the original inventory and the arms define traversal order.
        # Other pin maps are lookups. Missing source declarations are code errors.
        pins = dict(
            matrix=journey.MATRIX,
            manifests=fj.BANKS,
            native=live.NATIVE_SEAL,
            assets=live_cache.ASSETS,
            parity=live.PROOF,
            original=list(gp.ORIGINAL.items()),
            caches=gp.CACHES,
            pressure=guard._DONE,
            arms=list(gp.ARMS.items()),
        )
        try:
            snapshot = dict(
                **pins,
                cases=records(self.cases),
                waves=[[k, sha(v)] for k, v in self.waves.items()],
                frames=records(self.frames),
                events=[[a, records(v)] for a, v in self.events.items()],
            )
            return sha(encode(snapshot))
        except (ValueError, TypeError, AttributeError, OverflowError, RecursionError):
            raise Invalid("ac991_binding") from None


def _alignment(ticks, streams, key):
    require(
        len(ticks) == streams["original"][key]["frames"]
        and all(
            type(f) is acoustic.Frame
            and all(
                type(x) is float and 0 <= x <= 1 and native_score(x) == x for x in f
            )
            for f in ticks
        ),
        "ac991_frames",
    )
    # GP's JSON contains f32 promoted to f64 (rebind_reads). Compare without
    # rounding, including signed zero. Column 1 is the bank, never the P12 probe.
    scores = encode([(f.primary, f.bank) for f in ticks])
    current = encode([t[2] for t in streams["normal"][key]["trace"]])
    for arm, events in streams.items():
        event = events[key]
        require(event["id"] == key, "ac991_event")
        trace = event["trace"]
        require(encode([t[:2] for t in trace]) == scores, "ac991_scores")
        # KS826 checked each clock against its own cache. Only the historical
        # capture uses the old cache. Preserve the measured times unchanged.
        if arm not in ("original", "normal"):
            require(encode([t[2] for t in trace]) == current, "ac991_clock")


def _split(snapshot, split, keys, bank, seen):
    require(type(snapshot) is bytes, "ac991_snapshot")
    try:
        data = json.loads(snapshot, object_pairs_hook=gp.unique)
    except (ValueError, RecursionError):
        raise Invalid("ac991_input") from None
    require(type(data) is list and len(data) == 3, "ac991_snapshot")
    cases, streams, pcm = data
    require(
        type(cases) is dict
        and type(pcm) is dict
        and list(cases) == list(pcm) == keys
        and type(streams) is dict
        and list(streams) == list(gp.ARMS),
        "ac991_split",
    )
    for key, case in cases.items():
        require(
            type(case) is dict
            and case.get("id") == key
            and case.get("split") == split
            and type(case.get("samples")) is int
            and type(case.get("sha256")) is str
            and type(case.get("expected")) is str
            and type(case.get("named")) is bool,
            "ac991_case",
        )
        annotations = fj._annotation(case)
        require(case.keys().isdisjoint(annotations), "ac991_case")
        try:
            same = encode(case | annotations) == encode(bank.cases[key])
        except (ValueError, TypeError, OverflowError, RecursionError):
            raise Invalid("ac991_case") from None
        require(same, "ac991_case")
    for events in streams.values():
        require(type(events) is dict, "ac991_events")
        # The shared validator indexes frames before checking event keys and
        # expects every clip to be a mapping.
        require(
            all(
                type(e) is dict
                and "frames" in e
                and type(e.get("clips")) is list
                and all(type(c) is dict for c in e["clips"])
                for e in events.values()
            ),
            "ac991_events",
        )
        try:
            capture.validate_events(events, cases)
        except OverflowError:  # math.isfinite on an out-of-range JSON integer
            raise Invalid("ac991_events") from None
    for key, case in cases.items():
        raw = bank.waves[key]
        require(
            type(raw) is bytes
            and len(raw) == 2 * case["samples"]
            and sha(raw) == pcm[key]
            and pcm[key] not in seen
            and sha(to_wave(raw)) == case["sha256"],
            "ac991_pcm",
        )
        seen.add(pcm[key])
        _alignment(bank.frames[key], streams, key)
    for arm, events in streams.items():
        bank.events[arm].update(events)


def prepare(root: Path) -> Bank:
    """Read sealed inputs once per reader. Return FJ1 order, not GP split order."""
    require(isinstance(root, Path) and root.is_absolute(), "ac991_root")
    try:
        prepared = guard.prepare(root)
        frames = acoustic.load(root)
        cases, waves = banks._waves(root, "ba1", False)
    except OSError:
        raise Invalid("ac991_input") from None

    grid = {s: [k for k, _ in sherpa_score._grid(s)] for s in fj.SPLITS}
    keys = [k for group in grid.values() for k in group]
    require(
        type(prepared) is guard._Prepared
        and type(prepared.splits) is tuple
        and all(type(p) is tuple and len(p) == 2 for p in prepared.splits)
        and tuple(s for s, _ in prepared.splits) == tuple(gp.ORIGINAL)
        and len(grid) == len(fj.SPLITS)
        and grid.keys() == gp.ORIGINAL.keys()
        and {s: len(v) for s, v in grid.items()} == live_cache.BANKS
        and len(keys) == len(set(keys))
        and all(type(v) is dict and list(v) == keys for v in (cases, waves, frames)),
        "ac991_inventory",
    )
    require(all(type(t) is tuple for t in frames.values()), "ac991_frames")
    require(sum(map(len, frames.values())) == acoustic._FRAMES, "ac991_inventory")
    snapshots = dict(prepared.splits)
    bank = Bank(cases, waves, frames, {arm: {} for arm in gp.ARMS})
    seen = set()
    for split, ordered in grid.items():
        _split(snapshots[split], split, ordered, bank, seen)
    return bank

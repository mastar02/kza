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

        try:
            snapshot = dict(
                matrix=journey.MATRIX,
                manifests=fj.BANKS,
                native=live.NATIVE_SEAL,
                assets=live_cache.ASSETS,
                parity=live.PROOF,
                original=gp.ORIGINAL,
                caches=gp.CACHES,
                pressure=guard._DONE,
                arms=list(gp.ARMS.items()),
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
        type(ticks) is tuple
        and len(ticks) == streams["original"][key]["frames"]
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
    current = streams["normal"][key]["trace"]
    for arm, events in streams.items():
        event = events[key]
        require(event["id"] == key, "ac991_event")
        trace = event["trace"]
        require(encode([t[:2] for t in trace]) == scores, "ac991_scores")
        # KS826 checked each clock against its own cache. Only the historical
        # capture uses the old cache. Preserve the measured times unchanged.
        if arm not in ("original", "normal"):
            require(
                all(a[2] == b[2] for a, b in zip(trace, current, strict=True)),
                "ac991_clock",
            )


def _split(snapshot, split, keys, bank, seen):
    require(type(snapshot) is bytes, "ac991_snapshot")
    cases, streams, pcm = json.loads(snapshot, object_pairs_hook=gp.unique)
    require(
        type(cases) is dict
        and type(pcm) is dict
        and list(cases) == list(pcm) == keys
        and type(streams) is dict
        and list(streams) == list(gp.ARMS),
        "ac991_split",
    )
    for events in streams.values():
        require(type(events) is dict, "ac991_events")
        capture.validate_events(events, cases)
    for key, case in cases.items():
        annotations = fj._annotation(case)
        require(
            case["id"] == key
            and case["split"] == split
            and case.keys().isdisjoint(annotations)
            and encode(case | annotations) == encode(bank.cases[key]),
            "ac991_case",
        )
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
        grid = {s: [k for k, _ in sherpa_score._grid(s)] for s in fj.SPLITS}
        keys = [k for group in grid.values() for k in group]
        require(
            type(prepared) is guard._Prepared
            and tuple(s for s, _ in prepared.splits) == tuple(gp.ORIGINAL)
            and {s: len(v) for s, v in grid.items()} == live_cache.BANKS
            and all(type(v) is dict and list(v) == keys for v in (cases, waves, frames))
            and sum(map(len, frames.values())) == acoustic._FRAMES,
            "ac991_inventory",
        )
        snapshots = dict(prepared.splits)
        bank = Bank(cases, waves, frames, {arm: {} for arm in gp.ARMS})
        seen = set()
        for split, ordered in grid.items():
            _split(snapshots[split], split, ordered, bank, seen)
        return bank
    except (
        OSError,
        ValueError,
        TypeError,
        LookupError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        raise Invalid("ac991_input") from None

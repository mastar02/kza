"""FT73-I. Join frozen synthetic FT67 and FT57-BR observations in memory.

Read both directions, including divergent and truncated readings. Only the
first pause interval binds the IPA masks. All waves and all ASR intervals
stay in the ledger. No model session, new score or command is produced.
"""

import os
from pathlib import Path
import subprocess

import delivery_ipa as ipa
from experiment import Invalid, require
from hybrid_run import encode, sha
import journey_identity as identity
import journey_run as journey
import profile_stage as stage
import transfer_acoustics as acoustic
import transfer_reads as readers
import transfer_timing as timing
import transfer_veto as veto


PRODUCER = "a466ab8c500fd9940e001862df381fa2c677fec6"
# Canonical FT67 plan at PRODUCER with just source.git omitted. This includes
# the clean-tree flag, runner hashes, IPA modules, model hashes, rule and grid.
BASIS = "95cbeaf19138b247bae9204249babd13b230b9efe1e7fe0b4c8ce3cbe501f205"
BASELINE = "b9b7ababf8afae487c026ce0608e8ce52a70e96202dce57bc73762f262096940"


def _source(root):
    # _source checks model files by streaming digest and verifies the fit.
    paths, plan = ipa._source(root)
    source = plan["source"].copy()
    head = source.pop("git")
    require(
        identity.revision(head) and sha(encode(dict(plan, source=source))) == BASIS,
        "ft73i_source",
    )
    # Keep the actual reader revision for the drift check. Never rewrite a
    # field in the stored plan, including the original producer's revision.
    return head, paths, dict(plan, source=dict(source, git=PRODUCER))


def _phonetic(root, pin, plan):
    runs, peak, prior = ipa._restore(root / ipa.FOLDER, pin, plan)
    cases, base, layout, samples = ipa._inventory(root)
    require(
        len(cases) == 1204
        and list(cases) == list(base) == list(layout)
        and sha(encode(base)) == BASELINE,
        "ft73i_history",
    )
    # contrast checks the exact S16 bytes of every F32 key and the order
    # digest of each pass. Rebuild totals and the entire canonical index.
    totals = ipa._metrics(cases, base, layout, samples, runs)
    files = ipa._files(plan, runs, peak, totals)
    require(
        encode(prior) == files[ipa.REPORT] and sha(files[ipa.INDEX]) == pin,
        "ft73i_report",
    )
    return cases, base, layout, ipa.margins.masks(layout, *runs)


def _join(cases, layout, other, views, readings):
    require(
        encode(list(cases.items())) == encode(list(other.items()))
        and list(views) == ["short", "pause"]
        and all(type(c) is list and len(c) == len(cases) for c in views.values()),
        "ft73i_schedule",
    )
    # Check even unclosed, fragmented and absent first intervals. Never skip
    # ahead to a later island or treat an unclosed crop as missing.
    for row, parts in zip(layout.values(), views["pause"], strict=True):
        require(
            type(parts) is list
            and len(parts) == row["n_intervals"]
            and encode(parts[0] if parts else None) == encode(row["views"]["l6k4"]),
            "ft73i_pause",
        )
    # FT57-B inserts unique PCM keys wave by wave, short before pause.
    # transfer_reads authenticates the reverse traversal then restores this
    # same key order for both maps, preserving each pass's own observations.
    keys = list(
        dict.fromkeys(
            part["key"]
            for wave in zip(views["short"], views["pause"], strict=True)
            for parts in wave
            for part in parts
        )
    )
    require(
        tuple(readings) == readers.NAMES
        and all(
            type(pair) is tuple
            and len(pair) == 2
            and all(type(side) is dict and list(side) == keys for side in pair)
            for pair in readings.values()
        ),
        "ft73i_readings",
    )


def load(root: Path, ipa_pin: str, reader_pins: dict[str, str]):
    """Return cases, FJ2 baseline, flags, views, clock, tails and six ASR pairs."""
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and identity.digest(ipa_pin)
        and type(reader_pins) is dict
        and reader_pins.keys() == set(readers.NAMES)
        and all(map(identity.digest, reader_pins.values()))
        and len(set(reader_pins.values())) == len(readers.NAMES),
        "ft73i_selection",
    )
    pins = {name: reader_pins[name] for name in readers.NAMES}
    try:
        with journey._evidence():
            node = stage.private(root, folder=True)
            current = _source(root)
            plan = current[2]
            cases, base, layout, flags = _phonetic(root, ipa_pin, plan)
            # The S16 sample bank is released before rebuilding the ASR views.
            other, views, readings = readers.load(root, pins)
            _join(cases, layout, other, views, readings)
            frames = acoustic.load(root)
            clock = timing.align(cases, views, frames)
            tails = veto.align(root, cases, views, frames)
            # Repeat the original FT67 end checks against the same external pin.
            ipa._inventory(root)
            ipa._restore(root / ipa.FOLDER, ipa_pin, plan)
            require(
                current == _source(root)
                and os.path.samestat(node, stage.private(root, folder=True)),
                "ft73i_drift",
            )
            return cases, base, flags, views, clock, tails, readings
    except subprocess.SubprocessError:
        raise Invalid("ft73i_checkout") from None

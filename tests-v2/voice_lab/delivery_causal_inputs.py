"""FT75-I. Replay sealed first-pause IPA votes on synthetic BA1.

One ballot per complete first pause. Keep the two traversal orders separate
for every margin, including disagreements and four negative pairs. A later
island cannot erase a ballot or compensate for a missing first one. Neither
a vote nor a closed pause establishes a quiet tail, permission or an action.
"""

import os
from pathlib import Path
import subprocess

import delivery_margins as margins
import delivery_reach_inputs as reach
from experiment import Invalid, require
from hybrid_run import encode
import journey_identity as identity
import journey_run as journey
import profile_stage as stage
from voice_design_capture import BAD

NAMES = ("l6k4", "l6k2", "l3k4", "l3k2")


def _first(row, votes):
    # _votes has checked every boundary in samples, even on clipped rows.
    if row["state"] != "closed" or row["onset"] < 6 * margins.F:
        return None
    result = {}
    for name in NAMES:
        vote = votes[row["views"][name]["key"]]
        result[name] = (vote.forward, vote.backward)
    return result


def _historical(ballot, count):
    # Replay the old future-dependent exclusion only for the parity check.
    single = ballot is not None and count == 1
    default = single and all(ballot["l6k4"])
    long = default and all(ballot["l6k2"])
    return dict(
        single=single,
        default=default,
        long=long,
        all=long and all(ballot["l3k4"]) and all(ballot["l3k2"]),
    )


def _tape(layout, forward, backward, flags):
    try:
        votes = margins._votes(layout, forward, backward)
        tape = {k: _first(row, votes) for k, row in layout.items()}
        previous = [
            (k, _historical(tape[k], row["n_intervals"])) for k, row in layout.items()
        ]
        require(
            type(flags) is dict and encode(previous) == encode(list(flags.items())),
            "ft75i_parity",
        )
        return tape
    except BAD:
        raise Invalid("ft75i_votes") from None


def load(root: Path, ipa_pin: str, reader_pins: dict[str, str]):
    """Return FT73 inputs with flags replaced by ordered first-pause ballots.

    Each case maps to None or four (forward, reverse) boolean pairs in NAMES
    order. Keep every wave, ASR interval and independent tail observation.
    """
    engines = reach.readers.NAMES
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and identity.digest(ipa_pin)
        and type(reader_pins) is dict
        and reader_pins.keys() == set(engines)
        and all(map(identity.digest, reader_pins.values()))
        and len({ipa_pin, *reader_pins.values()}) == len(engines) + 1,
        "ft75i_selection",
    )
    pins = {name: reader_pins[name] for name in engines}
    try:
        with journey._evidence():
            node = stage.private(root, folder=True)
            current = reach._source(root)
            plan = current[2]
            cases, base, layout, flags = reach._phonetic(root, ipa_pin, plan)
            other, views, readings = reach.readers.load(root, pins)
            reach._join(cases, layout, other, views, readings)
            frames = reach.acoustic.load(root)
            clock = reach.timing.align(cases, views, frames)
            tails = reach.veto.align(root, cases, views, frames)

            # FT73 hashes its input module. Preserve that producer and use
            # its second pinned read for the votes, after the same recheck
            # of samples and layout. No third inventory or model session.
            reach.ipa._inventory(root)
            runs, _, _ = reach.ipa._restore(root / reach.ipa.FOLDER, ipa_pin, plan)
            tape = _tape(layout, *runs, flags)
            require(
                current == reach._source(root)
                and os.path.samestat(node, stage.private(root, folder=True)),
                "ft75i_drift",
            )
            return cases, base, tape, views, clock, tails, readings
    except subprocess.SubprocessError:
        raise Invalid("ft75i_checkout") from None

"""FT77-I. Bind the FT75 first-pause geometry to synthetic VD54/FT56-C.

The receipts supply VAD, never wake scores. The zeros below are internal
sentinels for the clock builder. No gate based on primary, bank or probe
evidence can be evaluated here. The tail describes the original pause, not a
different corner, a native publication, a permission or a service response.
"""

import os
from pathlib import Path
import subprocess

import causal_compare as historical
import delivery_edges as edges
from experiment import Invalid, require
from hybrid_run import encode, sha
import journey_run as journey
import profile_stage as stage
from transfer_acoustics import Frame
from transfer_reads import NAMES
import transfer_timing as timing
import transfer_veto as veto


def _geometry(data, scores):
    inv, originals, columns = data
    n = historical.vd.SLOTS
    half = n // 2
    require(
        type(scores) is list
        and len(scores) == len(inv.slots) == n
        and len(columns["short"]) == len(columns["pause"]) == n,
        "ft77i_population",
    )
    require(encode(scores[:half]) == encode(scores[half:]), "ft77i_score_mirror")
    pcm, layout = {}, {}
    views, clock, tails = [], [], []
    for i, (slot, values, pause, short) in enumerate(
        zip(inv.slots, scores, columns["pause"], columns["short"], strict=True)
    ):
        wave = slot[3]
        event = tail = None
        seq = ()
        if wave is None:
            require(values is pause is short is None, "ft77i_hole")
            pause, short = [], []
        else:
            timing.voice._validate(wave)
            require(type(values) is list, "ft77i_scores")
            seq = tuple(Frame(vad, 0.0, 0.0, 0.0) for vad in values)
            timing._timeline(seq, wave.size, short, "short")
            event = timing._timeline(seq, wave.size, pause, "pause")
            signal = veto._signal(wave, seq)
            require(
                all(
                    sha(wave[p["start"] : p["end"]]) == p["key"]
                    for parts in (short, pause)
                    for p in parts
                ),
                "ft77i_segment",
            )
            if event is not None:
                require(
                    event.primary is event.bank is event.probe is None
                    and event.pulse_at() is None,
                    "ft77i_wake",
                )
                if event.closed_at is not None:
                    tail = veto._observe(
                        signal, pause[0]["end"] // timing.F, event.closed_at
                    )
        # No BA1 publication metadata. VD54's solo flag cannot stand in
        # for an ambiguity observation. Keep the two native fields unset.
        row = edges._row(pcm, originals, seq, event, pause, short, None)
        if i >= half:
            require(
                row == layout[str(i - half)]
                and pause == views[i - half]
                and event == clock[i - half]
                and tail == tails[i - half],
                "ft77i_mirror",
            )
        layout[str(i)] = row
        views.append(pause)
        clock.append(event)
        tails.append(tail)
    require(
        pcm and all(not x.flags.writeable and sha(x) == k for k, x in pcm.items()),
        "ft77i_pcm",
    )
    return pcm, layout, {"pause": views}, {"pause": clock}, {"pause": tails}


def _readings(root, source, data, selected):
    readings = {}
    keys = list(data[1])
    for spec in selected:
        (forward, reverse), divergent = historical._passes(root, source, data, spec)
        # _passes checks each receipt against the full FT56-C inventory.
        # Undo traversal order only. Never substitute a better second read.
        require(
            list(forward) == keys == list(reversed(reverse))
            and type(divergent) is int
            and divergent == sum(forward[k] != reverse[k] for k in keys),
            "ft77i_passes",
        )
        readings[spec[0]] = (forward, {k: reverse[k] for k in keys})
    return readings


def _recheck(root, source, selected):
    # Rebind VD54 itself as well as the derived inventory. Reread all
    # authenticated files, including scores for unused padded conditions.
    historical._inventory(root, source)
    for name, pin in selected:
        folder = root / ("ft56c-" + name)
        index, _ = historical._receipt(folder, pin)
        files = index["files"]
        require(
            {p.name for p in folder.iterdir()} == {"index.json", *files},
            "ft77i_files",
        )
        for filename, digest in files.items():
            stage.locked(folder / filename, digest)


def load(root: Path, pins: dict[str, str]):
    """Return slots, corner PCM, layout, pause views, clock, tails and reads.

    All 480 positions survive, including both syntheses and their holes.
    Layout keys are decimal ordinals. PCM keys follow slot then edges.NAMES.
    Each engine keeps both complete FT56-C columns in canonical PCM order.
    Only the first unpadded pause (l6k4) is the ASR input for FT75 votes.
    """
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and type(pins) is dict
        and pins.keys() == set(NAMES)
        and all(type(k) is str for k in pins)
        and all(
            type(v) is str and historical.vd.PINS.fullmatch(v) for v in pins.values()
        )
        and len(set(pins.values())) == len(NAMES),
        "ft77i_selection",
    )
    selected = tuple((name, pins[name]) for name in NAMES)
    try:
        with journey._evidence():
            node = stage.private(root, folder=True)
            source, evaluator = historical._source()
            data = historical._inventory(root, source)
            slots = data[0].slots
            index, get = historical._receipt(
                root / historical.basis.FOLDER, historical.INVENTORY
            )
            require(
                index["files"]["columns.json"] == sha(encode(data[2]))
                and index["pcm_order"] == sha(encode(list(data[1]))),
                "ft77i_binding",
            )
            geometry = _geometry(data, get("scores.json")["scores"])
            readings = _readings(root, source, data, selected)
            del data
            _recheck(root, source, selected)
            require(
                historical._source() == (source, evaluator)
                and os.path.samestat(node, stage.private(root, folder=True)),
                "ft77i_drift",
            )
            return slots, *geometry, readings
    except subprocess.SubprocessError:
        raise Invalid("ft77i_checkout") from None

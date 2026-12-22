"""WK314-O. Exact P12 coverage in the WT102 BA1 catalog, not ASR receipts."""

from pathlib import Path

import numpy as np

import ct2_catalog as wt
from experiment import Invalid, require
from hybrid_run import sha
from live_cache import BANKS

BASELINE = "9b34829479ed2dd578fb62b6e62a306b828ba837607fbce38ea1141997e32365"
VIEWS = ("native", "short", "pause")
_NEW = dict(new=117, references=25, variants=32, controls=60, f02=2)
_REST = ("occupied", "cancelled", "unpublished")
_FIELDS = set(
    "key split cohort origin goal missed eligible outcome reference wave start end clip".split()
)


def _f32(x):
    return (
        type(x) is np.ndarray
        and x.dtype == np.dtype("<f4")
        and x.dtype.metadata is None
        and x.ndim == 1
        and x.flags.c_contiguous
        and not x.flags.writeable
    )


def _index(slots, layout):
    # FT97 orders tune, holdout, guard. WK300 orders tune, guard, holdout.
    # Restore the latter by id within the authenticated manifest order.
    n = sum(BANKS.values())
    require(wt.VIEWS == VIEWS and len(slots) == len(layout) == n, "wk314o_catalog")
    by_key = {}
    for i, ((case, wave, marks), row) in enumerate(zip(slots, layout, strict=True)):
        key = case["id"]
        require(
            key not in by_key
            and case == marks
            and row.keys() == {"slot", "key", *VIEWS}
            and type(row["slot"]) is int
            and row["slot"] == i,
            "wk314o_slot",
        )
        by_key[key] = (case, wave, row)
    require(
        [c["split"] for c, _, _ in slots]
        == [s for s in wt.ft97.prefix.SPLITS for _ in range(BANKS[s])],
        "wk314o_order",
    )
    return by_key


def _position(entry, case, wave, row):
    # WT102 retains the FJ goal of variants too. WK300 only labels references.
    goal = case["goal"] if case["cohort"] == "reference" else None
    cohort = (
        "control" if not case["request"] else "action" if case["action"] else "query"
    )
    require(
        type(entry) is dict
        and entry.keys() == _FIELDS
        and entry["key"] == case["id"]
        and entry["split"] == case["split"]
        and entry["reference"] == case["text"]
        and entry["wave"] == case["sha256"]
        and entry["cohort"] == cohort
        and entry["goal"] == goal
        and entry["origin"] in ("new", "ordinary", "unpublished")
        and entry["missed"] is (goal is not None and entry["origin"] != "ordinary")
        and entry["eligible"]
        is (
            goal is not None
            and entry["origin"] == "new"
            and entry["outcome"] == "timely"
        ),
        "wk314o_identity",
    )
    require(
        _f32(wave) and wave.size == case["samples"] and sha(wave) == row["key"],
        "wk314o_wave",
    )
    # The BA1 WAV digest and the hash of its normalized f32le signal are distinct.
    units = wt.ft97.pcm_units(wave).astype("<i2")
    require(
        sha(wt.ft97.to_wave(units.tobytes())) == entry["wave"]
        and (units.astype("<f4") / np.float32(32768)).tobytes() == wave.tobytes(),
        "wk314o_samples",
    )


def _views(wave, row, signals, seen):
    for name in VIEWS:
        view = row[name]
        if view is None:
            continue
        # Rebuild this interval only. A native cap can end at a half frame.
        span = view["start"], view["end"], view["closed"]
        parts = {}
        checked = wt.fresh._put(parts, wave, span, native=name == "native")
        pin = checked["key"]
        require(
            checked == view
            and pin in signals
            and _f32(signals[pin])
            and signals[pin].tobytes() == parts[pin].tobytes(),
            "wk314o_view",
        )
        seen.add(pin)


def _groups(entry):
    yield "all"
    if entry["origin"] == "new":
        require(
            entry["outcome"] in ("timely", "missing_start", "missing_end", "late"),
            "wk314o_new",
        )
        yield "new"
        if entry["goal"] is not None:
            yield "references"
            if entry["goal"] == "f02":
                yield "f02"
        else:
            yield "controls" if entry["cohort"] == "control" else "variants"
    else:
        status = entry["outcome"]
        require(
            status in _REST
            and (status == "occupied") == (entry["origin"] == "ordinary"),
            "wk314o_status",
        )
        yield "remaining"
        yield status
        if entry["cohort"] == "control":
            yield status + "_controls"


def _matches(entry, wave, row, pcm):
    start, end, pin = entry["start"], entry["end"], entry["clip"]
    frame = wt.voice.FRAME
    require(
        type(start) is type(end) is int
        and 0 <= start < end <= wave.size
        and start % frame == end % frame == 0
        and end - start >= 2 * frame
        and pin in pcm
        and _f32(pcm[pin])
        and sha(pcm[pin]) == pin
        and pcm[pin].tobytes() == wave[start:end].tobytes(),
        "wk314o_pulse",
    )
    # A shared decoder input is not a position. Require both coordinates on
    # this case, even when another slot or another interval has identical PCM.
    return [
        name
        for name in VIEWS
        if (v := row[name]) is not None
        and (v["start"], v["end"], v["key"]) == (start, end, pin)
    ]


def report(root: Path, entries: list, pcm: dict) -> dict:
    """Count exact catalog matches for verified lost_pulses.inventory rows.

    Open Silero views still describe concrete WT102 inputs. Only interval
    equality counts, never completion of ASR or independent validation.
    """
    try:
        require(
            type(entries) is list
            and len(entries) == sum(BANKS.values())
            and type(pcm) is dict,
            "wk314o_grid",
        )
        slots, signals, layout, _ = wt.load(root, "ba1", BASELINE)
        index = _index(slots, layout)
        order = [
            k
            for split in BANKS
            for k, (case, _, _) in index.items()
            if case["split"] == split
        ]
        names = ("all", *_NEW, "remaining", *_REST, *(s + "_controls" for s in _REST))
        groups = {
            name: dict.fromkeys(("n", *VIEWS, "union", "uncovered"), 0)
            for name in names
        }
        seen, used = set(), set()
        for key, entry in zip(order, entries, strict=True):
            case, wave, row = index[key]
            _position(entry, case, wave, row)
            _views(wave, row, signals, seen)
            if entry["clip"] is None:
                require(
                    entry["start"] is entry["end"] is None
                    and entry["origin"] != "new"
                    and entry["outcome"] in ("no_start", "no_close"),
                    "wk314o_absent",
                )
                continue
            hits = _matches(entry, wave, row, pcm)
            used.add(entry["clip"])
            for name in _groups(entry):
                cell = groups[name]
                cell["n"] += 1
                for view in hits:
                    cell[view] += 1
                cell["union" if hits else "uncovered"] += 1
        require(seen == signals.keys() and used == pcm.keys(), "wk314o_inventory")
        require(all(groups[g]["n"] == n for g, n in _NEW.items()), "wk314o_population")
        return dict(
            schema="nexa-synthetic-wk314-overlap-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            receipts_checked=False,
            cases=len(entries),
            without_close=len(entries) - groups["all"]["n"],
            groups=groups,
        )
    except Invalid:
        raise
    except Exception:
        raise Invalid("wk314o_input") from None

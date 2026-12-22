"""Reproduce CR192 and identify the predeclared synthetic CPU challenge."""

from dataclasses import dataclass

import ct2_outcome as outcome
import ct2_reads
from experiment import require
import fresh_intervals as fresh
from hybrid_run import encode, sha
import measure
import resume_run as base

PINS = {
    "vd54": "b20b7e563f463b5b6ec79f07bae40598ef75c8b4e789e92736e3be0b67171f64",
    "ba1": "0adbd4c4e0dedc4877ef4a22b5f7ddab13aedfa1f4ea85b8aad5f58beb85e258",
    "vd86": "890fa2a5e6bfb17ed1a42ee488fe3d7e5e15cefcf0601a56591fdac6f0cfd1a9",
}
ORIGINAL = "4193d3f97ad2d0c65a95a8bab3eb2bfdbbbed2eb"
WITH_HOLES = "0513641bdc5d2a559036b605dc4fe329780cee49"
EXPECTED = {"vd54": (5, 33, 2), "ba1": (0, 4, 4), "vd86": (4, 1, 5)}
VIEWS = ("pause", "retain", "resume")


@dataclass(frozen=True)
class Item:
    slot: int
    source: tuple
    groups: tuple
    cuts: dict
    parts: dict


def _eligible(suite, present, delivered, changed):
    # Absent here means no native publication, never a label for a human miss.
    return present and not delivered and (suite == "vd54" or changed)


def _population(suite, inventory, pcm):
    slots, events, activity = inventory
    require(
        len(slots) == len(events) == len(activity) == base.ft97.COUNTS[suite],
        "cr195_positions",
    )
    selected = []
    for i, (slot, event, trace) in enumerate(zip(*inventory, strict=True)):
        cuts = base._case(suite, i, slot, event, trace)
        if cuts is None:
            continue
        require(type(event.get("clips")) is list, "cr195_event")
        changed = cuts["resume"] != cuts["retain"]
        if not _eligible(suite, True, bool(event["clips"]), changed):
            continue
        _, wave, _ = slot
        require(
            not wave.flags.writeable and wave.dtype.metadata is None, "cr195_immutable"
        )
        parts = {
            name: None if cut is None else fresh._put(pcm, wave, cut[:3])
            for name, cut in cuts.items()
        }
        # Group membership and references are used only after fixing the spans.
        selected.append(
            Item(i, slot, tuple(base.ft97._groups(suite, i, slot)), cuts, parts)
        )
    _counts(suite, selected)
    return tuple(selected)


def _counts(suite, selected):
    expected = EXPECTED[suite]
    actual = (
        sum("request" in r.groups for r in selected),
        sum("control" in r.groups for r in selected),
        sum(r.cuts["resume"] != r.cuts["retain"] for r in selected),
    )
    require(
        actual == expected
        and len(selected) == sum(expected[:2])
        and all(("request" in r.groups) != ("control" in r.groups) for r in selected),
        "cr195_population",
    )


def _rebuild(root, suite, pcm):
    require(suite in PINS and suite in EXPECTED, "cr195_suite")
    original = base.ft97._sealed(root / ("cr192-" + suite), PINS[suite])
    prior = base.store.record(original[1], "cr195_baseline")
    inventory = base._inventory(root, suite)
    geometry = base.single(suite, *inventory)
    source = dict(
        reader=base.cs.READER,
        runner=WITH_HOLES if suite == "vd86" else ORIGINAL,
        plan=base.PLAN,
    )
    require(
        type(prior) is dict
        and prior.keys()
        == {
            "schema",
            "suite",
            "source",
            "baseline",
            "synthetic_only",
            "physical_actions_measured",
            "functional_success_measured",
            "independent_validation",
            "production_authorized_by_report",
            "geometry",
        }
        and encode(prior) == original[1]
        and prior["schema"] == "nexa-synthetic-cr192-v1"
        and prior["suite"] == suite
        and prior["source"] == source
        and prior["baseline"] == base.cs.BASELINES[suite]
        and prior["synthetic_only"] is True
        and all(
            prior[k] is False
            for k in (
                "physical_actions_measured",
                "functional_success_measured",
                "independent_validation",
                "production_authorized_by_report",
            )
        )
        and encode(prior["geometry"]) == encode(geometry),
        "cr195_geometry",
    )
    return _population(suite, inventory, pcm)


def fingerprint(groups, pcm):
    """Bind all labels, intervals, original positions and every unique crop."""
    require(tuple(groups) == tuple(PINS), "cr195_suites")
    linked = {}
    serial = {}
    for suite, items in groups.items():
        require(
            type(items) is tuple and len(items) == sum(EXPECTED[suite][:2]),
            "cr195_count",
        )
        _counts(suite, items)
        previous = -1
        serial[suite] = []
        for item in items:
            i = item.slot
            case, wave, marks = item.source
            require(
                type(i) is int
                and previous < i < base.ft97.COUNTS[suite]
                and item.groups == tuple(base.ft97._groups(suite, i, item.source))
                and (not case["request"] or measure.words(case["text"])[:1] == ["nexa"])
                and tuple(item.parts) == tuple(item.cuts) == VIEWS,
                "cr195_order",
            )
            previous = i
            base.voice._validate(wave)
            require(
                not wave.flags.writeable
                and wave.dtype.metadata is None
                and all(type(marks[k]) is int for k in ("onset", "end", "samples"))
                and 0 <= marks["onset"] < marks["end"] <= marks["samples"] == wave.size,
                "cr195_interval",
            )
            base.scoring._bounds(item.cuts, wave.size // base.voice.FRAME)
            for name, cut in item.cuts.items():
                part = None if cut is None else fresh._put(linked, wave, cut[:3])
                require(encode(item.parts[name]) == encode(part), "cr195_part")
                # WT102 counts disjoint windows as incomplete. This fixed
                # inventory has none. Don't silently relabel a new population.
                require(
                    part is None
                    or (part["end"] > marks["onset"] and part["start"] < marks["end"]),
                    "cr195_disjoint",
                )
            serial[suite].append(
                (i, item.groups, case, marks, sha(wave), item.cuts, item.parts)
            )
    ct2_reads._plan(pcm, "forward")
    require(
        list(linked) == list(pcm)
        and all(linked[k].tobytes() == x.tobytes() for k, x in pcm.items()),
        "cr195_dictionary",
    )
    return dict(
        positions=sha(encode(serial)),
        unique=len(pcm),
        order_sha256=sha(encode(list(pcm))),
        samples=sum(x.size for x in pcm.values()),
        selected={
            suite: [row[0] for row in values] for suite, values in serial.items()
        },
    )


def inventory(root):
    pcm = {}
    rows = {suite: _rebuild(root, suite, pcm) for suite in PINS}
    return rows, pcm, fingerprint(rows, pcm)


def observe(item, column, receipts):
    """One counter cell per cut, including a missing view with its full reference."""
    case, _, marks = item.source
    ref = measure.words(case["text"])
    closed = {}
    cells = {}
    for name, part in item.parts.items():
        closed[name] = part["closed"] if part is not None else None
        full = (
            part is not None
            and part["start"] <= marks["onset"]
            and marks["end"] <= part["end"]
        )
        cells[name] = outcome._cell(
            item.source,
            ref,
            part,
            column,
            receipts,
            full,
            part is not None and not full,
        )
    return item.slot, item.groups, closed, cells

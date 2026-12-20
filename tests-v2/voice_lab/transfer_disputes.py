"""FT58-D. Explain uncredited first-crop light proposals, never execution.

Use the authenticated FT58-R/T/I2 inputs. Each arm and traversal stands
alone. As in FT58-P, only six specific light operations are comparable.
A pair needs two usable reads of the same first crop with the same typed
proposal. "all" includes open crops and missing names. "screened" requires
each name and acceptance plus interval closure. Neither proves a wake.

The strict shortfall includes qualified_room, a credit recovered by I2.
Paired incidents and by_population exclude that recovery. A reference
outside F01-F07 remains a control or a non-change request (including F08).
An incident can have several explanations. After credit, report the first
applicable reason in _REASONS order for F01-F07. Only explicit switches
can be opposite. A difference of scope means room plan versus light.
The other and absent room categories do not identify a particular room.
An unspecified target, a fixture alias or a different operation with equal
settings cannot establish what a house would resolve.

A lost marker is the same distinct reference negation or cancellation
missing from every contributing read. It does not establish a causal cut.
Support counts positions within each split and distinct synthetic voices,
not independent speaker trials. Neither reader pairs nor replays are pooled.
"""

from collections import Counter
from itertools import combinations
from typing import NamedTuple, get_args

from experiment import Invalid, require
from function_journey_types import Control
from hybrid_run import encode
import measure
import rate_views
import transfer_proposals as typed
from transfer_reads import NAMES
import transfer_router as router
import transfer_timing as timing
from voice_design_capture import BAD


_CHANGES = {"light_on", "light_off", "room_on", "room_off", "yellow", "brightness"}
_SWITCH = {"on": 1, "room_on": 1, "off": -1, "room_off": -1}
_DIRECTION = {"light_on": 1, "room_on": 1, "light_off": -1, "room_off": -1}
_SETTINGS = {"yellow": ("yellow", None), "forty": (None, 40)}
_GROUPS = ("light_request", "non_change_request", "control")
_REASONS = (
    "qualified_room",
    "opposite_direction",
    "different_room",
    "different_scope",
    "different_setting",
    "ambiguous_fixture",
    "unqualified",
    "non_change_request",
    *(f"control/{label}" for label in get_args(Control)),
)


def _population(case):
    if not case["request"]:
        return "control"
    label = case["expected"]
    return (
        "light_request"
        if label in _SWITCH or label in _SETTINGS
        else "non_change_request"
    )


def _reason(case, row):
    if not case["request"]:
        return "control/" + case["control"]
    if _population(case) == "non_change_request":
        return "non_change_request"
    if typed.match(case, row):
        return None
    if typed.qualified_match(case, row):
        return "qualified_room"
    label = case["expected"]
    if label in _SWITCH and _DIRECTION.get(row["intent"]) == -_SWITCH[label]:
        return "opposite_direction"
    if row["room"] in {"living", "hall", "cocina"}:
        return "different_room"
    if row["room_only"] != (label in {"room_on", "room_off"}):
        return "different_scope"
    if row["other_slots"] or (row["color"], row["percent"]) != _SETTINGS.get(
        label, (None, None)
    ):
        return "different_setting"
    if (
        row["room"] == case["room"]
        and row["targeted"]
        and not (row["explicit_room"] or row["room_only"])
    ):
        return "ambiguous_fixture"
    return "unqualified"


class _Observation(NamedTuple):
    stage: str
    reason: str | None = None
    row: dict | None = None
    lost: bool = False


def _markers(text):
    words = measure.words(text)
    return frozenset(rate_views.markers(words)) | ({"cancela"} & set(words))


def _bind(views, readings, outcomes):
    # Authenticate coverage even for ignored later crops and all empty reads.
    grid = {p["key"] for view in views.values() for parts in view for p in parts}
    require(type(readings) is dict and set(readings) <= set(NAMES), "ft58d_engines")
    texts = router._texts(readings)
    require(
        type(outcomes) is dict and texts.keys() == outcomes.keys(), "ft58d_coverage"
    )
    for key, row in outcomes.items():
        require(
            type(row) is dict and router._receipt(encode(row), key) == row, "ft58d_row"
        )

    def bind(column):
        require(column.keys() == grid, "ft58d_grid")
        return {
            key: (outcomes[router.key(item["text"])], _markers(item["text"]))
            for key, item in column.items()
            if item["status"] == "ok"
        }

    return {n: tuple(map(bind, readings[n])) for n in sorted(readings)}


def _observe(case, markers, parts, evidence, columns):
    if not parts:
        return _Observation("no_crop")
    key = parts[0]["key"]
    if any(key not in col for col in columns):
        return _Observation("unusable")
    rows, heard = zip(*(col[key] for col in columns), strict=True)
    first = rows[0]
    if not any(r["intent"] in _CHANGES for r in rows):
        return _Observation("no_light_change")
    if not all(typed.same(first, r) for r in rows[1:]):
        return _Observation("disagreement")
    reason = _reason(case, first)
    if reason is None:
        return _Observation("strict_match")
    if not all(r["named"] for r in rows):
        stage = "missing_name"
    elif not all(r["accepted"] for r in rows):
        stage = "not_accepted"
    elif evidence.closed_at is None:
        stage = "unclosed"
    else:
        stage = "screened"
    return _Observation(stage, reason, first, bool(markers.difference(*heard)))


def _support(cases, ids):
    scripts, voices, pairs = set(), set(), set()
    for i in ids:
        case = cases[i]
        pos = (case["split"], case["id"].split("-")[2])
        scripts.add(pos)
        voices.add(case["voice"])
        pairs.add((pos, case["voice"]))
    return dict(
        n=len(ids), scripts=len(scripts), voices=len(voices), voice_script=len(pairs)
    )


def _summary(cases, records, screened):
    groups = {reason: set() for reason in _REASONS}
    for i, record in enumerate(records):
        if record.reason and (not screened or record.stage == "screened"):
            groups[record.reason].add(i)
    strict = set().union(*groups.values())
    residual = strict - groups["qualified_room"]
    counts = Counter(_population(cases[i]) for i in residual)
    return residual, dict(
        strict_uncredited=len(strict),
        qualified_uncredited=len(residual),
        by_population={key: counts[key] for key in _GROUPS},
        by_reason={
            label: dict(
                **_support(cases, ids), lost_marker=sum(records[i].lost for i in ids)
            )
            for label, ids in groups.items()
        },
    )


def _paired(cases, records, selected):
    # Count a new residual only when this same wave did not already have one.
    # A change within the overlap is reported separately, even within one reason.
    a, b = records["short"], records["pause"]
    old, new = selected["short"], selected["pause"]
    both = old & new

    def only(ids, here, there):
        return dict(
            **_support(cases, ids),
            by_reason=dict(Counter(here[i].reason for i in ids)),
            other_stage=dict(
                Counter(
                    "qualified_room"
                    if there[i].reason == "qualified_room"
                    else there[i].stage
                    for i in ids
                )
            ),
            lost_marker=sum(here[i].lost for i in ids),
        )

    return dict(
        short_only=only(old - new, a, b),
        pause_only=only(new - old, b, a),
        both=dict(
            **_support(cases, both),
            changed_proposal=sum(not typed.same(a[i].row, b[i].row) for i in both),
            changed_reason=sum(a[i].reason != b[i].reason for i in both),
            new_marker_loss=sum(b[i].lost and not a[i].lost for i in both),
        ),
    )


def _arm(cases, markers, views, evidence, columns):
    records = {
        view: [
            _observe(c, m, p, e, columns)
            for c, m, p, e in zip(cases, markers, views[view], ev, strict=True)
        ]
        for view, ev in evidence.items()
    }
    result = dict(short={}, pause={}, paired={})
    for scope in ("all", "screened"):
        selected = {}
        for name, data in records.items():
            selected[name], result[name][scope] = _summary(
                cases, data, scope == "screened"
            )
        result["paired"][scope] = _paired(cases, records, selected)
    return result


def report(cases, views, frames, readings, outcomes):
    """Use the same verified schedule, columns and router receipts as FT58-P."""
    try:
        evidence = timing.align(cases, views, frames)
        rows = list(cases.values())
        markers = [_markers(c["text"]) for c in rows]
        bound = _bind(views, readings, outcomes)
        arms = {}
        groups = [(n,) for n in bound] + list(combinations(bound, 2))
        for group in groups:
            arms["+".join(group)] = {
                order: _arm(
                    rows, markers, views, evidence, [bound[n][i] for n in group]
                )
                for i, order in enumerate(("forward", "reverse"))
            }
        return dict(
            schema="nexa-synthetic-ft58d-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            population={
                group: _support(
                    rows, {i for i, c in enumerate(rows) if _population(c) == group}
                )
                for group in _GROUPS
            },
            control_population={
                label: _support(
                    rows, {i for i, c in enumerate(rows) if c["control"] == label}
                )
                for label in get_args(Control)
            },
            arms=arms,
        )
    except BAD:
        raise Invalid("ft58d_input") from None

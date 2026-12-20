"""FT58-S. Compare verified FJ1 cases and the closed FT58-I2 projections.

This scores an interpretation, never admission, an answer or a device effect.
The caller validates the FJ1 matrix and the router receipts independently.
F03 and F05 share an interpretation. F11 proposes a mode-less climate
command, while F12 is already a clarification. Neither proves execution.

For a device, targeted only says that HomeCommand.target was nonempty.
The original match requires an unqualified device. qualified_match also
credits a complete room qualifier for four light goals, never a named
fixture. The room shorthand is distinct and must carry both room_only
and targeted. No transcript is consulted to break a tie.
"""

import transfer_router as router

_SKIP = {"key", "named", "path", "route", "accepted", "requires_veto"}
_FIELDS = router._FIELDS - _SKIP
_FLAGS = _FIELDS.intersection(router._FLAGS)
_INTENTS = set().union(*(choices for _, choices in router._ROUTES.values()))


def _facts(row):
    """Compare exact categories, including bool vs int, outside the routing gate."""
    if type(row) is not dict or row.keys() != router._FIELDS:
        return None
    n = row["percent"]
    if not (
        type(row["intent"]) is str
        and row["intent"] in _INTENTS
        and all(type(row[k]) is bool for k in _FLAGS)
        and all(
            (row[k] is None or type(row[k]) is str) and row[k] in choices
            for k, choices in router._CATEGORIES.items()
        )
        and (n is None or (type(n) is int and 0 <= n <= 100))
    ):
        return None
    return {k: row[k] for k in _FIELDS}


def _goal(intent, obj, room="escritorio", *, color=None, percent=None):
    room_only = intent in {"room_on", "room_off"}
    reading = intent in {"light_state", "time", "temperature"}
    abstain = intent == "ask_scene"
    return dict(
        intent=intent,
        object=obj,
        room=room,
        room_only=room_only,
        targeted=room_only,
        explicit_room=False,
        color=color,
        percent=percent,
        other_slots=False,
        reading=reading,
        proposal=not (reading or abstain),
        abstain=abstain,
    )


_GOALS = {
    ("f01", "on"): _goal("light_on", "light"),
    ("f02", "off"): _goal("light_off", "light"),
    ("f03", "room_on"): _goal("room_on", "light"),
    ("f04", "room_off"): _goal("room_off", "light"),
    ("f05", "room_on"): _goal("room_on", "light"),
    ("f06", "yellow"): _goal("yellow", "light", color="yellow"),
    ("f07", "forty"): _goal("brightness", "light", percent=40),
    ("f08", "state"): _goal("light_state", "light"),
    ("f09", "time"): _goal("time", None, None),
    ("f10", "temperature"): _goal("temperature", None, None),
    ("f11", "ask_climate"): _goal("ask_climate", "climate"),
    ("f12", "ask_scene"): _goal("ask_scene", "scene", None),
}


def _expected(case):
    if not (
        type(case) is dict
        and case.get("request") is True
        and case.get("cohort") in ("reference", "variant")
        and case.get("control") is None
        and case.get("room") == "escritorio"
        and type(case.get("goal")) is str
        and type(case.get("expected")) is str
    ):
        return None
    return _GOALS.get((case["goal"], case["expected"]))


def match(case: dict, row: dict) -> bool:
    """Preserve FT58-S's strict reference, including its original target scope."""
    expected = _expected(case)
    return expected is not None and _facts(row) == expected


def qualified_match(case: dict, row: dict) -> bool:
    """Also accept only a room-qualified light with all other fields identical."""
    expected = _expected(case)
    if expected is None:
        return False
    facts = _facts(row)
    return facts == expected or (
        case["goal"] in {"f01", "f02", "f06", "f07"}
        and facts == (expected | dict(targeted=True, explicit_room=True))
    )


def same(a: dict, b: dict) -> bool:
    """Equal observed categories, including equal misses, without inferring identity."""
    first = _facts(a)
    return first is not None and first == _facts(b)

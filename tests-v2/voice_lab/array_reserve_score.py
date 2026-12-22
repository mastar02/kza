"""AR231-V. Count passive objections on the frozen synthetic holdout.

Primary counts use rotation zero, forward only. A clear source is role 0,
including for controls where this denotes geometry only. The denominators
include ineligible clear publications. "single" means one detected role,
independent of the winner's solo flag. Full coverage includes the late echo.

Changes compare each other chronology to the primary by publication ordinal.
The room index includes the programmed rotation, the role index removes it.
Missing/extra publications are counted separately from paired clip changes.
clock_disagreement is transversal. clock_excluded is its otherwise-clear
subset. Only two clear runs can exhibit a change in objection. A transition
to or from a missing assessment has its own count.
These variations predate the objection: this module never changes a signal,
creates a publication, recognizes speech or authorizes a home action.
"""

from itertools import product
import re

from array_arrival_signals import DELAYS, LATE
import corpus
from experiment import Invalid, expected_grid, require
import measure

PROFILES = ("gain", "equal", "opposite", "echo", "skew")
_ENV = ("near", "far", "pause", "overlap")
_TRIALS = tuple(product(range(4), ("forward", "reverse")))
_RULES = ("relative", "joint")
_DECISIONS = ("eligible", *_RULES)
_FLAGS = ("ambiguous", "clipped", "recovered", "solo", "full")
_CLEAR = ("clear_source", "clear_other")
_STATES = (
    "unpublished",
    "multiple",
    "ambiguous",
    "protected",
    "clock_excluded",
    *_CLEAR,
)
_FIELDS = {
    "id",
    "profile",
    "rotation",
    "order",
    "detected",
    "events",
    "clock_ok",
    "objection",
}


def _bank(cases):
    phrases = corpus.phrases("holdout")
    require(
        type(cases) is dict
        and len(cases) == 280
        and cases.keys() == expected_grid("holdout", phrases, _ENV),
        "ar231_bank",
    )
    for key, case in cases.items():
        _, voice, index, source = key.split("-")
        require(
            type(case) is dict
            and case.get("id") == key
            and case.get("split") == "holdout"
            and case.get("profile") == _ENV[int(source)]
            and case.get("voice") == corpus.VOICES["holdout"][int(voice)][0]
            and (case.get("text"), case.get("expected")) == phrases[int(index)]
            and all(type(case.get(k)) is int for k in ("samples", "onset", "end"))
            and case["samples"] % corpus.FRAME == 0,
            "ar231_case",
        )
        try:
            measure.check_case(key, case)
        except (KeyError, TypeError, ValueError):
            raise Invalid("ar231_case") from None


def _event(e, row, case):
    require(
        type(e) is dict
        and e.keys() == {"winner", "start", "samples", "sha256", *_FLAGS}
        and all(type(e[k]) is bool for k in _FLAGS)
        and not (e["solo"] and (e["ambiguous"] or e["recovered"]))
        and type(e["sha256"]) is str
        and re.fullmatch("[0-9a-f]{64}", e["sha256"]),
        "ar231_event",
    )
    role, start, samples = e["winner"], e["start"], e["samples"]
    require(
        type(role) is int and 0 <= role < 4 and row["detected"][role], "ar231_winner"
    )
    require(
        type(start) is type(samples) is int
        and 0 <= start
        and start % corpus.FRAME == 0
        and 0 < samples <= 112000
        and samples % 640 == 0
        and start + samples <= case["samples"],
        "ar231_span",
    )
    mix = row["profile"]
    echo = mix in ("echo", "skew")
    shift = DELAYS[mix if echo else "frames"][role]
    full = (
        start <= case["onset"] + shift
        and case["end"] + shift + (LATE[role] if echo else 0) <= start + samples
    )
    require(e["full"] == full, "ar231_coverage")


def _state(row):
    events = row["events"]
    if not events:
        return "unpublished"
    if len(events) > 1:
        return "multiple"
    e = events[0]
    if e["ambiguous"]:
        return "ambiguous"
    if e["clipped"] or e["recovered"]:
        return "protected"
    if not row["clock_ok"]:
        return "clock_excluded"
    return "clear_source" if e["winner"] == 0 else "clear_other"


def _validate(cases, rows):
    _bank(cases)
    require(type(rows) is list and len(rows) == 11200, "ar231_size")
    calendar = product(sorted(cases), PROFILES, _TRIALS)
    for row, (key, mix, (rotation, order)) in zip(rows, calendar, strict=True):
        require(
            type(row) is dict
            and row.keys() == _FIELDS
            and type(row["rotation"]) is int
            and all(type(row[k]) is str for k in ("id", "profile", "order"))
            and (row["id"], row["profile"], row["rotation"], row["order"])
            == (key, mix, rotation, order),
            "ar231_calendar",
        )
        detected = row["detected"]
        require(
            type(detected) is list
            and len(detected) == 4
            and all(type(d) is bool for d in detected)
            and type(row["clock_ok"]) is bool
            and type(row["events"]) is list
            and len(row["events"]) <= cases[key]["samples"] // corpus.FRAME,
            "ar231_row",
        )
        for event in row["events"]:
            _event(event, row, cases[key])
        result = row["objection"]
        if _state(row) in _CLEAR:
            require(
                type(result) is dict
                and result.keys() == set(_DECISIONS)
                and all(type(flag) is bool for flag in result.values())
                and result["joint"] <= result["relative"] <= result["eligible"]
                and not (result["relative"] and all(detected)),
                "ar231_objection",
            )
        else:
            require(result is None, "ar231_excluded")


def _primary(row):
    state = _state(row)
    heard = sum(row["detected"])
    counts = dict(
        cases=1,
        not_detected=not heard,
        detected=heard > 0,
        detected_unpublished=heard > 0 and not row["events"],
        published=bool(row["events"]),
        publications=len(row["events"]),
        clock_disagreement=not row["clock_ok"],
    )
    counts.update({name: state == name for name in _STATES})
    for label in _CLEAR:
        clear = state == label
        full = clear and row["events"][0]["full"]
        for suffix, present in (
            ("", clear),
            ("_single", clear and heard == 1),
            ("_full", full),
            ("_single_full", full and heard == 1),
        ):
            counts[label + suffix] = present
            for k in _DECISIONS:
                counts[label + suffix + "_" + k] = present and row["objection"][k]
    return counts


def _changes(first, other):
    a, b = first["events"], other["events"]
    aligned = list(zip(a, b, strict=False))
    rotation = other["rotation"]
    left, right = first["objection"], other["objection"]
    both = left is not None and right is not None
    return dict(
        cases=1,
        both_published=bool(aligned),
        detection_changed=first["detected"] != other["detected"],
        clock_changed=first["clock_ok"] != other["clock_ok"],
        state_changed=_state(first) != _state(other),
        new_delivery=len(b) > len(a),
        lost_delivery=len(b) < len(a),
        room_changed=any(
            x["winner"] != (y["winner"] + rotation) % 4 for x, y in aligned
        ),
        role_changed=any(x["winner"] != y["winner"] for x, y in aligned),
        signal_changed=any(x["sha256"] != y["sha256"] for x, y in aligned),
        geometry_changed=any(
            (x["start"], x["samples"]) != (y["start"], y["samples"]) for x, y in aligned
        ),
        flags_changed=any(x[k] != y[k] for x, y in aligned for k in _FLAGS),
        both_clear=both,
        became_clear=left is None and right is not None,
        ceased_clear=left is not None and right is None,
        objection_changed=both and left != right,
        **{k + "_changed": both and left[k] != right[k] for k in _DECISIONS},
    )


def _add(target, name, counts):
    group = target.setdefault(name, {})
    for k, n in counts.items():
        group[k] = group.get(k, 0) + int(n)


def report(cases, rows):
    """Aggregate only. The caller authenticates inputs, clocks and objection evidence.

    any_run counts a WAV at most once per flag within each mixture. A local
    objection in any run vetoes the rule. Useful challenges must occur on
    nonlocal requests in the primary, never solely on controls or repeats.
    """
    _validate(cases, rows)
    primary, changes, any_run = ({m: {} for m in PROFILES} for _ in range(3))
    for i in range(0, len(rows), len(_TRIALS)):
        block = rows[i : i + len(_TRIALS)]
        first = block[0]
        key, mix = first["id"], first["profile"]
        case = cases[key]
        values = _primary(first)
        comparisons = {
            f"{r['rotation']}_{r['order']}": _changes(first, r) for r in block[1:]
        }
        union = {
            k: any(delta[k] for delta in comparisons.values())
            for k in next(iter(comparisons.values()))
        }
        for label, rule in product(_CLEAR, _RULES):
            union[label + "_" + rule] = any(
                _state(r) == label and r["objection"][rule] for r in block
            )
        for group in ("all", "request" if case["request"] else "control"):
            for source in ("all", case["profile"], "v" + key.split("-")[1]):
                _add(primary[mix].setdefault(group, {}), source, values)
            for traversal, delta in comparisons.items():
                _add(changes[mix].setdefault(group, {}), traversal, delta)
            _add(any_run[mix], group, union)

    # Distinguish instability of the original arbiter from a false objection.
    veto = {}
    for rule in _RULES:
        veto[rule] = any(
            panel["all"][flag]
            for panel in any_run.values()
            for flag in ("signal_changed", "new_delivery", "clear_source_" + rule)
        ) or not any(
            p["request"]["all"]["clear_other_" + rule] for p in primary.values()
        )
    return dict(
        cases=len(cases),
        trials=len(rows),
        primary=primary,
        changes=changes,
        any_run=any_run,
        veto=veto,
        production_authorized_by_report=False,
    )

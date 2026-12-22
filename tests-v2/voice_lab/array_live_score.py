"""AR429. Compare two synthetic publication streams on the same fixed grid.

The driver authenticates PCM, interval bounds and coverage, accounts for
arbitration counters, and checks repeatability. Role zero is the scripted
source, never an inference about a room. No action or speech is scored.
"""

from itertools import combinations

from experiment import require

_TUNE = ("clear", "gain", "impact", "tie")
_RESERVE = ("gain", "equal", "opposite", "echo", "skew")
_ROW = {"index", "profile", "rotation", "request", "before", "after"}
_FLAGS = ("solo", "ambiguous", "clipped", "recovered", "full")
_FIELDS = ("role", "start", "samples", *_FLAGS)
_EVENT = set(_FIELDS)
_FOCUS = 12
_VETO = (
    "publication_lost",
    "publication_added",
    "duplicate",
    "clear_changed",
    "ambiguity_removed",
    "clipped_added",
    "recovered_added",
    "full_lost",
    "later_start",
    "earlier_end",
    "request_source_lost",
    "order_increased",
)


def _shape(value, fields):
    return (
        type(value) is dict
        and value.keys() == fields
        and all(type(k) is str for k in value)
    )


def _validate(rows, reserve):
    require(
        type(reserve) is bool
        and type(rows) is list
        and len(rows) == (11200 if reserve else 1392),
        "ar429_size",
    )
    profiles = _RESERVE if reserve else _TUNE
    width = 8 if reserve else 2
    for i, row in enumerate(rows):
        sample, profile = divmod(i // width, len(profiles))
        request = sample % 140 // 4 < 15 if reserve else sample % 58 < 17
        require(
            _shape(row, _ROW)
            and type(row["index"]) is int
            and row["index"] == i
            and type(row["profile"]) is str
            and row["profile"] == profiles[profile]
            and type(row["rotation"]) is int
            and row["rotation"] == i % width // 2
            and row["request"] is request,
            "ar429_calendar",
        )
        for events in (row["before"], row["after"]):
            require(type(events) is list, "ar429_events")
            for e in events:
                require(
                    _shape(e, _EVENT)
                    and all(type(e[k]) is int for k in ("role", "start", "samples"))
                    and 0 <= e["role"] < 4
                    and e["start"] >= 0
                    and e["start"] % 1280 == 0
                    and 0 < e["samples"] <= 112000
                    and e["samples"] % 640 == 0
                    and all(type(e[k]) is bool for k in _FLAGS)
                    and not (e["solo"] and (e["ambiguous"] or e["recovered"])),
                    "ar429_event",
                )
    return width


def _end(e):
    return e["start"] + e["samples"]


def _diff(a, b):
    # Compare publications in delivery order. Only pairs have comparable
    # roles, flags and endpoints. An unmatched suffix changes the count.
    diff = {"count"} if len(a) != len(b) else set()
    for old, new in zip(a, b, strict=False):
        diff.update(k for k in _FIELDS if old[k] != new[k])
        if _end(old) != _end(new):
            diff.add("end")
    return diff


def _stream(events, name):
    single = len(events) == 1
    return {
        name + "_publications": len(events),
        name + "_published": bool(events),
        name + "_unpublished": not events,
        name + "_single": single,
        name + "_multiple": len(events) > 1,
        name + "_single_source": single and events[0]["role"] == 0,
        name + "_single_other": single and events[0]["role"] != 0,
        **{name + "_" + k: sum(e[k] for e in events) for k in _FLAGS},
    }


def _position(row):
    a, b = row["before"], row["after"]
    pairs = list(zip(a, b, strict=False))
    single = len(a) == len(b) == 1
    diff = _diff(a, b)
    flags = dict(
        changed=bool(diff),
        **{k + "_changed": k in diff for k in ("count", *_FIELDS, "end")},
        publication_lost=len(a) > len(b),
        publication_added=len(a) < len(b),
        duplicate=len(b) > 1,
        clear_changed=any(not old["ambiguous"] and old != new for old, new in pairs)
        or any(not old["ambiguous"] for old in a[len(b) :]),
        ambiguity_removed=any(
            old["ambiguous"] and not new["ambiguous"] for old, new in pairs
        ),
        **{
            k + "_added": any(
                e[k] and (j >= len(a) or not a[j][k]) for j, e in enumerate(b)
            )
            for k in ("clipped", "recovered")
        },
        full_lost=any(old["full"] and not new["full"] for old, new in pairs),
        full_gained=any(not old["full"] and new["full"] for old, new in pairs),
        later_start=any(old["start"] < new["start"] for old, new in pairs),
        earlier_end=any(_end(old) > _end(new) for old, new in pairs),
        source_gained=single and a[0]["role"] != 0 and b[0]["role"] == 0,
        source_lost=single and a[0]["role"] == 0 and b[0]["role"] != 0,
        request_source_lost=row["request"]
        and any(e["role"] == 0 for e in a)
        and not any(e["role"] == 0 for e in b),
        **{
            f"single_to_empty_role{role}": len(a) == 1
            and not b
            and a[0]["role"] == role
            for role in range(4)
        },
    )
    counts = dict(
        n=1,
        both_single=single,
        lost_count=max(0, len(a) - len(b)),
        added_count=max(0, len(b) - len(a)),
        **_stream(a, "before"),
        **_stream(b, "after"),
        **flags,
    )
    return counts, {k for k, v in flags.items() if v}


def _variation(block, axis):
    # Compare orders at fixed rotation, rotations at fixed order. A new
    # discrepancy on one pair cannot cancel a resolved one on another.
    before, after, added, removed = set(), set(), set(), set()
    for x, y in combinations(block, 2):
        if axis == "order":
            if x["rotation"] != y["rotation"]:
                continue
        elif x["index"] % 2 != y["index"] % 2:
            continue
        a = _diff(x["before"], y["before"])
        b = _diff(x["after"], y["after"])
        before.update(a)
        after.update(b)
        added.update(b - a)
        removed.update(a - b)
    result = {axis + "_compared": axis == "order" or len(block) > 2}
    for name, fields in (
        ("before", before),
        ("after", after),
        ("increased", added),
        ("reduced", removed),
    ):
        result[f"{axis}_{name}"] = bool(fields)
        result[f"{axis}_role_{name}"] = "role" in fields
    return result


def _mixture(block, positions):
    gained = any(p["source_gained"] for p in positions)
    source = all(p["after_single_source"] for p in positions)
    sustained = gained and source and all(p["both_single"] for p in positions)
    return dict(
        n=1,
        changed=any(p["changed"] for p in positions),
        source_gained=gained,
        source_lost=any(p["source_lost"] for p in positions),
        before_all_source=all(p["before_single_source"] for p in positions),
        after_all_source=source,
        sustained_gain=sustained,
        sustained_request_gain=block[0]["request"] and sustained,
        **_variation(block, "order"),
        **_variation(block, "rotation"),
    )


def _panel():
    return dict(positions={}, by_order=dict(forward={}, reverse={}), mixtures={})


def _add(target, values):
    for k, n in values.items():
        target[k] = target.get(k, 0) + n


def report(rows, *, reserve: bool) -> dict:
    """Return counts by position, order and mixture (two or eight positions).

    Safety and coverage totals prefixed before/after count publications. Source
    gains and losses compare singletons only. A sustained gain requires a
    prior non-source singleton and singletons throughout, all ending in role
    zero. Require this on 12/13 and another request mixture on AR369, and
    separately on a request mixture in reserve. An unchanged all-source
    control arm cannot count as a gain. Controls are reviewed separately.

    Any count change or multiple candidate publications veto. A change to
    a non-ambiguous publication, loss of full coverage, later
    start or earlier exclusive end vetoes, even when both spans are full.
    A new order difference in any publication field also vetoes. Rotation
    differences are reported separately. Reason indices denote positions,
    except order/rotation changes which use the first index of the mixture.
    """
    width = _validate(rows, reserve)
    classes = ("all", "requests", "controls")
    groups = {k: _panel() for k in classes}
    if not reserve:
        groups.update(focus=_panel(), outside=_panel())
    profiles = {
        p: {k: _panel() for k in classes} for p in (_RESERVE if reserve else _TUNE)
    }
    reasons, changed, controls_changed = {}, [], []
    for start in range(0, len(rows), width):
        block = rows[start : start + width]
        first = block[0]
        group = "requests" if first["request"] else "controls"
        panels = [
            table[k]
            for table in (groups, profiles[first["profile"]])
            for k in ("all", group)
        ]
        if not reserve:
            panels.append(groups["focus" if start == _FOCUS else "outside"])
        positions = []
        for row in block:
            i = row["index"]
            order = ("forward", "reverse")[i % 2]
            counts, flags = _position(row)
            positions.append(counts)
            if "changed" in flags:
                changed.append(i)
                if not row["request"]:
                    controls_changed.append(i)
            for k in flags - {"changed"}:
                reasons.setdefault(k, []).append(i)
            for panel in panels:
                _add(panel["positions"], counts)
                _add(panel["by_order"][order], counts)
        mixture = _mixture(block, positions)
        for k in (
            "order_increased",
            "order_reduced",
            "rotation_increased",
            "rotation_reduced",
        ):
            if mixture[k]:
                reasons.setdefault(k, []).append(start)
        for panel in panels:
            _add(panel["mixtures"], mixture)

    veto = set(reasons).intersection(_VETO)
    if not reserve and not groups["focus"]["mixtures"]["sustained_request_gain"]:
        veto.add("focus_not_improved")
    outside = groups["requests" if reserve else "outside"]
    if not outside["mixtures"]["sustained_request_gain"]:
        veto.add("outside_not_sustained")
    return dict(
        groups=groups,
        profiles=profiles,
        changed=changed,
        controls_changed=controls_changed,
        reasons=dict(sorted(reasons.items())),
        veto=sorted(veto),
    )

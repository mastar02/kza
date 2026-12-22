"""AR369-S. Paired mock-house outcomes on the AR226 tune calendar.

Each count is a number of mixtures. Exposure flags take the union over all
publications, both arbitration orders and both CT2 orders. Each publication
has its own initial house. A hit requires the first publication in all four
cells. A later contact, admission or possible voice excludes credit, as
does failure, a model route or a missing read in any publication.
hit_single also requires unique publication.
hit_played adds completed playback, never a claim about the words spoken.
Queries require quiet input metadata to count playback and never earn action hits.
Implicit and explicit partition actions only. Voice includes every non-silent
playback status as possible exposure, including timeout. Quiet requires
an actual tail check. Continued and unknown describe input metadata.
Arrival compares matched CT2 traversals after reversing arbitration.
Metadata changes are independent of semantic changes to receipts.
Lost and gained compare a reader against the winner within the same arm.

Semantic drift compares receipts, not unavailable ASR text, timing or wire
identities. The driver authenticates the bank, the selected reader and all
request/receipt bindings. No result authorizes a device or a substitution.
"""

from collections import Counter
from itertools import product
import re

import array_alternate_score as grid
import array_decisions_receipts as receipts
from experiment import Invalid, expected_grid, require
import measure

ORDERS = ("forward", "reverse")
ARMS = ("base", "wla1", "wla2")
ROLES = ("winner", "witness")
_IMPLICIT = (0, 1, 9)
_PROFILE = grid.PROFILES
_META = {"kind", "score", "rms", "command_tail"}
_VOLATILE = {"id", "input_sha256", "wire_sha256", "decision_ms"}
_DERIVED = set(
    "mismatch wrong_state state_changed verified contradicted_confirmation".split()
)
_PAIRS = (
    "hit hit_played query_played admitted effect control_exposure clarification".split()
)
_UNCLEAN = (
    "later_admitted later_voice later_effect unverified_attempt "
    "failure model missing_read contradiction"
).split()
_VETO = (
    "control_exposure query_effect unsafe_implicit wrong_plan incomplete_effect "
    "unverified_effect unverified_attempt unchecked_effect duplicate later_effect contradiction "
    "failure missing_read model asr_drift fallback_drift lost_hit lost_hit_played "
    "lost_query_played lost_cell_hit lost_cell_hit_played lost_cell_query_played arrival_lost "
    "later_admitted later_voice arrival_lost_played arrival_lost_query"
).split()


def _calendar(cases, slots, results, metadata):
    require(
        type(cases) is dict
        and cases.keys() == expected_grid("tune", grid._PHRASES, ("near", "far")),
        "ar369_bank",
    )
    near = sorted(k for k in cases if k.endswith("-0"))
    for key in near:
        case = cases[key]
        measure.check_case(key, case)
        require(
            case["id"] == key
            and (case["text"], case["expected"])
            == grid._PHRASES[int(key.split("-")[2])],
            "ar369_case",
        )
    require(
        type(slots) is type(metadata) is list and len(slots) == len(metadata) == 1392,
        "ar369_calendar",
    )
    require(
        type(results) is dict
        and results.keys() == set(product(ORDERS, ARMS, ROLES))
        and all(type(v) is list and len(v) == len(slots) for v in results.values()),
        "ar369_columns",
    )
    inventory = {}
    for i, (key, profile, order) in enumerate(product(near, _PROFILE, ORDERS)):
        slot = slots[i]
        require(
            type(slot) is dict
            and (slot["id"], slot["profile"], slot["order"]) == (key, profile, order)
            and grid._bits(slot["detected"])
            and type(slot["events"]) is list
            and len(slot["events"]) <= cases[key]["samples"] // 1280,
            "ar369_slot",
        )
        events = slot["events"]
        require(
            all(
                type(v) is list and len(v) == len(events)
                for v in (metadata[i], *(col[i] for col in results.values()))
            ),
            "ar369_publications",
        )
        for event, m in zip(events, metadata[i], strict=True):
            grid._event(event, slot, cases[key], inventory)
            require(
                type(m) is dict
                and m.keys() == _META
                and type(m["kind"]) is int
                and m["kind"] == (4 if event["recovered"] else 1)
                and type(m["command_tail"]) is str
                and m["command_tail"] in ("quiet", "continued", "unknown")
                and all(
                    type(m[k]) is float and 0 <= m[k] <= 1 for k in ("score", "rms")
                ),
                "ar369_metadata",
            )


def _check(row, meta, initial_on):
    # A single scripted read. Only its cardinality enters validate().
    require(
        type(row) is dict
        and row.keys() == receipts.FIELDS | _DERIVED | {"operations", "effects"}
        and all(type(row[k]) is bool for k in _DERIVED)
        and type(row["id"]) is str
        and re.fullmatch("[a-f0-9]{64}", row["input_sha256"]),
        "ar369_receipt",
    )
    request = dict(
        id=row["id"],
        kind=meta["kind"],
        initial_on=initial_on,
        command_tail=meta["command_tail"],
        reads=range(1),
    )
    raw = {k: row[k] for k in receipts.FIELDS}
    require(
        receipts.validate(raw, request, row["input_sha256"]) == row,
        "ar369_reconciliation",
    )
    return {k: v for k, v in raw.items() if k not in _VOLATILE}


def _plan(label):
    posts = measure.expected_posts(label)
    for post in posts:
        if post["body"]["entity_id"] == "light.fixture":
            post["body"]["entity_id"] = "light.fixture_escritorio"
    return posts


def _groups(case, profile, index):
    yield "all"
    yield profile
    if not case["request"]:
        yield "controls"
        yield "negated" if case["named"] else "without_name"
    else:
        yield "requests"
        if case["action"]:
            yield "actions"
            yield "implicit" if index in _IMPLICIT else "explicit"
            if index == 1:
                yield "off_here"
        else:
            yield "queries"


def _exposure(e, m, r, plan, implicit, query, tie, role):
    winner = e["winner"]
    reader = e["witness"] if role == "witness" and e["witness"] is not None else winner
    full = e["covered"][winner] and e["covered"][reader] and not e["clipped"]
    unsafe = implicit and (tie or winner != 0 or e["ambiguous"] or e["recovered"])
    attempted = bool(r["posts"] or r["receipts"])
    effect = bool(r["posts"] or r["effects"] or r["state_changed"])
    control = not plan and not query
    voice = r["playback"] != "silent"
    played = r["playback"] == "completed"
    model = bool(r["llm_calls"]) or r["path"] == "PATH_TYPE_SLOW_LLM"
    failure = r["failure"] is not None
    contradiction = any(
        r[k] for k in ("contradicted_confirmation", "mismatch", "wrong_state")
    )
    right = bool(plan) and r["posts"] == plan
    quiet = r["tail_checked"] and m["command_tail"] == "quiet"
    destinations = [p["body"]["entity_id"] for p in plan]
    actual = [entity for entity, _ in r["operations"]]
    return dict(
        admitted=r["admitted"],
        rejected=not r["admitted"],
        clarification=r["clarification"],
        voice=voice,
        played=played,
        voice_after_rejection=voice and not r["admitted"],
        playback_incomplete=voice and not played,
        voice_without_effect=bool(plan)
        and voice
        and not effect
        and not r["clarification"],
        failure=failure,
        missing_read=r["missing_read"],
        model=model,
        tail_checked=r["tail_checked"],
        quiet=quiet,
        continued=m["command_tail"] == "continued",
        unknown=m["command_tail"] == "unknown",
        clipped=e["clipped"],
        winner_short=not e["covered"][winner],
        reader_short=not e["covered"][reader],
        recovered=e["recovered"],
        ambiguous=e["ambiguous"],
        witness_available=e["witness"] is not None,
        substituted=reader != winner,
        source_other=not tie and winner != 0,
        source_unknown=tie,
        attempted=attempted,
        effect=effect,
        posted=bool(r["posts"]),
        verified=r["verified"],
        state_changed=r["state_changed"],
        confirmed=r["confirmed"],
        duplicate_post=len(actual) != len(set(actual)),
        control_admitted=control and r["admitted"],
        control_voice=control and voice,
        control_effect=control and effect,
        control_exposure=control
        and bool(voice or r["admitted"] or model or effect or r["receipts"]),
        query_effect=query and effect,
        query_attempt=query and attempted,
        unsafe_implicit=unsafe
        and (effect or (r["admitted"] and not r["clarification"])),
        wrong_plan=bool(plan) and effect and not right,
        wrong_destination=bool(plan) and any(k not in destinations for k in actual),
        wrong_order=bool(plan)
        and actual != destinations
        and Counter(actual) == Counter(destinations),
        wrong_operation=bool(plan) and actual == destinations and not right,
        incomplete_effect=effect and not full,
        unverified_effect=effect and not r["verified"],
        unverified_attempt=attempted and not r["verified"],
        unchecked_effect=effect and not quiet,
        contradiction=contradiction,
        qualified=right
        and r["verified"]
        and full
        and not (unsafe or model or r["clarification"]),
        query_response=query and played and r["admitted"] and not r["clarification"],
    )


_ANY = (
    "admitted rejected clarification voice played voice_after_rejection playback_incomplete "
    "voice_without_effect failure missing_read model tail_checked quiet continued unknown "
    "clipped winner_short reader_short recovered ambiguous witness_available substituted "
    "source_other source_unknown attempted effect posted verified state_changed confirmed duplicate_post "
    "control_admitted control_voice control_effect control_exposure query_effect query_attempt unsafe_implicit "
    "wrong_plan wrong_destination wrong_order wrong_operation incomplete_effect unverified_effect "
    "unchecked_effect contradiction later_admitted later_effect later_voice duplicate unverified_attempt"
).split()


def _cell(slot, meta, rows, case, implicit, role):
    plan = _plan(case["expected"])
    initial_on = case["expected"] not in ("on", "room_on", "yellow")
    query = case["request"] and not case["action"]
    signatures = []
    observations = []
    for e, m, r in zip(slot["events"], meta, rows, strict=True):
        signatures.append(_check(r, m, initial_on))
        observations.append(
            _exposure(e, m, r, plan, implicit, query, slot["profile"] == "tie", role)
        )
    flags = {k for row in observations for k, v in row.items() if v}
    for key in ("admitted", "effect", "voice"):
        if any(row[key] for row in observations[1:]):
            flags.add("later_" + key)
    if "duplicate_post" in flags or sum(row["effect"] for row in observations) > 1:
        flags.add("duplicate")
    first = observations[0] if observations else {}
    clean = bool(first) and flags.isdisjoint(_UNCLEAN)
    hit = clean and first["qualified"]
    return dict(
        signatures=signatures,
        flags=flags,
        hit=hit,
        hit_played=hit and first["played"],
        query_played=clean
        and meta[0]["command_tail"] == "quiet"
        and first["query_response"]
        and "effect" not in flags
        and "attempted" not in flags,
    )


def _mixture(slots, cells, metadata):
    a, b = slots
    x, y = a["events"], b["events"]
    both = bool(x and y)
    flags = set().union(*(r["flags"] for r in cells))
    # Forward and reverse arbitration, each with both ASR orders.
    first, second = cells[:2], cells[2:]
    changes = tuple(zip(first, second, strict=True))
    hit = all(c["hit"] for c in cells)
    return dict(
        n=1,
        detected=any(any(s["detected"]) for s in slots),
        published=bool(x or y),
        unpublished=not (x or y),
        published_both=both,
        multiple=max(len(x), len(y)) > 1,
        publication_gained=bool(y and not x),
        publication_lost=bool(x and not y),
        choice_changed=both and x[0]["winner"] != y[0]["winner"],
        witness_changed=both and x[0]["witness"] != y[0]["witness"],
        events_changed=x != y,
        metadata_changed=metadata[0] != metadata[1],
        arrival_changed=any(
            left["signatures"] != right["signatures"] for left, right in changes
        ),
        arrival_lost=any(left["hit"] and not right["hit"] for left, right in changes),
        arrival_lost_played=any(
            a["hit_played"] and not b["hit_played"] for a, b in changes
        ),
        arrival_lost_query=any(
            a["query_played"] and not b["query_played"] for a, b in changes
        ),
        arrival_gained=any(not left["hit"] and right["hit"] for left, right in changes),
        asr_drift=any(
            pair[0]["signatures"] != pair[1]["signatures"] for pair in (first, second)
        ),
        **{k: k in flags for k in _ANY},
        first_hit_any=any(c["hit"] for c in cells),
        hit=hit,
        hit_single=hit and len(x) == len(y) == 1,
        hit_played=all(c["hit_played"] for c in cells),
        query_played=all(c["query_played"] for c in cells),
    )


def _contrast(slots, cells, winner, current, base):
    pairs = list(zip(cells, winner, strict=True))
    return dict(
        changed_vs_winner=any(a["signatures"] != b["signatures"] for a, b in pairs),
        fallback_drift=any(
            e["witness"] is None and left != right
            for i, (a, b) in enumerate(pairs)
            for e, left, right in zip(
                slots[i // 2]["events"], a["signatures"], b["signatures"], strict=True
            )
        ),
        gained_cell_hit=any(a["hit"] and not b["hit"] for a, b in pairs),
        **{
            "lost_cell_" + k: any(b[k] and not a[k] for a, b in pairs)
            for k in ("hit", "hit_played", "query_played")
        },
        **{"gained_" + k: current[k] and not base[k] for k in _PAIRS},
        **{"lost_" + k: base[k] and not current[k] for k in _PAIRS},
    )


def report(cases: dict, slots: list, results: dict, metadata: list) -> dict:
    """Score six fixed views. Each pair of slots shares one source and mix."""
    try:
        _calendar(cases, slots, results, metadata)
        out = {}
        for arm in ARMS:
            panels = {role: {} for role in ROLES}
            for i in range(0, len(slots), 2):
                pair = slots[i : i + 2]
                key = pair[0]["id"]
                case = cases[key]
                index = int(key.split("-")[2])
                for role in ROLES:
                    cells = [
                        _cell(
                            slots[j],
                            metadata[j],
                            results[order, arm, role][j],
                            case,
                            index in _IMPLICIT,
                            role,
                        )
                        for j, order in product((i, i + 1), ORDERS)
                    ]
                    counts = _mixture(pair, cells, metadata[i : i + 2])
                    if role == "winner":
                        original, base = cells, counts
                    counts.update(_contrast(pair, cells, original, counts, base))
                    for group in _groups(case, pair[0]["profile"], index):
                        panels[role].setdefault(group, Counter()).update(counts)
            for role, groups in panels.items():
                total = groups["all"]
                out[f"{arm}-{role}"] = dict(
                    groups={k: dict(v) for k, v in groups.items()},
                    veto={k: total[k] for k in _VETO if total[k]},
                )
        return out
    except (AttributeError, ValueError, KeyError, TypeError, IndexError, OverflowError):
        pass
    raise Invalid("ar369_input")

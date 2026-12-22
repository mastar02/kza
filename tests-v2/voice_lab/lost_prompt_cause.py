"""WK340-S. Observed FT63 response paths on the same WK334 inputs.

The caller verifies payloads, hashes, chronological order and FT63 scores,
using FJ1 for .60 and PJ87 for .81. These rows alone cannot reconstruct the
reads. Attempt means a captured speech part or TTS event, not a timeout by
itself. Played requires FT63's complete single-part playback. A model call
in the same trial does not establish who wrote the reply. A path, a reason
or an exact phrase is an observation, never authority or control credit.

Groups overlap. Counts refer to positions in a single arm. Conditions are
joined within a pass before taking either/both. Across compares either-pass
sets between versions, distinguishing disjoint orders. Differences compare
versions within each order. A changed receipt has one kind per order, in
priority order: device evidence, isolated literal F11/F12 prompt change,
at least one explicit negative reply without a model, other. The condition
abstention_without_model applies to the abstaining side only. Its only60,
only81 and both counts partition each pass. A model call by the opposite
side is counted separately, regardless of nominal route. Kinds and sides
can differ by order, so the either-pass counts are not additive.
Input drift is separate from output drift. No raw evidence leaves the report.
"""

import re

import delivery_echo_receipts as ft63
from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode
import journey_reasons as reasons
import lost_effects as wk
import prompt_reference as pj

_FIELDS = ft63._OUTPUT.split()
_COUNTS = "reads_used reads_requested speech_parts tts_events llm_calls".split()
_GROUPS = (
    "all new references variants f02 f11 f12 actions queries clarifications controls "
    "new_controls cancelled tune_controls holdout_controls guard_controls"
).split()
_ACROSS = "attempt played control_reply model contact abstention clarification".split()
_TTS = "admitted denied model fast slow rejected compound slow_no_call".split()
_SIGNALS = (
    "attempt played incomplete speech tts_event completed turn skipped failed contact "
    "silent_no_model fast slow slow_no_call rejected compound admitted denied model "
    "attempted changed control_reply control_effect query_effect false_confirmation "
    "abstention clarification played_other played_lookup played_contact "
    "played_weak_fragment played_withdrawn played_negation played_repair "
    "played_wake_veto played_missing_read"
).split() + [f"{phase}_{k}" for phase in ("attempt", "played") for k in _TTS]
_LITERALS = sorted(set(reasons._NEGATIVE.values()) | set(reasons._CLARIFY.values()))
_SIGNALS += ["literal_" + name for name in _LITERALS]
_DELTA = (
    "changed effect_evidence prompt_literal_only abstention_without_model other "
    "reply_only expected_prompt_only reply route reason admission model playback score "
    "abstention_added abstention_removed score_only "
    "abstention_only60 abstention_only81 abstention_both "
    "abstention60_model81 abstention81_model60"
).split()


def _prompts(cases):
    """One distinct substitution per family, including positions without a clip."""
    names = {"ask_scene": "scene", "ask_climate": "climate"}
    families = {}
    for case in cases.values():
        name = names.get(case["expected"])
        if name is None:
            continue
        old, new = fj.oracle(case), pj.oracle(case)
        require(type(old) is type(new) is dict, "wk340s_prompts")
        a, b = old.get("reply"), new.get("reply")
        replacement = dict(old, reply=b)
        require(
            old.get("kind") == "clarification"
            and type(a) is type(b) is str
            # JSON equates tuples with lists, Python equates bools with ints.
            and replacement == new
            and encode(replacement) == encode(new)
            and a.strip()
            and b.strip()
            and reasons._CLARIFY.get(a) == name
            and b not in reasons._CLARIFY
            and a not in reasons._NEGATIVE
            and b not in reasons._NEGATIVE
            and families.setdefault(name, (a, b)) == (a, b),
            "wk340s_prompts",
        )
    require(
        len({text for pair in families.values() for text in pair}) == 4,
        "wk340s_prompts",
    )
    return {pair: name for name, pair in families.items()}


def _check(r, s, c, arm, expected):
    # WK340-W already ran _wire with each real payload. Cross-check observable
    # fields here without fabricating any part of the ASR script.
    wk._check(c, arm, s)
    require(
        wk._mapping(r, _FIELDS)
        and r["schema"] == "ft63-echo-result-v1"
        and all(
            type(r[k]) is str and re.fullmatch("[0-9a-f]{64}", r[k])
            for k in ("key", "input_sha256")
        )
        and r["status"] == ("turn" if s["turn"] else "no_turn")
        and r["admitted"] is (s["admitted"] if s["turn"] else None)
        and r["command_tail"] == "quiet"
        and r["suggestion"] is r["multi_rate_gate"] is None
        and all(ft63.uint(r[k]) and r[k] == s[k] for k in _COUNTS)
        and r["missing_read"] is s["missing_read"]
        and r["tail_checked"] is s["tail_checked"]
        and (r["skip"] is not None) is s["skipped"]
        and (r["failure"] is not None) is s["failed"]
        and (r["skip"] is None or r["skip"] in ft63._SKIP)
        and all(r[k] is None or ft63.string(r[k]) for k in ("failure", "reason"))
        and r["wake_gate"] in ft63._WAKE
        and (r["path"] in ft63._PATHS or (r["path"] is None and not s["admitted"]))
        and (s["turn"] or r["path"] is r["wake_gate"] is r["reason"] is None)
        and r["playback"] in ft63.checks.PLAYBACK | {"failed"}
        and ft63._text(r["reply"])
        and (r["speech_parts"] or not r["reply"])
        and (
            r["playback"] != "silent"
            or not (r["tts_events"] or s["admitted"] or s["failed"])
        )
        and (r["playback"] != "failed" or s["failed"])
        and (r["playback"] != "timeout" or s["admitted"] or r["tts_events"])
        and (
            r["playback"] not in ("completed", "cancelled", "unconfirmed")
            or r["tts_events"]
        ),
        "wk340s_wire",
    )
    actual, device = ft63._device(r, expected)
    claim, false, wrong = ft63._claims(r, actual)
    played = (
        r["playback"] == "completed"
        and r["tts_events"] == 2
        and r["speech_parts"] == 1
        and bool(r["reply"].strip())
    )
    require(
        all(s[k] == v for k, v in device.items())
        and (claim, false, wrong)
        == (s["confirmation_claim"], s["false_confirmation"], s["wrong_state_answer"])
        and s["bad_gate"] is (r["wake_gate"] is not None)
        and s["quiet"]
        is (s["tail_checked"] and r["reason"] not in ft63.measure.TAIL_VETOES)
        and s["wrong_route"]
        is (s["request"] and s["turn"] and r["path"] != expected["path"])
        and s["time_form"] is bool(ft63._CLOCK.fullmatch(r["reply"]))
        and s["playback_complete"] is played
        and s["correct_reply"]
        is (s["hit"] and played and r["reply"] == expected["reply"]),
        "wk340s_projection",
    )


def _signals(r, s, prompts):
    path, reason = r["path"], r["reason"]
    played = s["playback_complete"]
    attempt = bool(r["speech_parts"] or r["tts_events"])
    slow = path == "PATH_TYPE_SLOW_LLM"
    contact = s["attempted"] or s["changed"]
    flags = {k for k in _SIGNALS if s.get(k) is True}
    for name, observed in dict(
        attempt=attempt,
        played=played,
        incomplete=attempt and not played,
        speech=r["speech_parts"],
        tts_event=r["tts_events"],
        completed=r["playback"] == "completed",
        silent_no_model=r["playback"] == "silent" and not (attempt or s["model"]),
        contact=contact,
    ).items():
        if observed:
            flags.add(name)
    markers = dict(
        admitted=s["admitted"],
        denied=s["denied"],
        model=s["model"],
        fast=bool(path and path.startswith("PATH_TYPE_FAST_")),
        slow=slow,
        rejected=path == "PATH_TYPE_REJECTED",
        compound=path == "PATH_TYPE_COMPOUND",
        slow_no_call=slow and not s["model"],
    )
    flags.update(k for k, v in markers.items() if v)
    for phase in ("attempt", "played"):
        if phase in flags:
            flags.update(phase + "_" + k for k, v in markers.items() if v)
    if not played:
        return flags
    for label, yes in dict(
        weak_fragment=reason == "weak_named_fragment",
        repair=reason == "repaired_light_switch",
        negation=reason == "non_immediate:negation",
        withdrawn=reason
        in (
            "withdrawn_light_switch",
            "withdrawn_household_query",
            "withdrawn_reminder_read",
        ),
        wake_veto=s["bad_gate"] or reason == "unverified_wake",
        missing_read=s["missing_read"],
        contact=contact,
        lookup=s["forecast_posts"],
    ).items():
        if yes:
            flags.add("played_" + label)
    # Literal categories require one complete local utterance with no model,
    # failure, service POST, device attempt or state change.
    if s["turn"] and not (s["failed"] or s["model"] or s["posted"] or contact):
        text = r["reply"]
        if text in reasons._NEGATIVE:
            flags.update(("abstention", "literal_" + reasons._NEGATIVE[text]))
            return flags
        label = prompts.get(text)
        if (
            label
            and s["admitted"]
            and (
                label not in ("room_verb", "repeat") or "played_weak_fragment" in flags
            )
            and (label != "room_verb" or path == "PATH_TYPE_FAST_DOMOTICS")
        ):
            flags.update(("clarification", "literal_" + label))
            return flags
    flags.add("played_other")
    return flags


def _changes(a, b):
    # Compare decoded records. Input stamps belong to the script, never to
    # an output change. The caller binds them separately for both versions.
    return {k for k in _FIELDS if k not in ("key", "input_sha256") and a[k] != b[k]}


def _difference(a, b, x, y, left, right, pairs):
    changed = _changes(a, b)
    flags = {"score"} if x != y else set()
    if not changed:
        return flags | {"score_only"} if flags else flags
    flags.add("changed")
    for field, name in (
        ("reply", "reply"),
        ("path", "route"),
        ("reason", "reason"),
        ("admitted", "admission"),
        ("llm_calls", "model"),
    ):
        if field in changed:
            flags.add(name)
    if changed & {"playback", "tts_events", "speech_parts"}:
        flags.add("playback")
    if changed == {"reply"}:
        flags.add("reply_only")
    if ("abstention" in left) != ("abstention" in right):
        flags.add("abstention_added" if "abstention" in right else "abstention_removed")

    def actions(row):
        return [p for p in row["posts"] if p != ft63._FORECAST]

    if changed & {"transition", "climate", "receipts", "confirmed"} or actions(
        a
    ) != actions(b):
        flags.add("effect_evidence")
    elif (
        changed == {"reply"}
        and (a["reply"], b["reply"]) in pairs
        and "clarification" in left & right
    ):
        flags.add("prompt_literal_only")
        if x["complete"] and y["complete"]:
            flags.add("expected_prompt_only")
    elif "abstention" in left | right:
        flags.add("abstention_without_model")
        if "abstention" in left & right:
            flags.add("abstention_both")
        elif "abstention" in left:
            flags.add("abstention_only60")
            if "model" in right:
                flags.add("abstention60_model81")
        else:
            flags.add("abstention_only81")
            if "model" in left:
                flags.add("abstention81_model60")
    else:
        flags.add("other")
    return flags


def _mask(a, b):
    return {k: int(k in a) + 2 * int(k in b) for k in a | b}


def _one(k, arm, cases, rows, scores, expected, prompts, pairs, seen):
    results, marks, deltas = [], [], []
    for order in wk.ORDERS:
        a, b = (r[order][arm][k] for r in rows)
        x, y = (s[order][arm][k] for s in scores)
        # The scripts must agree on provision. Demand and use may differ.
        require(type(x) is type(y) is dict, "wk340s_reads")
        provided, other = x.get("reads_provided"), y.get("reads_provided")
        require(
            type(provided) is type(other) is int and provided == other,
            "wk340s_reads",
        )
        for r, s, oracle in zip((a, b), (x, y), expected, strict=True):
            _check(r, s, cases[k], arm, oracle)
        require(
            a["key"] == b["key"] and a["input_sha256"] == b["input_sha256"],
            "wk340s_binding",
        )
        # Identical scripts may recur for one position, even across arms.
        token, pin = a["key"], a["input_sha256"]
        require(
            seen[0].setdefault(token, (k, pin, provided)) == (k, pin, provided)
            and seen[1].setdefault(pin, token) == token,
            "wk340s_duplicate",
        )
        left, right = _signals(a, x, prompts), _signals(b, y, prompts)
        results.append((a, b, x, y))
        marks.append((left, right))
        deltas.append(_difference(a, b, x, y, left, right, pairs))
    a, b, x, y = results[0]
    c, d, u, v = results[1]
    return dict(
        v60=_mask(marks[0][0], marks[1][0]),
        v81=_mask(marks[0][1], marks[1][1]),
        differences=_mask(*deltas),
        drift=dict(
            input=a["key"] != c["key"],
            receipt60=bool(_changes(a, c)),
            receipt81=bool(_changes(b, d)),
            score60=x != u,
            score81=y != v,
        ),
    )


def _columns(cases, entries, rows, scores):
    keys = wk._inventory(cases, entries)
    # _mask assigns positional bits. WK340-W emits both rows and scores in this order.
    require(wk.ORDERS == ("forward", "reverse"), "wk340s_orders")
    for data in (*rows, *scores):
        require(
            wk._mapping(data, wk.ORDERS) and tuple(data) == wk.ORDERS, "wk340s_orders"
        )
        for columns in data.values():
            require(wk._mapping(columns, wk.ARMS), "wk340s_arms")
            for table in columns.values():
                require(
                    type(table) is dict
                    and all(type(k) is str for k in table)
                    and list(table) == keys,
                    "wk340s_order",
                )
    pairs = _prompts(cases)
    prompts = dict(reasons._CLARIFY)
    prompts.update({new: name for (_, new), name in pairs.items()})
    seen = {}, {}
    expected = {k: (fj.oracle(cases[k]), pj.oracle(cases[k])) for k in keys}
    return {
        arm: {
            k: _one(k, arm, cases, rows, scores, expected[k], prompts, pairs, seen)
            for k in keys
        }
        for arm in wk.ARMS
    }


def _count(batch, field, name):
    values = [v[field].get(name, 0) for v in batch]
    return dict(
        any=len(values) - values.count(0),
        both=values.count(3),
        forward_only=values.count(1),
        reverse_only=values.count(2),
    )


def _across(batch, name):
    pairs = [(v["v60"].get(name, 0), v["v81"].get(name, 0)) for v in batch]
    return dict(
        only60=sum(bool(a) and not b for a, b in pairs),
        only81=sum(bool(b) and not a for a, b in pairs),
        both=sum(bool(a and b) for a, b in pairs),
        same_order=sum(bool(a & b) for a, b in pairs),
        opposite_only=sum(bool(a and b) and not a & b for a, b in pairs),
    )


def _panel(rows, columns):
    keys = [r["key"] for r in rows if r["clip"] is not None]
    arms = {}
    for arm, column in columns.items():
        batch = [column[k] for k in keys]
        arms[arm] = dict(
            v60={k: _count(batch, "v60", k) for k in _SIGNALS},
            v81={k: _count(batch, "v81", k) for k in _SIGNALS},
            differences={k: _count(batch, "differences", k) for k in _DELTA},
            across={k: _across(batch, k) for k in _ACROSS},
            drift={
                k: sum(v["drift"][k] for v in batch)
                for k in ("input", "receipt60", "receipt81", "score60", "score81")
            },
        )
    return dict(n=len(rows), closed=len(keys), arms=arms)


def report(cases, entries, rows60, rows81, scores60, scores81):
    """Count observations and version changes once per position per arm."""
    try:
        columns = _columns(cases, entries, (rows60, rows81), (scores60, scores81))
        return dict(
            groups={
                k: _panel(v, columns)
                for k, v in wk._groups(cases, entries)
                if k in _GROUPS or k.startswith(("control_", "new_", "cancelled_"))
            }
        )
    except (
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        ArithmeticError,
        StopIteration,
    ):
        pass
    raise Invalid("wk340s_input")

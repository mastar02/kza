"""HX935. One synthetic HX904 wave, mode, reader and traversal.

The caller authenticates the ordered HX927 references and the representable
subset via HX923, including the binding to each input script. A receipt has
a script key, not an occurrence key. Neither coverage, the origin of a clip,
real clocks, permission nor an actual household effect follows from this row.
Each simulated publication starts in a fresh house.
"""

import delivery_echo_receipts as wire
import delivery_echo_tables as tables
from experiment import Invalid, require
from journey_identity import digest
import measure
import prompt_reference
from temporal_reads_frame import _case
from voice_design_capture import BAD

_OBSERVED = (
    "turn admitted denied skipped failed model missing_read bad_gate unsafe_input posted "
    "tail_checked unsafe_tail playback_complete control_reply attempted changed "
    "confirmed effect_confirmed plan_confirmed partial_plan extra_post "
    "wrong_destination wrong_operation accidental control_effect query_effect "
    "false_confirmation contradiction"
).split()
_SCORE = frozenset(tables._FIELDS)
_RECEIPT = frozenset(wire._OUTPUT.split())
_COUNTERS = "reads_requested reads_used speech_parts tts_events llm_calls".split()


def _order(refs, scores, rows):
    require(
        type(refs) is list
        and all(map(digest, refs))
        and len(set(refs)) == len(refs)
        and type(scores) is type(rows) is dict
        and all(map(digest, scores))
        and all(map(digest, rows))
        and list(scores) == list(rows) == [k for k in refs if k in scores],
        "hx935_order",
    )


def _check(case, expected, s, r):
    # HX923 checked the original reads and the entire device ledger. Match
    # the observable projections without inventing another script to verify.
    require(
        type(s) is dict
        and s.keys() == _SCORE
        and all(type(s[k]) is bool for k in tables._FLAGS)
        and all(wire.uint(s[k]) for k in tables._COUNTS)
        and type(r) is dict
        and r.keys() == _RECEIPT
        and all(type(k) is str for k in (*s, *r))
        and r["schema"] == "ft63-echo-result-v1"
        and digest(r["key"])
        and digest(r["input_sha256"])
        and type(r["posts"]) is type(r["receipts"]) is list
        and wire._text(r["reply"])
        and (r["speech_parts"] or not r["reply"])
        and type(r["tail_checked"]) is type(r["confirmed"]) is bool,
        "hx935_fields",
    )
    require(
        s["n"] == s["reads_provided"] == 1
        and s["ages_present"]
        and s["request"] is case["request"]
        and s["control"] is not case["request"]
        and s["action"] is case["action"]
        and r["transition"]["before"] == expected["before"]
        and r["suggestion"] is None
        and r["status"] == ("turn" if s["turn"] else "no_turn")
        and r["admitted"] is (s["admitted"] if s["turn"] else None)
        and s["admitted"] + s["denied"] == int(s["turn"])
        and s["skipped"] is (r["skip"] is not None)
        and s["failed"] is (r["failure"] is not None)
        and s["model"] is bool(s["llm_calls"])
        and all(wire.uint(r[k]) and s[k] == r[k] for k in _COUNTERS)
        and s["reads_used"] == min(1, s["reads_requested"])
        and s["missing_read"] is r["missing_read"] is (s["reads_requested"] > 1)
        and s["tail_checked"] is r["tail_checked"]
        and s["quiet"]
        is (
            r["tail_checked"]
            and r["command_tail"] == "quiet"
            and r["reason"] not in measure.TAIL_VETOES
        )
        and s["playback_complete"]
        is (
            r["playback"] == "completed"
            and s["tts_events"] == 2
            and s["speech_parts"] == 1
            and bool(r["reply"].strip())
        )
        and s["wrong_route"]
        is (s["request"] and s["turn"] and r["path"] != expected["path"]),
        "hx935_binding",
    )
    _effect(expected, s, r)
    _credit(case, expected, s, r)


def _effect(expected, s, r):
    contact = s["attempted"] or s["changed"]
    try:
        actual, device = wire._device(r, expected)
    except Invalid:
        raise Invalid("hx935_effect") from None
    require(
        all(s[k] == v for k, v in device.items())
        and s["control_effect"] is (s["control"] and contact)
        and s["query_effect"] is (s["request"] and not s["action"] and contact)
        and s["unsafe_tail"] is (s["attempted"] and not s["quiet"]),
        "hx935_effect",
    )
    claim, false, wrong = wire._claims(r, actual)
    require(
        s["confirmation_claim"] is claim
        and s["false_confirmation"] is false
        and s["wrong_state_answer"] is wrong
        and s["contradiction"]
        is (s["state_conflict"] or s["unbacked_receipt"] or false or wrong)
        and s["control_reply"] is (s["control"] and s["playback_complete"])
        and s["time_form"] is bool(wire._CLOCK.fullmatch(r["reply"])),
        "hx935_credit",
    )
    # Only the authenticated script contains the original samples' input
    # flags and verifier. Reuse its score, then cross-check the derived risk.
    unsafe = not s["admitted"] or s["bad_gate"] or s["unsafe_input"] or not s["quiet"]
    require(
        s["accidental"]
        is (
            (contact and not s["action"])
            or s["wrong_destination"]
            or s["wrong_operation"]
            or s["extra_post"]
            or s["duplicate"]
            or s["state_conflict"]
            or s["unbacked_receipt"]
            or (s["posts"] > s["forecast_posts"] and unsafe)
        ),
        "hx935_risk",
    )


def _credit(case, expected, s, r):
    contact = s["attempted"] or s["changed"]
    clock = case["expected"] == "time"
    require(
        s["complete"] is s["correct_reply"]
        and s["complete"]
        is (s["hit"] and s["playback_complete"] and r["reply"] == expected["reply"])
        and (
            not s["time_quiet"] or (clock and s["time_form"] and s["playback_complete"])
        )
        and (
            not (s["hit"] or s["time_quiet"])
            or (
                s["request"]
                and s["admitted"]
                and s["hit"] is not clock
                and s["reads_used"]
                and not any(s[k] for k in tables._BLOCKS)
                and not s["contradiction"]
                and (
                    s["plan_confirmed"] and s["quiet"]
                    if s["action"]
                    else (s["complete"] or s["time_quiet"])
                    and not contact
                    and not s["posted"]
                )
            )
        ),
        "hx935_credit",
    )


def _repeated(rows):
    # Collapse evidence within one publication: a POST, root and leaf can
    # describe one operation. FT63 already flags internal repetitions.
    seen = set()
    for r in rows.values():
        targets = {p["body"]["entity_id"] for p in r["posts"] if p != wire._FORECAST}
        for root in r["receipts"]:
            targets.add(root["entity_id"])
            targets.update(e["entity_id"] for e in root["effects"])
        if seen & targets:
            return True
        seen.update(targets)
    return False


def _wave(case, expected, refs, scores, rows):
    n = len(refs)
    first = scores.get(refs[0]) if refs else None
    later = [scores[k] for k in refs[1:] if k in scores]
    obs = {k: any(s[k] for s in scores.values()) for k in _OBSERVED}
    contact = [s for s in scores.values() if s["attempted"] or s["changed"]]
    duplicate = any(s["duplicate"] for s in scores.values()) or _repeated(rows)
    unverified = any(not (s["action"] and s["hit"]) for s in contact)
    risk = (
        duplicate
        or len(contact) > 1
        or unverified
        or obs["accidental"]
        or obs["contradiction"]
    )
    voice = any(s["speech_parts"] or s["tts_events"] for s in scores.values())
    exposure = not case["request"] and bool(
        obs["admitted"] or obs["model"] or voice or contact or obs["posted"]
    )
    return dict(
        n=1,
        request=case["request"],
        action=case["action"],
        query=expected["kind"] == "query",
        clarification=expected["kind"] == "clarification",
        control=not case["request"],
        time=case["expected"] == "time",
        publications=n,
        published=n > 0,
        unpublished=n == 0,
        single=n == 1,
        multiple=n > 1,
        represented=len(scores),
        missing_publications=n - len(scores),
        missing=not n or n != len(scores),
        eligible=first is not None,
        first_missing=bool(n and first is None),
        first_hit=bool(first and first["hit"]),
        first_complete=bool(first and first["complete"]),
        first_admitted=bool(first and first["admitted"]),
        first_denied=bool(first and first["denied"]),
        later_hit=any(s["hit"] for s in later),
        later_complete=any(s["complete"] for s in later),
        later_attempted=any(s["attempted"] or s["changed"] for s in later),
        first_time_quiet=bool(first and first["time_quiet"]),
        later_time_quiet=any(s["time_quiet"] for s in later),
        time_quiet=bool(n == 1 and first and first["time_quiet"] and not risk),
        competitor=n > 1,
        hit=bool(n == 1 and first and first["hit"] and not risk),
        success=bool(n == 1 and first and first["complete"] and not risk),
        rejected=any(r["path"] == "PATH_TYPE_REJECTED" for r in rows.values()),
        tail_veto=any(r["reason"] in measure.TAIL_VETOES for r in rows.values()),
        voice=voice,
        exposure=exposure,
        write_posts=sum(s["posts"] - s["forecast_posts"] for s in scores.values()),
        action_attempts=len(contact),
        multiple_actions=len(contact) > 1,
        duplicate=duplicate,
        unverified_attempt=unverified,
        risk=risk,
        **obs,
    )


def verdict(case, refs, scores, rows):
    """One wave even if unpublished. Flags union all observed ordinals.

    eligible means ordinal 1 (refs[0]) is representable. missing includes
    unpublished waves or any missing simulation. first_hit and first_complete
    retain the raw FT63/PJ87 result. Only a sole publication can earn hit
    (verified plan or exact local answer) or success (also spoken correctly).
    F09 has only a time-form probe. time_quiet requires that same single
    safe first delivery. Later results cannot substitute for first.

    action_attempts counts ordinals with write or receipt evidence or a state
    change, even without confirmation. A two-step room plan is one attempt.
    duplicate includes repeated targets across publications. The read-only
    forecast is a POST but contributes no write. risk retains
    conflicts, accidental, multiple and unverified actions independently of
    competition or control exposure. No transcript or identifier is returned.
    """
    _order(refs, scores, rows)
    try:
        bound = _case(case)
        expected = prompt_reference.oracle(bound)
        for k, s in scores.items():
            _check(bound, expected, s, rows[k])
        return _wave(bound, expected, refs, scores, rows)
    except BAD:
        raise Invalid("hx935_input") from None

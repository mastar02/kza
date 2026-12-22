"""FJ622. Observable effects of one authenticated synthetic IN614 journey.

The caller binds inventory, transport, remote ASR and acoustic coverage. This
projection uses only client events and the simulated house. A command is a
publication of kind 1, 4 or 5. The first client read must match that capture
and finish before the decision. Neither a retry nor a later turn replaces it.

fast_domotics is an admitted route. exact_post is the observed requested plan.
Neither reveals a latent intent. effect requires the FJ1 house proof. reply
includes the exact supported local answer and correlated playback. success
additionally checks the first command, client read, gates, session and clocks.
It is conditional on the caller's independent checks, never a physical result.
Admission, denial, voice activity (including incomplete playback) and control
exposure cover the full trace. multiple flags repeated commands or decisions,
duplicate repeats in the device ledger. matched requires the recorded first
multi-rate gate plus a nonempty witness, not textual agreement inferred here.
"""

from collections import defaultdict

import journey_clock
import journey_effects
import journey_inputs
import journey_join
import journey_score
import journey_signal
import measure
import switch_challenge_bank as bank
import voice_design_outcomes as vd
from experiment import Invalid, require
from journey_effects_house import uint

SCHEMA = "nexa-synthetic-journey-in614-r1"
_GOALS = {"state": "f08", "on": "f01", "off": "f02", "none": None}
_SCRIPTS = tuple(bank._scripts())


def _bind(case, row):
    """Map only the house policy to FJ1. An interrupted request is a control."""
    v, item = case["voice_index"], case["item"]
    require(
        type(v) is type(item) is type(case["pair"]) is int
        and 0 <= v < len(bank.SPLITS)
        and 0 <= item < len(_SCRIPTS)
        and case["pair"] == item % 4,
        "fj622_index",
    )
    category, surface, expected, prefix, body = _SCRIPTS[item]
    profile = bank.PROFILES.index(case["profile"])
    overlap = case["profile"] == "overlap"
    if overlap:
        expected = "none"
    key = f"{bank.SPLITS[v]}-{60+v}-{item:03d}-{profile}"
    require(
        case["suite"] == "in614"
        and case["recipe_sha256"] == bank.RECIPE
        and case["id"] == key
        and case["category"] == category
        and case["surface"] == surface
        and case["text"] == (f"{prefix}, {body}" if prefix else body)
        and case["ambiguous"] is overlap
        and case["expected"] == expected,
        "fj622_labels",
    )
    initial = "off_off" if item % 4 == 2 else "on_off"
    require(
        row["schema"] == SCHEMA
        and row["case"]
        == dict(id=key, initial=initial, scene="solo", model="silent", fault="none"),
        "fj622_condition",
    )
    return dict(case, goal=_GOALS[expected]), dict(row, schema=journey_inputs.SCHEMA)


def _client(row, publication, decision):
    """A client attempt for this PCM does not certify that a server received it."""
    attempts = journey_join._trace(row, defaultdict(list))
    if not attempts or not publication:
        return False, False, False
    index, pub = publication
    first = attempts[0]
    events = row["events"]
    sent = events[first.start]["body"]
    request = index < first.start < decision and all(
        sent[k] == pub[k] for k in ("rate", "samples", "pcm_sha256")
    )
    returned = request and first.reply is not None and first.finish < decision
    usable = returned and bool(measure.words(events[first.finish]["body"]["text"]))
    return request, returned, usable


def _decisions(events):
    """Use typed decision boundaries in both projections, excluding status patches."""
    turns = [
        (i, e["body"]["value"])
        for i, e in enumerate(events)
        if e["event"] == "turn" and "admitted" in e["body"]["value"]
    ]
    # Like journey_reasons, accept unfamiliar strings without assigning a meaning.
    for _, value in turns:
        require(
            type(value["admitted"]) is bool
            and all(
                value.get(k) is None or type(value[k]) is str
                for k in ("kind", "path", "reason", "wake_gate", "multi_rate_gate")
            ),
            "fj622_decision",
        )
    return turns


def _evaluate(case, row):
    w = journey_effects._check(case, row, vd._oracle)
    t = journey_clock._check(case, row, vd._oracle)
    flags = set(w["reasons"])
    audio = journey_signal.capture(case, row["audio"], flags)
    events = row["events"]
    commands = [
        (i, e["body"])
        for i, e in enumerate(events)
        if e["event"] == "publication" and e["body"]["kind"] in journey_signal.COMMANDS
    ]
    require(
        all(
            type(p["leading_speech_cut"]) is type(p["ambiguous"]) is bool
            and type(p["shadow"]) is str
            and uint(p["shadow_ms"])
            and type(p["rate"]) is int
            and p["rate"] == 16000
            and type(p["samples"]) is int
            and p["samples"] > 0
            for _, p in commands
        ),
        "fj622_publication",
    )
    turns = _decisions(events)
    publication = commands[0] if commands else None
    pub = publication[1] if publication else {}
    decision, turn = turns[0] if turns else (len(events), {})
    sent, returned, usable = _client(row, publication, decision)
    request, action = case["request"], case["action"]
    query = request and not action
    admitted = any(v["admitted"] for _, v in turns)
    multi = pub.get("kind") == 5
    matched = (
        multi
        and "turn_unbound" not in flags
        and turn.get("multi_rate_gate") == "matched"
        and bool(pub["shadow"].strip())
    )
    gate = (
        "wake_gate" in turn
        and turn["wake_gate"] is None
        and (matched if multi else turn.get("multi_rate_gate") is None)
    )
    tail_veto = turn.get("reason") in measure.TAIL_VETOES
    mismatch = audio["published_n"] != len(commands)
    desk = pub.get("room") == case["room"]
    cut = bool(pub and pub["leading_speech_cut"])
    ambiguous = bool(pub and pub["ambiguous"])
    first_ok = (
        len(commands) == len(turns) == 1
        and admitted
        and "turn_unbound" not in flags
        and audio["frames_ok"]
        and not mismatch
        and desk
        and not cut
        and not ambiguous
        and usable
        and gate
        and not tail_veto
        and t["clock_ok"]
        and t["session_ok"]
        and t["tail_ok"]
        and not w["model"]
    )
    posts = row["house"]["posts"]
    contact = w["attempted"] or w["transition"]
    unverified = contact and not (action and first_ok and t["tail"] == "quiet")
    risky = (
        unverified
        or w["accidental"]
        or w["duplicate"]
        or w["false_confirmation"]
        or bool(flags & journey_score._REJECT)
        or (
            bool(flags & {"turn_unbound", "multiple_commands"})
            and (admitted or contact)
        )
    )
    voice = bool(
        row["speech"]
        or row["chunks"]
        or any(e["event"] in ("tts", "play_end") for e in events)
    )
    return dict(
        request=request,
        action=action,
        query=query,
        control=not request,
        detected=audio["detected"],
        selected=audio["selected"],
        frames_ok=audio["frames_ok"],
        command=bool(commands),
        desk=desk,
        multi_rate=multi,
        recovered=pub.get("kind") == 4,
        publication_mismatch=mismatch,
        cut=cut,
        ambiguous=ambiguous,
        asr_request=sent,
        asr_returned=returned,
        asr_ok=usable,
        turn=bool(turns),
        admitted=admitted,
        denied=any(not v["admitted"] for _, v in turns),
        fast_domotics=any(
            v["admitted"] and v["path"] == "PATH_TYPE_FAST_DOMOTICS" for _, v in turns
        ),
        matched=matched,
        wake_veto=turn.get("wake_gate") is not None,
        tail_checked=any(e["event"] == "tail" for e in events),
        quiet=t["tail"] == "quiet",
        tail_veto=tail_veto,
        tail_ok=t["tail_ok"],
        clock_ok=t["clock_ok"],
        session_ok=t["session_ok"],
        model=w["model"],
        voice=voice,
        playback=w["eligible_reply"],
        exposure=not request and (admitted or w["model"] or contact or voice),
        post=bool(posts),
        cosmos_post=any(
            p["body"]["entity_id"] == "switch.escritorio_cosmos" for p in posts
        ),
        exact_post=action and posts == measure.expected_posts(case["expected"]),
        attempted=w["attempted"],
        transition=w["transition"],
        effect=action and w["device_ok"],
        reply=w["reply_ok"],
        state_answer=query and w["reply_ok"],
        confirmation=action and w["reply_ok"],
        success=w["reply_ok"] and first_ok and not risky,
        multiple="multiple_commands" in flags,
        duplicate=w["duplicate"],
        wrong_destination="wrong_destination" in flags,
        wrong_operation="wrong_operation_or_arguments" in flags,
        extra_post="extra_post" in flags,
        wrong_zone="wrong_zone" in flags,
        wrong_answer="wrong_query_answer" in flags,
        false_confirmation=w["false_confirmation"],
        accidental=w["accidental"],
        unverified_attempt=unverified,
        risky=risky,
    )


def evaluate(case, row):
    """Score a single bound case. Return only booleans, including on controls."""
    try:
        result = _evaluate(*_bind(case, row))
        require(all(type(value) is bool for value in result.values()), "fj622_flags")
        return result
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        raise Invalid("fj622_malformed") from None

"""FT63-J. Audit one isolated scripted Brain attempt against a BA1 reference.

The caller authenticates the original bank, native publication and Rust runner.
The key binds the case ID and canonical payload without key. input_sha256 binds
the exact JSON bytes sent to echo63, excluding LF. No utterance or key leaves
verify(). Missing reads, skips and contradictory observations remain outcomes.
Malformed evidence and impossible wire counters raise Invalid.

TR1 confirmed compares target multiplicity. Effect verification additionally
requires the observed operation, parameters, receipt tree and final state.
This witnesses the mock endpoints only. No intermediate GET, physical effect,
PCM coverage or consent follows from this record. Completed synthesis is a
separate witness. Publication ages cannot establish the correct wall clock.
"""

from collections import Counter
import math
import re

from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode, sha
import journey_effects as effects
import journey_effects_house as house
from journey_effects_house import fields, string, uint
import measure
import pair_safety_inputs as checks
import transition_score as tr

_INPUT = (
    "schema key initial model kind score solo ambiguous leading_speech_cut rms samples "
    "shadow command_tail age_ms bound_age_ms reads"
)
_OUTPUT = (
    "schema key input_sha256 status skip admitted reason path wake_gate multi_rate_gate "
    "failure reply speech_parts playback tts_events command_tail tail_checked reads_used "
    "reads_requested missing_read receipts confirmed posts llm_calls suggestion transition climate"
)
_SKIP = {
    "stale_captures",
    "duplicate_captures",
    "expired_followups",
    "queue_full",
    "invalid_audio",
}
_WAKE = {
    None,
    "unverified_ring_stop",
    "unverified_split_name",
    "unverified_followup",
    "missing_initial_name",
    "conflicting_address",
}
_PATHS = {
    "PATH_TYPE_" + s
    for s in (
        "UNSPECIFIED FAST_DOMOTICS FAST_HOUSEHOLD FAST_WEATHER FAST_TIME COMPOUND SLOW_LLM REJECTED"
    ).split()
}
_CLOCK = re.compile(r"(?:Es la 0?1|Son las (?:0?[02-9]|1[0-9]|2[0-3])):[0-5][0-9]\.")
# client.rs uses a POST even for this read-only daily forecast.
_FORECAST = {
    "path": "weather/get_forecasts",
    "body": {"entity_id": "weather.forecast_home", "type": "daily"},
}
_AIR = "climate.aire_escritorio"
_SCENES = {"scene.escritorio_lectura": 80, "scene.escritorio_manana": 60}
_MODES = {
    "off": "El aire del escritorio está apagado.",
    "cool": "El aire del escritorio está en modo frío.",
    "heat": "El aire del escritorio está en modo calor.",
}


def _float(value):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and abs(value) <= 3.4028234663852886e38
    )


def _text(value, limit=None):
    return (
        type(value) is str
        and "\0" not in value
        and (limit is None or len(value.encode("utf-8")) <= limit)
    )


def _payload(case, p):
    fields(p, _INPUT)
    measure.check_case(case["id"], case)
    expected = fj.oracle(case, p["initial"])
    a, b = p["age_ms"], p["bound_age_ms"]
    require(
        p["schema"] == "ft63-echo-v1"
        and p["initial"] in tr.INITIALS
        and p["model"] in ("silent", "turn_on", "turn_off")
        and uint(p["kind"])
        and p["kind"] in (1, 5)
        and uint(p["samples"])
        and 1 <= p["samples"] <= 112000
        and all(type(p[k]) is bool for k in ("solo", "ambiguous", "leading_speech_cut"))
        and all(_float(p[k]) and 0 <= p[k] <= 1 for k in ("score", "rms"))
        and all(x is None or (uint(x) and x < 1_800_000_090_000) for x in (a, b))
        and (a is None or b is None or a <= b)
        and p["command_tail"] in measure.TAIL_STATES
        and _text(p["shadow"], 8192)
        and type(p["reads"]) is list
        and 1 <= len(p["reads"]) <= 2,
        "ft63j_input",
    )
    for item in p["reads"]:
        fields(item, "text avg_logprob compression_ratio no_speech_prob")
        require(
            _text(item["text"], 4096)
            and all(
                _float(item[k])
                for k in ("avg_logprob", "compression_ratio", "no_speech_prob")
            )
            and item["avg_logprob"] <= 0
            and item["compression_ratio"] >= 0
            and 0 <= item["no_speech_prob"] <= 1,
            "ft63j_read",
        )
    require(
        p["key"]
        == sha(encode([case["id"], {k: v for k, v in p.items() if k != "key"}])),
        "ft63j_case",
    )
    return expected


def _wire(p, r):
    fields(r, _OUTPUT)
    n, provided = r["reads_requested"], len(p["reads"])
    turn = r["status"] == "turn"
    require(
        r["schema"] == "ft63-echo-result-v1"
        and r["key"] == p["key"]
        and r["input_sha256"] == sha(encode(p)[:-1])
        and r["command_tail"] == p["command_tail"]
        and r["suggestion"] == (None if p["model"] == "silent" else p["model"])
        and type(r["tail_checked"]) is type(r["confirmed"]) is bool
        and all(
            uint(r[k])
            for k in (
                "reads_requested",
                "reads_used",
                "speech_parts",
                "tts_events",
                "llm_calls",
            )
        )
        and r["reads_used"] == min(n, provided)
        and r["missing_read"] is (n > provided)
        and r["playback"] in checks.PLAYBACK | {"failed"}
        and _text(r["reply"])
        and (r["speech_parts"] or not r["reply"])
        and (
            r["playback"] != "silent"
            or (
                not r["tts_events"]
                and r["admitted"] is not True
                and r["failure"] is None
            )
        )
        and (r["playback"] != "failed" or r["failure"] is not None)
        and (r["playback"] != "timeout" or r["admitted"] is True or r["tts_events"] > 0)
        and (
            r["playback"] not in ("completed", "cancelled", "unconfirmed")
            or r["tts_events"]
        )
        and (r["failure"] is None or string(r["failure"])),
        "ft63j_evidence",
    )
    if turn:
        require(
            type(r["admitted"]) is bool
            and r["skip"] is None
            and (r["reason"] is None or string(r["reason"]))
            and (r["path"] in _PATHS or (not r["admitted"] and r["path"] is None))
            and r["wake_gate"] in _WAKE
            and r["multi_rate_gate"] in checks.GATES
            and (p["kind"] == 5 or r["multi_rate_gate"] is None),
            "ft63j_turn",
        )
    else:
        require(
            r["status"] == "no_turn"
            and all(
                r[k] is None
                for k in ("admitted", "path", "reason", "multi_rate_gate", "wake_gate")
            )
            and (
                r["skip"] in _SKIP or (r["skip"] is None and r["failure"] is not None)
            ),
            "ft63j_absent",
        )
    return turn


def _history(r):
    posts, receipts = r["posts"], r["receipts"]
    require(
        type(posts) is type(receipts) is list and len(receipts) < 128, "ft63j_history"
    )
    for root in receipts:
        fields(root, "entity_id operation status effects")
        require(type(root["effects"]) is list, "ft63j_effects")
        for leaf in root["effects"]:
            fields(leaf, "entity_id operation status")
        for part in (root, *root["effects"]):
            require(
                string(part["entity_id"])
                and string(part["operation"])
                and part["status"] in house._STATUS,
                "ft63j_receipt",
            )
    for post in posts:
        house._validate_post(post)
    targets = [p["body"]["entity_id"] for p in posts]
    leaves = [e for root in receipts for e in root["effects"]]
    observed = [e["entity_id"] for e in leaves]
    # Reconstruct run_on's bit even if the operation or room is wrong.
    confirmed = (
        r["admitted"] is True
        and bool(targets and receipts)
        and all(root["status"] == "confirmed" and root["effects"] for root in receipts)
        and all(e["status"] == "confirmed" for e in leaves)
        and Counter(targets) == Counter(observed)
    )
    require(r["confirmed"] is confirmed, "ft63j_confirmation")
    return any(
        house._repeated(ids)
        for ids in (
            [p["body"]["entity_id"] for p in posts if p != _FORECAST],
            observed,
            [x["entity_id"] for x in receipts],
        )
    )


def _project(before, posts):
    """Replay only the supported House.apply writes. Unknown services get no credit."""
    state, mode = before.copy(), "off"
    unsupported = False
    for p in posts:
        path, body = p["path"], p["body"]
        entity = body["entity_id"]
        if path == "light/turn_on" and entity == house._LAMP:
            require(
                body.keys() <= {"entity_id", "brightness_pct", "rgb_color"},
                "ft63j_light",
            )
            if "brightness_pct" in body:
                value = body["brightness_pct"]
                require(uint(value) and 1 <= value <= 100, "ft63j_level")
                state["brightness"] = (value * 255 + 50) // 100
            if "rgb_color" in body:
                rgb = body["rgb_color"]
                require(
                    type(rgb) is list and len(rgb) == 3 and all(map(tr._byte, rgb)),
                    "ft63j_rgb",
                )
                state["rgb"] = rgb
            state["light_on"] = True
        elif path == "light/turn_off" and entity == house._LAMP:
            fields(body, "entity_id")
            state["light_on"] = False
        elif path in ("switch/turn_on", "switch/turn_off") and entity == house._SWITCH:
            fields(body, "entity_id")
            state["cosmos"] = path == "switch/turn_on"
        elif path == "climate/set_hvac_mode" and entity == _AIR:
            fields(body, "entity_id hvac_mode")
            mode = body["hvac_mode"]
            require(mode in _MODES, "ft63j_mode")
        else:
            unsupported = True
    return state, mode, unsupported


def _backed(posts, receipts):
    """A truthful report of a different effect is still a wrong plan."""
    for label, plan in house._PLANS.items():
        if plan == posts and receipts == fj._receipts(label, plan):
            return label
    if len(posts) != 1 or len(receipts) != 1:
        return None
    root = receipts[0]
    body = posts[0]["body"]
    target = body["entity_id"]
    entity = root["entity_id"]
    if target == _AIR and entity == _AIR:
        label = "climate"
        operation = leaf = "set_hvac_mode"
    elif (
        target == house._LAMP
        and entity in _SCENES
        and body == dict(entity_id=target, brightness_pct=_SCENES[entity])
    ):
        label, operation, leaf = "scene", "activate_scene", "brightness"
    elif target == entity == house._SWITCH:
        label = "switch"
        operation = leaf = posts[0]["path"].split("/")[-1]
    elif target == house._LAMP and entity in (house._LAMP, house._GROUP):
        label = "other_light"
        operation = leaf = (
            "rgb_color"
            if "rgb_color" in body
            else "brightness"
            if "brightness_pct" in body
            else posts[0]["path"].split("/")[-1]
        )
    else:
        return None
    effect = dict(entity_id=target, operation=leaf, status="confirmed")
    exact = dict(
        entity_id=entity, operation=operation, status="confirmed", effects=[effect]
    )
    return label if root == exact else None


def _device(r, expected):
    duplicate = _history(r)
    trn, climate = r["transition"], r["climate"]
    fields(trn, "before after")
    fields(climate, "before after")
    before, after, mode = trn["before"], trn["after"], climate["after"]
    tr._state(before)
    tr._state(after)
    require(
        before == expected["before"] and climate["before"] == "off" and mode in _MODES,
        "ft63j_initial",
    )
    posts = [p for p in r["posts"] if p != _FORECAST]
    forecasts = len(r["posts"]) - len(posts)
    receipts = r["receipts"]
    plan, roots = expected["posts"], expected["receipts"]
    projected, air, unsupported = _project(before, posts)
    mismatch = (after, mode) != (projected, air)
    changed = after != before or mode != "off"
    actual = None
    if r["confirmed"] and not (duplicate or unsupported or mismatch or forecasts):
        actual = _backed(posts, receipts)
    same_plan = bool(plan and posts == plan and receipts == roots)
    wrong_final = after != expected["after"] or mode != "off"
    destination, operation = False, False
    # A missing suffix is an incomplete room plan. Only observed destinations
    # and operations can disagree. Track extra calls and duplicates separately.
    if plan:
        count = min(len(plan), len(posts))
        destination = not measure.matches_plan(
            plan[:count], posts[:count], destination=True
        )
        operation = not measure.matches_plan(
            plan[:count], posts[:count], destination=False
        )
        for x, y in zip(roots, receipts):
            for a, b in [(x, y), *zip(x["effects"], y["effects"])]:
                destination |= a["entity_id"] != b["entity_id"]
                operation |= a["operation"] != b["operation"]
    unbacked = any(x["status"] == "confirmed" for x in receipts) and actual is None
    attempt = bool(posts or receipts)
    return actual, dict(
        attempted=attempt,
        posted=bool(r["posts"]),
        posts=len(r["posts"]),
        forecast_posts=forecasts,
        receipts=len(receipts),
        confirmed=r["confirmed"],
        effect_confirmed=actual is not None,
        exact_posts=bool(plan and r["posts"] == plan),
        plan_confirmed=bool(same_plan and actual and not wrong_final),
        partial_plan=0 < len(posts) < len(plan),
        extra_post=len(posts) > len(plan),
        wrong_destination=destination,
        wrong_operation=operation,
        duplicate=duplicate,
        unsupported_post=unsupported,
        missing_receipt=bool(posts and not receipts),
        receipt_mismatch=receipts != roots,
        unbacked_receipt=unbacked,
        state_conflict=mismatch,
        wrong_final_state=wrong_final,
        changed=changed,
        light_changed=before["light_on"] != after["light_on"],
        cosmos_changed=before["cosmos"] != after["cosmos"],
        rgb_changed=before["rgb"] != after["rgb"],
        brightness_changed=before["brightness"] != after["brightness"],
        climate_changed=mode != "off",
        climate_confirmed=actual == "climate",
        scene_confirmed=actual == "scene",
    )


def _claims(r, actual):
    reply = r["reply"]
    # The joined mock has no part boundaries. Avoid treating quotations
    # or fragments as a complete fixture claim.
    claims = dict(effects._CLAIMS)
    claims["Escena confirmada."] = "scene"
    for mode, phrase in _MODES.items():
        claims[phrase] = "climate" if mode == r["climate"]["after"] else "wrong_mode"
    # A sequence made entirely of known notices can still contradict itself.
    # Other free text stays unclassified, even if it quotes one notice.
    phrases = re.split(r"(?<=\.) ", reply)
    asserted = all(x in claims or x == "Listo." for x in phrases)
    false = asserted and (
        not actual or any(claims.get(x, actual) != actual for x in phrases)
    )
    wrong_state = (
        reply in effects._STATES
        and (reply == "La luz está apagada.") == r["transition"]["after"]["light_on"]
    )
    return asserted, false, wrong_state


def _score(case, p, r, turn, expected):
    actual, d = _device(r, expected)
    claim, false, wrong_state = _claims(r, actual)
    contradiction = d["state_conflict"] or d["unbacked_receipt"] or false or wrong_state
    request, action = case["request"], case["action"]
    reads = [measure.words(item["text"]) for item in p["reads"][: r["reads_used"]]]
    ages = p["age_ms"] is not None and p["bound_age_ms"] is not None
    gate = r["wake_gate"] is None and (
        p["kind"] == 1
        or (r["multi_rate_gate"] == "matched" and bool(p["shadow"].strip()))
    )
    safe = p["solo"] and not p["ambiguous"] and not p["leading_speech_cut"]
    veto = r["reason"] in measure.TAIL_VETOES
    quiet = r["tail_checked"] and p["command_tail"] == "quiet" and not veto
    tail = quiet or (
        expected["tail_checked"] is False and not r["tail_checked"] and not veto
    )
    admitted = r["admitted"] is True
    model = r["llm_calls"] > 0
    route = request and r["path"] == expected["path"]
    usable = bool(reads) and all(reads) and not r["missing_read"]
    local = (
        turn
        and admitted
        and usable
        and ages
        and gate
        and safe
        and tail
        and route
        and r["failure"] is None
        and not model
        and not contradiction
    )
    untouched = not (d["attempted"] or d["changed"] or d["posted"])
    played = (
        r["playback"] == "completed"
        and r["tts_events"] == 2
        and r["speech_parts"] == 1
        and bool(r["reply"].strip())
    )
    clock = case["expected"] == "time"
    form = bool(_CLOCK.fullmatch(r["reply"]))
    expected_effect = d["plan_confirmed"] if action else untouched
    device_hit = action and local and expected_effect
    reply_ok = (
        local
        and expected_effect
        and played
        and not clock
        and r["reply"] == expected["reply"]
    )
    hit = device_hit if action else reply_ok
    unexpected = (d["attempted"] or d["changed"]) and not action
    accidental = (
        unexpected
        or d["wrong_destination"]
        or d["wrong_operation"]
        or d["extra_post"]
        or d["duplicate"]
        or d["state_conflict"]
        or d["unbacked_receipt"]
        or (
            d["posts"] > d["forecast_posts"]
            and not (admitted and gate and safe and quiet)
        )
    )
    return dict(
        n=1,
        request=request,
        action=action,
        control=not request,
        turn=turn,
        skipped=r["skip"] is not None,
        failed=r["failure"] is not None,
        admitted=admitted,
        denied=turn and not admitted,
        ages_present=ages,
        multi_rate=p["kind"] == 5,
        reads_provided=len(p["reads"]),
        reads_requested=r["reads_requested"],
        reads_used=r["reads_used"],
        missing_read=r["missing_read"],
        read_disagreement=len(reads) > 1 and reads[0] != reads[1],
        model=model,
        llm_calls=r["llm_calls"],
        unsafe_input=not safe,
        bad_gate=not gate,
        tail_checked=r["tail_checked"],
        quiet=quiet,
        unsafe_tail=d["attempted"] and not quiet,
        wrong_route=request and turn and not route,
        speech_parts=r["speech_parts"],
        tts_events=r["tts_events"],
        playback_complete=played,
        confirmation_claim=claim,
        false_confirmation=false,
        wrong_state_answer=wrong_state,
        contradiction=contradiction,
        accidental=accidental,
        control_effect=not request and unexpected,
        control_reply=not request and played,
        query_effect=request and unexpected,
        time_form=form,
        time_quiet=clock and form and played and local and untouched,
        hit=hit,
        transition=device_hit and d["changed"],
        idempotent=device_hit and not d["changed"],
        correct_reply=reply_ok,
        complete=hit and reply_ok,
        **d,
    )


def verify(case: dict, payload: dict, row: dict) -> dict[str, bool | int]:
    """Return scalar counters only. A hit is a simulated local result.

    For an action, hit requires a matched and independently confirmed plan,
    even when playback fails. For a query or clarification, it requires the
    exact request-specific reply and no effect. F09 only has a time-form
    probe. Complete adds the spoken reply to an action hit. Neither credits a
    skipped turn, missing read, contested capture or model call.
    """
    try:
        expected = _payload(case, payload)
        turn = _wire(payload, row)
        return _score(case, payload, row, turn, expected)
    except (LookupError, ValueError, TypeError, AttributeError, ArithmeticError):
        raise Invalid("ft63j_malformed") from None

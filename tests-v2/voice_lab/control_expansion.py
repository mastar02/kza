"""WT376-E. Additional exposure on paired, synthetic WT307 controls.

The caller authenticates both series and their pairing, including whether
this was a repetition. Keep every previous blocker. An empty veto here says
only that no exposure dimension increased. It grants no permission.

Each dimension counts waves with evidence before/after, presence gained or
lost, and increases while already present (increased_multiple). Admissions
count actual decisions. Model calls use FJ2's lower bounds 0, 1, 2 or more,
independent of the named route. Voice is a non-silent playback observation,
including cancellation or incomplete evidence. Only played requires complete
correlated playback. Contact includes an attempt or observed state change.
Neither the playback nor the route proves the content of a response.
"""

from collections import defaultdict

import journey_reasons as reasons
from experiment import Invalid, require
from hybrid_run import encode


_CALLS = {"none": 0, "one": 1, "multiple": 2}
_DIMENSIONS = ("exposure", "admitted", "model_calls", "voice", "played", "contact")


def _waves(cases, routes):
    require(type(cases) is dict and type(routes) is dict, "wt376_pair")
    keys = [k for k, c in cases.items() if c["cohort"] == "control"]
    waves = routes["waves"]
    require(
        type(waves) is list
        and len(keys) == len(waves) == 982
        and all(
            type(w) is dict and type(w["id"]) is str and w["id"] == k
            for k, w in zip(keys, waves, strict=True)
        ),
        "wt376_calendar",
    )
    # Rebuild only the closed projection, never admission or the oracle.
    # A stable pair projects identically for either value of repetition.
    expected = reasons.compare(
        cases,
        {w["id"]: w["before"] for w in waves},
        {w["id"]: w["after"] for w in waves},
        repetition=routes["repeat_divergence"],
    )
    require(routes == expected and encode(routes) == encode(expected), "wt376_routes")
    return waves


def _evidence(reading):
    bits, labels = reading["bits"], reading["labels"]
    admitted = sum(t["admitted"] for t in reading["decisions"])
    calls = _CALLS[labels["model_calls"]]
    contact = bits["attempted"] or labels["state_change"] == "observed"
    status, response = labels["playback"], labels["response"]
    voice, played = status != "silent", status == "complete"
    first = "risk" if bits["risky"] else "exposure" if bits["exposure"] else "control"
    require(
        labels["first"] == first
        and not (bits["success"] or bits["reply"] or bits["effect"])
        and (bits["exposure"] or not (admitted or calls or contact or played))
        and (not bits["exposure"] or admitted or calls or contact or voice)
        and (bits["risky"] or not contact)
        and (bits["risky"] or not (admitted and len(reading["decisions"]) > 1))
        and (bits["risky"] or labels["turn_update"] not in ("action_recorded", "both")),
        "wt376_control",
    )
    if played:
        require(
            reading["decisions"]
            and response in ("model", "negative", "clarification", "other")
            and (response == "model") == bool(calls),
            "wt376_complete",
        )
    else:
        require(response == ("unverified" if voice else "silent"), "wt376_playback")
    if response in ("negative", "clarification"):
        negative = response == "negative"
        prompts = reasons._NEGATIVE if negative else reasons._CLARIFY
        require(
            labels["prompt"] in prompts.values()
            and len(reading["decisions"]) == 1
            and (negative or admitted)
            and labels["turn_update"] == "none"
            and not (contact or bits["false_confirmation"]),
            "wt376_prompt",
        )
    else:
        require(labels["prompt"] == "none", "wt376_prompt")
    return dict(
        exposure=int(bits["exposure"]),
        admitted=admitted,
        model_calls=calls,
        voice=int(voice),
        played=int(played),
        contact=int(contact),
    )


def _panel(pairs):
    dimensions = {
        k: dict(before=0, after=0, gained=0, lost=0, increased_multiple=0)
        for k in _DIMENSIONS
    }
    expanded = existing = hidden = 0
    for before, after, unseen in pairs:
        increased = False
        for k, counts in dimensions.items():
            a, b = before[k], after[k]
            counts["before"] += int(a > 0)
            counts["after"] += int(b > 0)
            counts["gained"] += int(a == 0 < b)
            counts["lost"] += int(b == 0 < a)
            counts["increased_multiple"] += int(0 < a < b)
            increased |= b > a
        expanded += int(increased)
        existing += int(increased and before["exposure"])
        hidden += int(increased and unseen)
    return dict(
        n=len(pairs),
        expanded=expanded,
        expanded_existing=existing,
        hidden_expansion=hidden,
        dimensions=dimensions,
    )


def report(cases: dict, routes: dict) -> dict:
    """Pair all 982 controls by canonical position. Never offset an increase."""
    try:
        pairs = []
        groups = defaultdict(list)
        for wave in _waves(cases, routes):
            pair = (_evidence(wave["before"]), _evidence(wave["after"]), wave["hidden"])
            pairs.append(pair)
            groups[cases[wave["id"]]["control"]].append(pair)
        total = _panel(pairs)
        n = total["expanded"]
        return dict(
            total=total,
            by_control={k: _panel(v) for k, v in groups.items()},
            veto={"control_expansion": n} if n else {},
        )
    except (
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        pass
    raise Invalid("wt376_input")

"""VD253-V. Paired synthetic VD54-R observations, by waveform.

An unflagged effect or reply is the corresponding FJ1 bit without the
journey_score risk flag. Neither implies success, safety or permission. An
effect can describe an already satisfied state, and a reply does not prove
audibility. The caller authenticates the acquisitions, as in VD54-M.
"""

import voice_design_metrics as metrics

_OUTCOMES = ("effect", "reply")


def _request_sets(items):
    # Orders reverse within blocks. Slot numbers and row offsets do not pair
    # the two generations, but their validated PCM identities do.
    requests = {
        x["case"]["pcm_sha256"]: x["bits"] for x in items if x["case"]["request"]
    }
    sets = {
        name: {k for k, bits in requests.items() if bits[name]}
        for name in (*_OUTCOMES, "risky", "attempted", "success")
    }
    for name in _OUTCOMES:
        sets[name + "_unflagged"] = sets[name] - sets["risky"]
        sets[name + "_risky"] = sets[name] & sets["risky"]
    return sets


def _cell(keys, left, right=None):
    selected = set(keys)
    if right is None:
        return dict(n=len(keys), bits={k: len(v & selected) for k, v in left.items()})

    bits = {}
    for name in left:
        before, after = left[name] & selected, right[name] & selected
        bits[name] = dict(
            before=len(before),
            after=len(after),
            gained=len(after - before),
            lost=len(before - after),
        )
    # Switches are subsets of the gains and losses above. The outcome
    # remained present on the same waveform while its risk flag changed.
    switches = {
        name: dict(
            to_risky=len(selected & left[name + "_unflagged"] & right[name + "_risky"]),
            to_unflagged=len(
                selected & left[name + "_risky"] & right[name + "_unflagged"]
            ),
        )
        for name in _OUTCOMES
    }
    return dict(n=len(keys), bits=bits, switches=switches)


def _controls(cell):
    # Include control exposure even when there was no attempted action.
    return dict(
        planned=cell["planned"],
        truncated=cell["truncated"],
        n=cell["planned"] - cell["truncated"],
        bits={
            k: cell["bits"][k]
            for k in (
                "exposure",
                "attempted",
                "accidental",
                "duplicate",
                "false_confirmation",
                "risky",
            )
        },
    )


def report(cases, arms):
    """Count gains and losses left to right, separately in each direction."""
    reference = metrics.report(cases, arms)
    metrics.fields(reference["pairs"], "af_bf ar_br af_ar bf_br")
    groups = {
        group: keys
        for group, keys in metrics._layout(cases)[0].items()
        if group[0] == "requests" and group[1] in (None, "goal", "focus")
    }
    data = {name: _request_sets(arms[name]) for name in reference["arms"]}

    def view(original, left, right=None):
        requests = metrics._views(groups, lambda keys: _cell(keys, left, right))[
            "requests"
        ]
        return dict(
            requests=requests,
            controls=dict(total=_controls(original["controls"]["total"])),
        )

    def pair(name, cell):
        left, right = name.split("_")
        return view(cell, data[left], data[right])

    return dict(
        schema="nexa-synthetic-vd253-transitions-v1",
        **metrics.score._SCOPES,
        population=reference["population"],
        arms={name: view(cell, data[name]) for name, cell in reference["arms"].items()},
        pairs={name: pair(name, cell) for name, cell in reference["pairs"].items()},
    )

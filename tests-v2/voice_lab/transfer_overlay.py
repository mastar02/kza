"""FT58-X. Compare events on the same synthetic recording, without replaying effects.

A delivery or correct first action in FJ2 is an observed event in the
simulated .52 service. Nothing in this cross-tab is a replacement decision.
In particular a first speech interval may be unrelated to the delivered
utterance. Separate geometric overlap, actual commands and raw crossings.
A quiet tail is evidence measured after the candidate's own close. It cannot
be borrowed from the delivery or from the other profile.
"""

from itertools import combinations

from experiment import Invalid, require
from hybrid_run import encode, sha
import transfer_projection as pro
import transfer_timing as timebase
import transfer_veto as veto
from voice_design_capture import BAD


def _sets(rows, baseline):
    def select(fn):
        return {i for i, c in enumerate(rows) if fn(c)}

    def bits(c):
        return baseline[c["id"]]["bits"]

    requested = select(lambda c: c["request"])
    controls = set(range(len(rows))) - requested
    reference = select(lambda c: c["cohort"] == "reference")
    success = select(lambda c: bits(c)["success"])
    published = select(lambda c: bits(c)["command"])
    detected = select(lambda c: bits(c)["detected"])
    require(success <= requested & published and published <= detected, "ft58x_first")
    return dict(
        request=requested,
        reference=reference,
        variant=requested - reference,
        correct_first=success,
        missed=requested - detected,
        heard_not_resolved=(requested & published) - success,
        off_literal=select(lambda c: c["goal"] == "f02") & reference,
        desk_off_literal=select(lambda c: c["goal"] == "f04") & reference,
        control=controls,
        addressed=controls & select(lambda c: c["named"]),
        prefix=select(pro.risk_prefix),
        withdrawal=select(lambda c: c["control"] == "withdrawal"),
        **{
            f"goal/{k}": select(lambda c: c["goal"] == k)
            for k in sorted({c["goal"] for c in rows if c["request"]})
        },
        **{
            f"split/{s}/request": requested & select(lambda c: c["split"] == s)
            for s in sorted({c["split"] for c in rows})
        },
    )


def _span(case, parts, event, tail, delivery):
    closed = event is not None and event.closed_at is not None
    require(
        (event is not None) == bool(parts) and (tail is not None) == closed,
        "ft58x_binding",
    )
    if parts:
        require(parts[0]["closed"] is closed, "ft58x_closed")
    if not closed:
        return {}
    begin, end = parts[0]["start"], parts[0]["end"]
    require(
        type(tail.closed_at) is type(event.closed_at) is int
        and tail.closed_at == event.closed_at
        and type(begin) is type(end) is int
        and 0 <= begin < end <= event.closed_at * timebase.F,
        "ft58x_close",
    )
    matched = False
    if delivery is not None:
        left, right = delivery["begin"], delivery["end"]
        require(type(left) is type(right) is int and 0 <= left < right, "ft58x_span")
        # Intersection divided by union, both measured on the shared wave clock.
        shared = max(0, min(end, right) - max(begin, left))
        union = (end - begin) + (right - left) - shared
        matched = 2 * shared >= union
    verdict = tail.original
    quiet = verdict.state == "quiet"
    if quiet:
        require(
            verdict.frames == veto.TAIL and tail.available == veto.TAIL, "ft58x_wait"
        )
    return dict(
        matched=matched,
        identical=matched and parts[0]["key"] == delivery["key"],
        covers=begin <= case["onset"] and end >= case["end"],
        regular=event.pulse_at() is not None,
        extra=pro._mask(event) == "probe_extra",
        quiet=quiet,
        continued=verdict.state == "continued",
        stronger_veto=quiet and tail.combined.state == "continued",
        wait=(event.closed_at + verdict.frames) * timebase.F - case["end"],
    )


def _summary(rows, selected, vector, spans):
    def ids(test):
        return {i for i in selected if test(vector[i], spans[i])}

    possible = ids(lambda v, s: v.get("exposed_qualified"))
    change = ids(lambda v, s: v.get("light_change"))
    residual = change - possible
    any_proposal = ids(lambda v, s: v.get("closed_named_proposed"))

    def table(indices):
        def flag(field):
            return {i for i in indices if spans[i][field]}

        original = flag("quiet")
        return dict(
            n=len(indices),
            overlap=len(flag("matched")),
            same_pcm=len(flag("identical")),
            full_reference=len(flag("covers")),
            continued=len(flag("continued")),
            quiet=len(original),
            unknown=len(indices - original - flag("continued")),
            additional_veto=len(flag("stronger_veto")),
            ordinary_quiet=len(flag("regular") & original),
            probe_only_quiet=len(flag("extra") & original),
            ordinary_overlap_quiet=len(flag("regular") & original & flag("matched")),
        )

    return dict(
        scheduled=len(selected),
        read_all=len(ids(lambda v, s: v.get("delivered"))),
        proposed=len(any_proposal),
        qualified=table(possible),
        change=table(change),
        uncredited_change=table(residual),
        byte_same_change=len(
            ids(lambda v, s: v.get("byte_light_change") and s["quiet"])
        ),
        qualified_tail_after_end_ms=timebase._ms(
            [spans[i]["wait"] for i in possible if spans[i]["quiet"]]
        ),
    )


def report(root, cases, views, frames, readings, outcomes, ledger, baseline):
    """Consume already verified sources only. Never select by the reference."""
    try:
        require(
            list(ledger) == list(baseline) == list(cases)
            and all(k == c["id"] for k, c in cases.items()),
            "ft58x_cases",
        )
        rows = list(cases.values())
        require(
            all(
                baseline[k]["bits"]["command"] is (ledger[k] is not None) for k in cases
            ),
            "ft58x_delivery",
        )
        cuts = _sets(rows, baseline)
        evidence = timebase.align(cases, views, frames)
        tails = veto.align(root, cases, views, frames)
        obs = pro._views(rows, views, readings, outcomes)
        groups = [(k,) for k in sorted(obs["short"])] + list(
            combinations(sorted(readings), 2)
        )
        arms = {"+".join(group): {"forward": {}, "reverse": {}} for group in groups}
        for profile in timebase.PRESETS:
            spans = [
                _span(*args)
                for args in zip(
                    rows,
                    views[profile],
                    evidence[profile],
                    tails[profile],
                    ledger.values(),
                    strict=True,
                )
            ]
            for group in groups:
                arm = arms["+".join(group)]
                for j, side in enumerate(("forward", "reverse")):
                    streams = [obs[profile][k][j] for k in group]
                    vector = [
                        pro._observe(c, e, votes)
                        for c, e, *votes in zip(
                            rows, evidence[profile], *streams, strict=True
                        )
                    ]
                    arm[side][profile] = {
                        k: _summary(rows, ids, vector, spans) for k, ids in cuts.items()
                    }
                if all(readings[k][0] == readings[k][1] for k in group):
                    require(arm["forward"] == arm["reverse"], "ft58x_repeat")
        return dict(
            schema="nexa-synthetic-ft58x-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            unit="one_wave",
            minimum_intersection_over_union=0.5,
            timing=sha(encode(evidence)),
            tails=sha(encode(tails)),
            ledger=sha(encode(ledger)),
            baseline=sha(encode(baseline)),
            outcomes=sha(encode(outcomes)),
            cohorts={k: pro._support(rows, v) for k, v in cuts.items()},
            arms=arms,
        )
    except (OSError, *BAD):
        raise Invalid("ft58x_invalid") from None

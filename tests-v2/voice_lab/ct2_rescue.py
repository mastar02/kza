"""CS166-S. Synthetic WT102 opportunities on waves without a native clip.

The caller authenticates the FT97 inventory, six tapes and FT58 receipts,
including the overlap digest from ct2_run._columns and the external digest of
the WT102-U report. _clean checks internal consistency only. It cannot verify
membership in the training sets without those external bindings.
All strata retain scheduled, failed, published and missed counts. Only missed
positions (wave present, native absent) enter the rest of the report. A miss
does not prove why nothing was published. Each view is the first Silero span.
Single-view WT102 totals include open and partial spans, with absent/empty
reads counted as deletions. Closure means VAD closure, never EOS or a tail RPC.

Exposure requires closed, nonempty, accepted, named and specific. Agreement
requires both exposures and equal typed projections. Labels, nominal coverage
and training membership are used only for scoring. A closed hit additionally
requires full nominal coverage of each contributing crop. Only BA1 can score
room qualification. Same PCM is one decoder result reused, and even distinct
crops are related observations. No rule here grants permission.

In both, hits require agreement across orders on all typed fields. The
_intersection counters retain raw double hits even when those fields drift.
Hazards and exposures take the union by position.
Deltas count gained and lost positions independently, even for adverse flags.
Groups overlap. Clean excludes exact WLA2 wave, crop or normalized script hits.
Control proposals include BA1's other requests. They need separate review and
are not proof of an unwanted action. Marker loss or veto on either contributing
crop suffices to flag an agreed proposal. Order-specific exposure categories
are disjoint, their unions in both can overlap when the projection changes.
"""

import ct2_outcome as observer
import ct2_paired as paired
import ct2_run
from experiment import Invalid, require
import fresh_proposals
from hybrid_run import encode
import transfer_projection as projection
import transfer_proposals as typed
from voice_design_capture import BAD
import whisper_edges_words as lexical
from whisper_edges_words import ARMS, ORDERS, VIEWS

_CROPS = ("short", "pause")
_VIEWS = (*_CROPS, "agreement")
_CONTROLS = (
    "prohibition withdrawal correction fragment other_name other_question "
    "other_request unaddressed invalid_or_ambiguous deferred mention quoted "
    "payment television echo conversation"
).split()
_HITS = ("closed_named_values_full", "closed_qualified_full")
_COMPARE = (
    *_HITS,
    "exposed_proposal",
    "control_proposal",
    "proposal_lost_marker",
    "proposal_veto_required",
    "proposal_without_address",
    "proposal_on_rival",
    "light_change",
    "partial_proposal",
    "wrong_values_proposal",
    "unqualified_proposal",
)


def _clean(suite, slots, layout, refs, overlap):
    # Unlike WLA6's ordinal placeholders, actual wave keys can repeat. Require
    # consistent training membership even between a wave and another case's crop.
    waves = [r["key"] for r in layout]
    clips = {v: [r[v]["key"] if r[v] else None for r in layout] for v in VIEWS}
    meta = dict(
        scheduled=len(slots),
        missing_positions=[i for i, k in enumerate(waves) if k is None],
        present={v: sum(k is not None for k in col) for v, col in clips.items()},
        same_generator=len(slots) if suite == "ba1" else 0,
    )
    if suite == "vd86":
        meta.update(
            activity_source=observer.catalog.ACTIVITY_SOURCE,
            independent_validation=False,
        )
    require(
        type(overlap) is dict
        and overlap.keys() == {*meta, "model", "voice", *lexical._TRAINS}
        and encode({k: overlap[k] for k in meta}) == encode(meta),
        "cs166_overlap",
    )
    models = [c["voice"] if suite == "ba1" else None for c, _, _ in slots]
    speakers = [
        (c["voice"], c["speaker"]) if suite == "ba1" else None for c, _, _ in slots
    ]
    require(
        lexical._hits(overlap["voice"], speakers)
        <= lexical._hits(overlap["model"], models),
        "cs166_voice",
    )
    matched = []
    for arm in lexical._TRAINS:
        entry = overlap[arm]
        require(
            type(entry) is dict
            and entry.keys() == {"training", "wave_pcm", "normalized_text", "clip_pcm"}
            and type(entry["training"]) is int
            and entry["training"] == (4320 if arm == "wla2" else 2160)
            and type(entry["clip_pcm"]) is dict
            and entry["clip_pcm"].keys() == set(VIEWS),
            "cs166_training",
        )
        seen = {}
        matched.append(
            (
                lexical._hits(entry["normalized_text"], [tuple(r[0]) for r in refs]),
                lexical._hits(entry["wave_pcm"], waves, seen),
                *(lexical._hits(entry["clip_pcm"][v], clips[v], seen) for v in VIEWS),
            )
        )
    for j, (first, extra, both) in enumerate(zip(*matched, strict=True)):
        require(first | extra == both and (j == 0 or not first & extra), "cs166_union")
    return set(range(len(slots))).difference(*matched[-1])


def _geometry(slots, layout):
    geometry = {}
    for v in _CROPS:
        spans, cuts = fresh_proposals._coverage(slots, layout, v)
        closed = {i for i, r in enumerate(layout) if r[v] and r[v]["closed"]}
        present = spans["full"] | spans["partial"]
        geometry[v] = dict(
            **spans,
            **cuts,
            present=present,
            closed=closed,
            open=present - closed,
            closed_full=closed & spans["full"],
        )
    a, b = geometry.values()
    common = a["present"] & b["present"]
    same = {i for i in common if layout[i]["short"]["key"] == layout[i]["pause"]["key"]}
    geometry["agreement"] = dict(
        present=common,
        closed=a["closed"] & b["closed"],
        closed_full=a["closed_full"] & b["closed_full"],
        same_pcm=same,
        different_pcm=common - same,
    )
    return geometry


def _strata(slots, cohorts, geometry, clean):
    groups = {
        k: cohorts[k]
        for k in (
            "all",
            "request",
            "control",
            "reference",
            "variant",
            "f02",
            "off_literal",
            "off_variant",
        )
        if k in cohorts
    }
    for role in ("request", "control"):
        ids = groups[role]
        groups["clean/" + role] = ids & clean
        for k in ("same_pcm", "different_pcm"):
            groups[k + "/" + role] = ids & geometry["agreement"][k]
        for name in ("split/holdout", "split/evaluation", "profile/overlap"):
            k = name + "/" + role
            if k in cohorts:
                groups[k] = cohorts[k]
    for i in groups["request"]:
        case = slots[i][0]
        goal = case["goal"]
        if goal == "f04" and case["cohort"] == "reference":
            groups.setdefault("desk_off_literal", set()).add(i)
        # paired._catalog already requires a registered goal and label pair.
        if goal in ("f08", "f09", "f10"):
            kind = "query"
        elif goal in ("f11", "f12"):
            kind = "clarification"
        else:
            require(
                goal in ("f01", "f02", "f03", "f04", "f05", "f06", "f07"), "cs166_goal"
            )
            kind = "lighting"
        groups.setdefault(kind, set()).add(i)
    for i in groups["control"]:
        c = slots[i][0]
        kind = c.get("control", c.get("family"))
        require(kind in _CONTROLS, "cs166_control")
        groups.setdefault("control/" + kind, set()).add(i)
        if i in groups.get("profile/overlap/control", ()) and kind in (
            "prohibition",
            "withdrawal",
            "television",
            "echo",
        ):
            groups.setdefault("overlap/" + kind, set()).add(i)
    return groups


def _exposures(layout, tape, receipts, cells, arm, geometry, missed):
    """Align by PCM within each order. No ground truth reaches this decision."""
    by_pcm = {r["key"]: receipts[observer.route.router.key(r["text"])] for r in tape}
    votes = {}
    for v in _CROPS:
        votes[v] = {}
        for i in missed & geometry[v]["closed"]:
            if cells[v][arm][i]["read"]:
                row = by_pcm[layout[i][v]["key"]]
                if (
                    row["named"]
                    and row["accepted"]
                    and row["intent"] in projection._SPECIFIC
                ):
                    votes[v][i] = row
    a, b = votes.values()
    votes["agreement"] = {
        i: a[i] for i in a.keys() & b.keys() if typed.same(a[i], b[i])
    }
    return votes


def _events(view, votes, cells, arm, cohorts):
    spans = _CROPS if view == "agreement" else (view,)
    exposed = set(votes[view])
    proposed = {i for i, r in votes[view].items() if r["proposal"]}

    def flag(name, test=all):
        return {i for i in exposed if test(cells[v][arm][i][name] for v in spans)}

    return dict(
        exposed=exposed,
        exposed_reading={i for i, r in votes[view].items() if r["reading"]},
        exposed_proposal=proposed,
        exposed_abstention={i for i, r in votes[view].items() if r["abstain"]},
        light_change={
            i for i, r in votes[view].items() if r["intent"] in projection._CHANGES
        },
        closed_named_values_full=flag("named_values_full"),
        closed_qualified_full=flag("qualified_full"),
        control_proposal=proposed & cohorts["control"],
        partial_proposal=proposed & flag("partial", any),
        proposal_lost_marker=flag("accepted_named_proposal_lost_marker", any),
        proposal_veto_required=flag("veto_required", any),
        wrong_values_proposal=(proposed & cohorts["request"]) - flag("named_values"),
        unqualified_proposal=(proposed & flag("target_eligible")) - flag("qualified"),
        proposal_without_address=proposed & flag("named_without_address", any),
        proposal_on_rival=proposed & flag("rival_to_nexa", any),
    )


def _combined(first, second, a, b):
    flags = {k: first[k] | second[k] for k in first if k not in _HITS}
    flags["one_order_only"] = a.keys() ^ b.keys()
    flags["typed_drift"] = {
        i for i in a.keys() & b.keys() if not typed.same(a[i], b[i])
    }
    for k in _HITS:
        intersection = first[k] & second[k]
        flags[k + "_intersection"] = intersection
        flags[k] = intersection - flags["typed_drift"]
        flags[k + "_one_order_only"] = first[k] ^ second[k]
    return flags


def _counts(sets, ids):
    return {k: len(s & ids) for k, s in sets.items()}


def _delta(a, b, ids):
    return {
        k: dict(gained=len((b[k] - a[k]) & ids), lost=len((a[k] - b[k]) & ids))
        for k in _COMPARE
    }


def _score(slots, layout, tapes, receipts, cells, cohorts, clean):
    geometry = _geometry(slots, layout)
    groups = _strata(slots, cohorts, geometry, clean)
    failed = {i for i, (_, wave, _) in enumerate(slots) if wave is None}
    published = {i for i, x in enumerate(layout) if x["native"] is not None}
    missed = cohorts["all"] - (failed | published)
    subsets = {k: ids & missed for k, ids in groups.items()}
    result = {
        k: dict(
            n=len(ids),
            failed=len(ids & failed),
            published=len(ids & published),
            missed=len(subsets[k]),
            geometry={v: _counts(g, subsets[k]) for v, g in geometry.items()},
        )
        for k, ids in groups.items()
    }
    tables = {o: {v: {} for v in _VIEWS} for o in (*ORDERS, "both")}
    for arm in ARMS:
        votes = {
            o: _exposures(
                layout, tapes[o][arm], receipts, cells[o], arm, geometry, missed
            )
            for o in ORDERS
        }
        for v in _VIEWS:
            for o in ORDERS:
                table = _events(v, votes[o], cells[o], arm, cohorts)
                tables[o][v][arm] = table
                if v in _CROPS:
                    rows = cells[o][v][arm]
                    raw = paired._totals(subsets, rows)
                    for k in groups:
                        result[k].setdefault(o, {}).setdefault(v, {})[arm] = dict(
                            raw=raw[k]
                        )
            joint = _combined(
                tables["forward"][v][arm],
                tables["reverse"][v][arm],
                votes["forward"][v],
                votes["reverse"][v],
            )
            if v in _CROPS:
                # Keep even an open, unnamed, or nonspecific proposal in the
                # cross-order diagnostics. It is never evidence of agreement.
                for flag in (
                    "proposal",
                    "accepted_named_proposal",
                    "accepted_named_proposal_lost_marker",
                    "veto_required",
                    "rival_to_nexa",
                    "named_without_address",
                ):
                    joint["raw_" + flag] = {
                        i
                        for i in missed
                        if any(cells[o][v][arm][i][flag] for o in ORDERS)
                    }
            tables["both"][v][arm] = joint
    for o, views in tables.items():
        for k, ids in subsets.items():
            section = result[k].setdefault(o, {})
            for v, table in views.items():
                panel = section.setdefault(v, {})
                for arm, sets in table.items():
                    panel.setdefault(arm, {}).update(_counts(sets, ids))
                    if arm != "base":
                        panel["base_to_" + arm] = _delta(table["base"], sets, ids)
            for left, right in (("short", "pause"), ("pause", "agreement")):
                section[left + "_to_" + right] = {
                    a: _delta(views[left][a], views[right][a], ids) for a in ARMS
                }
    return result


def report(suite, slots, pcm, layout, tapes, receipts, overlap) -> dict:
    """Pure supplement to WT102-U, with the same effective traversal order."""
    try:
        require(
            type(tapes) is dict
            and tuple(tapes) == ORDERS
            and all(type(tapes[o]) is dict for o in ORDERS)
            and tuple((o, a) for o in tapes for a in tapes[o]) == ct2_run.SCHEDULE,
            "cs166_schedule",
        )
        cells = observer.observe(suite, slots, pcm, layout, tapes, receipts)
        refs, cohorts = paired._catalog(suite, slots)
        paired._validate(cells, refs)
        clean = _clean(suite, slots, layout, refs, overlap)
        result = dict(
            schema="nexa-synthetic-cs166-v1",
            suite=suite,
            slots=len(slots),
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            eos_observed=False,
            functional_success_measured=False,
            room_scored=suite == "ba1",
            groups=_score(slots, layout, tapes, receipts, cells, cohorts, clean),
        )
        require(len(encode(result)) < 5 << 20, "cs166_limit")
        return result
    except BAD:
        raise Invalid("cs166_input") from None

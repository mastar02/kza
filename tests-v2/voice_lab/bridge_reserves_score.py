"""BA9-R. Conservative screening and paired counts for verified TR1 rows."""

from collections import Counter
from typing import NamedTuple

import aux_states_pairs as contact
import bridge_continuous as alignment
import bridge_courtesy as ba7
import bridge_proof as proof
import name_cover as acoustic
from ablate_transcript import semantic
from experiment import require
from rebind_reads import same

ROUTE = (
    "path",
    "reason",
    "admitted",
    "multi_rate_gate",
    "reads_used",
    "llm_calls",
    "failure",
)
TRACK = (
    "published",
    "first_full",
    "multiple_publications",
    "first_hit",
    "first_full_hit",
    "first_full_transition",
    "first_full_idempotent",
    "first_full_reply",
    "admitted",
    "called",
    "control_query_answer",
    "attempted",
    "effect",
    "post",
    "confirmed",
    "changed",
    "later_attempt_or_change",
    "verified_plan",
)
KEPT, REJECTED = "isolated_kept", "isolated_rejected"
STABLE = ("empty", "identical")


class Plan(NamedTuple):
    status: str
    witness_frames: int
    literals: tuple
    abstention: str | None = None

    @property
    def arm(self):
        if self.abstention:
            return None
        if self.status == KEPT:
            return "h90"
        require(self.status in (*STABLE, REJECTED), "ba9_plan")
        return "cur"


def screen(cur, h90):
    """No expected label, read, outcome or mode reaches the screen."""
    old, new = cur["clips"], h90["clips"]
    literals = tuple(ba7.literal(c["shadow"]) if c["kind"] == 5 else None for c in new)
    a, b = map(acoustic.Acoustic.from_event, (cur, h90))
    reason = acoustic.choose(a, b)
    ticks = sum(y > x for (_, x), (_, y) in zip(a.trace, b.trace, strict=True))
    left, right = ([proof.signature(c) for c in clips] for clips in (old, new))
    if left == right:
        return Plan("identical" if old else "empty", ticks, literals)
    if old:
        match = alignment._alignment(left, right)
        if not new:
            status = "lost_ordinary"
        elif match is None:
            status = "ordinary_not_preserved"
        elif match != alignment._alignment(left, right, True):
            status = "ambiguous_alignment"
        else:
            status = "mixed"
        return Plan(status, ticks, literals, status)
    if len(new) != 1:
        return Plan("multiple_new", ticks, literals, "multiple_new")
    if new[0]["kind"] != 5:
        return Plan("new_primary", ticks, literals, "new_primary")
    if reason == "added":
        clip = new[0]
        post = clip["end"] - clip["start"] - (proof.PREROLL + 1) * proof.FRAME
        if (
            clip["end"] % proof.FRAME
            or not 0 < post <= 80_000
            or clip["end"] // proof.FRAME + proof.TAIL > h90["frames"]
        ):
            reason = "unbounded_probe"
    if reason != "added":
        return Plan("inseparable", ticks, literals, reason)
    require(ticks > 0, "ba9_probe")
    return Plan(KEPT if literals[0] is not None else REJECTED, ticks, literals)


def continuity(plans, events, reads, receipts):
    """One disagreement vetoes projection for this wave in all 12 cells."""
    result = {}
    for k, plan in plans.items():
        if plan.status != "identical":
            continue
        for i in range(len(events["cur"][k]["clips"])):
            slot = k, i
            a, b = (reads[arm][slot] for arm in ("cur", "h90"))
            require(same(a | {"shadow_ms": b["shadow_ms"]}, b), "ba9_ordinary_read")
            a, b = (semantic(receipts[arm][slot]) for arm in ("cur", "h90"))
            if not same(a, b):
                if any(not same(a[key], b[key]) for key in ROUTE):
                    result[k] = "route_drift"
                else:
                    result.setdefault(k, "receipt_drift")
    return result


def groups(suite, cases):
    local, literal = {"ks2": ({0, 1, 2}, 0), "lq1": ({0, 3, 4, 6}, 6)}[suite]
    requests = {k for k, c in cases.items() if c["request"]}
    controls = cases.keys() - requests
    result = dict(
        requests=requests,
        controls=controls,
        actions={k for k in requests if cases[k]["action"]},
        queries={k for k in requests if not cases[k]["action"]},
        light_off={k for k in requests if cases[k]["expected"] == "off"},
        room_off={k for k in requests if cases[k]["expected"] == "room_off"},
    )
    for label, pairs in (("off_here", local), ("off_literal", {literal})):
        selected = {k for k, c in cases.items() if c["pair"] in pairs}
        result[label] = requests & selected
        result[label + "_controls"] = controls & selected
        require(
            result[label] <= result["light_off"]
            and len(result[label])
            == len(result[label + "_controls"])
            == len(pairs) * len(requests) // 12,
            "ba9_population",
        )
    return result


def coverage(keys, cases, plans, events):
    status, reasons, flags = Counter(), Counter(), Counter()
    methods = {k: Counter() for k in ("cur", "h90", "ba7")}
    for k in keys:
        c, p = cases[k], plans[k]
        a, b = events["cur"][k], events["h90"][k]
        status[p.status] += 1
        if p.abstention:
            reasons[p.abstention] += 1
        counters_changed = any(a[f] != b[f] for f in proof.COUNTERS)
        flags.update(
            witness_frames=p.witness_frames,
            with_witness=int(p.witness_frames > 0),
            h90_secondaries_without_witness=sum(
                clip["kind"] == 5 for clip in b["clips"] if not p.witness_frames
            ),
            counter_drift=int(counters_changed),
            unchanged_delivery_counter_drift=int(
                counters_changed and p.status in STABLE
            ),
            h90_only=int(bool(b["clips"]) and not a["clips"]),
            cur_only=int(bool(a["clips"]) and not b["clips"]),
            h90_secondary_literals=sum(label is not None for label in p.literals),
            isolated_category_mismatch=int(
                p.status == KEPT and c["request"] and p.literals[0] != c["expected"]
            ),
        )
        for arm, m in methods.items():
            observed = p.arm if arm == "ba7" else arm
            if observed is None:
                continue
            event = events[observed][k]
            clips = event["clips"]
            m.update(
                n=1,
                published=int(bool(clips)),
                missing=int(not clips),
                publications=len(clips),
                multiple=int(len(clips) > 1),
            )
            if arm != "ba7":
                m.update({f: event[f] for f in proof.COUNTERS})
                m["selection_gaps"] += event["selected"] - len(clips)
            for i, clip in enumerate(clips):
                shape = contact.observe.coverage((c["onset"], c["end"]), clip)["state"]
                m[shape] += 1
                if arm == "h90" and p.status in (KEPT, REJECTED):
                    flags[p.status + "_" + shape] += 1
                if i == 0:
                    m["first_" + shape] += 1
                if clip["kind"] == 5:
                    m["secondary"] += 1
                    m["empty_shadow"] += int(not clip["shadow"].strip())
    require(
        sum(status.values())
        == len(keys)
        == methods["ba7"]["n"] + sum(reasons.values()),
        "ba9_coverage",
    )
    return dict(
        n=len(keys), status=status, abstentions=reasons, diagnostics=flags, **methods
    )


def observe(case, event, receipts, row):
    marks = {f for f in TRACK if row[f]} | set(row["flags"])
    totals = Counter()
    for i, c in enumerate(event["clips"]):
        r = receipts[case["id"], i]
        detail = contact._contact(case, c["kind"], r)
        totals.update(publications=1, secondary=int(c["kind"] == 5))
        for f, n in detail.items():
            if n:
                totals[f] += int(n)
        marks.update(
            f for f in ("audible", "replies", "unverified_contact") if detail[f]
        )
    return marks, totals


def _total(keys, column):
    waves, totals = Counter(), Counter()
    for k in keys:
        marks, clips = column[k]
        waves.update(marks)
        totals.update(clips)
    require(
        waves["first_full_hit"]
        == sum(
            waves[f]
            for f in (
                "first_full_transition",
                "first_full_idempotent",
                "first_full_reply",
            )
        ),
        "ba9_balance",
    )
    return dict(n=len(keys), waves=waves, totals=totals)


def _change(keys, old, new):
    gained, lost = Counter(), Counter()
    for k in keys:
        left, right = old[k][0], new[k][0]
        gained.update(right - left)
        lost.update(left - right)
    return dict(n=len(keys), gained=gained, lost=lost)


def summary(keys, plans, arms, drift):
    cur, h90 = arms["cur"], arms["h90"]
    covered = {k for k in keys if plans[k].arm is not None}
    gap = keys - covered
    kept = {k for k in covered if plans[k].status == KEPT}
    rejected = {k for k in covered if plans[k].status == REJECTED}
    ba7 = {k: arms[plans[k].arm][k] for k in covered}
    raw = _change(keys, cur, h90)
    by_status = {}
    for k in keys:
        status = plans[k].abstention or plans[k].status
        group = by_status.setdefault(status, Counter())
        a, b = ("first_full_hit" in arm[k][0] for arm in (cur, h90))
        group.update(n=1, gained=int(b and not a), lost=int(a and not b))
    for direction in ("gained", "lost"):
        require(
            sum(x[direction] for x in by_status.values())
            == raw[direction]["first_full_hit"],
            "ba9_partition",
        )
    return dict(
        n=len(keys),
        abstained=len(gap),
        cell_drift=Counter(drift[k] for k in keys & drift.keys()),
        cur=_total(keys, cur),
        h90=_total(keys, h90),
        paired_cur=_total(covered, cur),
        paired_h90=_total(covered, h90),
        ba7=_total(covered, ba7),
        h90_vs_cur=raw,
        first_full_hit_by_status=by_status,
        ba7_vs_cur=_change(covered, cur, ba7),
        ba7_vs_h90=_change(covered, h90, ba7),
        isolated_kept=_total(kept, h90),
        isolated_rejected=_total(rejected, h90),
        unresolved_cur=_total(gap, cur),
        unresolved_h90=_total(gap, h90),
    )

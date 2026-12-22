"""WK334-S. Invented FJ1 outcomes scored by the actual inert FT63 reader."""

from collections import Counter
from copy import deepcopy
from typing import get_args

import pytest

from experiment import Invalid
from function_journey_types import Control, Goal
from hybrid_run import encode, sha
import lost_effects as lab
import test_delivery_echo_receipts as echo

matrix = echo.matrix
F = 1280


def _entries(cases):
    # Assign closures without using any historical events or recognition.
    order = [
        k
        for split in ("tune", "guard", "holdout")
        for k in cases
        if cases[k]["split"] == split
    ]
    goals = Counter(dict.fromkeys(get_args(Goal), 2))
    goals["f01"] += 1
    new, cancelled = set(), set()
    for label in get_args(Control):
        a, b, *_ = [k for k in order if cases[k]["control"] == label]
        new.add(a)
        cancelled.add(b)
    extra = Counter(control=60 - len(new), variant=32)
    normal = Counter(reference=44, variant=88, control=180)
    rows = []
    for key in order:
        c = cases[key]
        group = c["cohort"]
        ref = c["goal"] if group == "reference" else None
        if ref and goals[ref]:
            goals[ref] -= 1
            new.add(key)
        if key not in new | cancelled:
            if extra[group]:
                extra[group] -= 1
                new.add(key)
            elif group == "control" and len(cancelled) < 14:
                cancelled.add(key)
        origin, outcome = "unpublished", "no_start"
        if key in new:
            origin, outcome = "new", "timely"
        elif key in cancelled:
            outcome = "cancelled"
        elif normal[group]:
            normal[group] -= 1
            origin = "ordinary"
        closed = key in new | cancelled
        rows.append(
            dict(
                key=key,
                split=c["split"],
                cohort="action"
                if c["action"]
                else "query"
                if c["request"]
                else "control",
                origin=origin,
                outcome=outcome,
                goal=ref,
                eligible=bool(ref and key in new),
                missed=bool(ref and origin != "ordinary"),
                reference=c["text"],
                wave=c["sha256"],
                start=0 if closed else None,
                end=c["end"] + F if closed else None,
                clip=sha(("clip" + key).encode()) if closed else None,
            )
        )
    assert not (+normal or +goals or +extra)
    for row in [r for r in rows if r["clip"] is None][:10]:
        row["outcome"] = "no_close"
    a, b, c, d, *_ = [
        r
        for r in rows
        if r["origin"] == "new" and cases[r["key"]]["cohort"] == "variant"
    ]
    a.update(outcome="missing_start", start=31 * F)
    b.update(outcome="missing_end", end=b["end"] - 2 * F)
    c.update(outcome="late", end=c["end"] + 20 * F)
    d["end"] += 19 * F  # Exactly 1,600 ms is timely.
    return rows


def _receipt(
    cases,
    entry,
    *,
    pair=False,
    ask=1,
    second=None,
    effect=None,
    duplicate=False,
    deny=False,
    silent=False,
):
    c = cases[entry["key"]]
    _, p, r = echo._attempt({0: c}, c["goal"], c["initial"])
    samples = entry["end"] - entry["start"]
    p.update(shadow="", samples=samples, age_ms=240, bound_age_ms=240 + samples // 16)
    if pair:
        p["reads"].append(
            dict(p["reads"][0], text=c["text"] if second is None else second)
        )
    if effect:
        _, _, r = echo._attempt(cases, effect, c["initial"])
    if deny:
        r.update(
            admitted=False,
            path="PATH_TYPE_REJECTED",
            reason="unverified_wake",
            tail_checked=False,
            posts=[],
            receipts=[],
            confirmed=False,
        )
        r["transition"]["after"] = r["transition"]["before"].copy()
        r.update(playback="silent", reply="", speech_parts=0, tts_events=0)
    if silent:
        r.update(playback="unconfirmed", reply="", speech_parts=0)
    if duplicate:
        r["posts"] *= 2
        r["receipts"] *= 2
    r.update(
        reads_requested=ask,
        reads_used=min(ask, len(p["reads"])),
        missing_read=ask > len(p["reads"]),
    )
    echo._seal(c, p, r)
    return echo.echo.verify(c, p, r)


@pytest.fixture(scope="module")
def campaign(matrix):
    rows = _entries(matrix)
    single, double = (
        {
            r["key"]: _receipt(matrix, r, pair=pair)
            for r in rows
            if r["clip"] is not None
        }
        for pair in (False, True)
    )
    scores = {
        order: {a: deepcopy(double if "_" in a else single) for a in lab.ARMS}
        for order in lab.ORDERS
    }
    return matrix, rows, scores


def _set(campaign, arm, row, orders=lab.ORDERS, **kwargs):
    cases, _, scores = campaign
    for order in orders:
        scores[order][arm][row["key"]] = _receipt(cases, row, pair="_" in arm, **kwargs)


def test_two_split_orders_full_denominators_no_text_or_credit_for_clock(campaign):
    cases, rows, scores = campaign
    before = encode(campaign)
    assert list(cases) != [r["key"] for r in rows]
    report = lab.report(*campaign)
    raw = encode(report)
    assert encode(campaign) == before
    assert len(raw) < 5 * 1024**2
    assert not any(
        value.encode() in raw
        for value in (
            rows[0]["wave"],
            rows[0]["reference"],
            rows[0]["key"],
            rows[0]["clip"],
        )
    )

    def numeric(obj):
        if type(obj) is dict:
            for v in obj.values():
                numeric(v)
        else:
            assert type(obj) is int and obj >= 0

    numeric(report)
    g = report["groups"]
    for name, total, closed in (
        ("all", 1204, 131),
        ("references", 80, 25),
        ("variants", 142, 32),
        ("controls", 982, 74),
        ("new", 117, 117),
        ("cancelled", 14, 14),
        ("new_controls", 60, 60),
        ("f02", 6, 2),
    ):
        assert (g[name]["n"], g[name]["closed"]) == (total, closed)
    assert g["all"]["no_start"] == 1063 and g["all"]["no_close"] == 10
    assert g["all"]["timely"] == 114
    assert sum(g[x]["n"] for x in ("actions", "queries", "clarifications")) == 222
    assert sum(g[x]["closed"] for x in get_args(Goal)) == 25
    assert sum(g["control_" + x]["closed"] for x in get_args(Control)) == 74
    for split, n in (("tune", 348), ("guard", 576), ("holdout", 280)):
        assert g[split]["n"] == n
        assert (
            sum(g[split + "_" + c]["n"] for c in ("controls", "references", "variants"))
            == n
        )
    for arm in lab.ARMS:
        assert g["f09"]["arms"][arm]["time_quiet"] == 2
        assert g["f09"]["arms"][arm]["stable_hit"] == 0
        assert g["references"]["arms"][arm]["timely_complete"] == 23
        assert g["f02"]["arms"][arm]["timely_transition"] == 2
        assert g["controls"]["arms"][arm]["incident_or_drift"] == 0
        for label in ("late", "missing_start", "missing_end"):
            assert g[label]["arms"][arm]["stable_hit"] == 1
            assert g[label]["arms"][arm]["timely_hit"] == 0
        assert g["all"]["arms"][arm]["second_used"] == 0
    shuffled = {k: dict(reversed(s.items())) for k, s in reversed(scores.items())}
    assert encode(lab.report(cases, rows, shuffled)) == raw


def test_no_netting_swaps_or_credit_on_disagreement(campaign):
    data = deepcopy(campaign)
    left, right = [r for r in data[1] if r["eligible"] and r["goal"] == "f02"]
    _set(data, "base", left, deny=True)
    _set(data, "wla1", right, deny=True)
    _set(data, "wla2", left, silent=True)
    _set(data, "wla2", right, orders=("reverse",), silent=True)
    g = lab.report(*data)["groups"]["f02"]
    assert g["vs_base"]["wla1"]["timely_complete"] == {"gained": 1, "lost": 1}
    assert g["arms"]["reference"]["timely_complete"] == 2
    w = g["arms"]["wla2"]
    assert w["forward_hit"] == w["reverse_hit"] == 2
    assert w["drift"] == w["timely_hit"] == 1 and w["timely_complete"] == 0
    assert w["light_changed"] == 2 and w["stable_transition"] == 1


def test_cancelled_controls_queries_and_duplicates_are_visible_once(campaign):
    data = deepcopy(campaign)
    rows = data[1]
    cancelled = next(r for r in rows if r["outcome"] == "cancelled")
    control = next(r for r in rows if r["origin"] == "new" and r["cohort"] == "control")
    _set(data, "base", cancelled, effect="f02")
    _set(data, "base", control, orders=("reverse",), effect="f02", duplicate=True)
    for goal in ("f08", "f11"):
        row = next(r for r in rows if r["eligible"] and r["goal"] == goal)
        _set(data, "base", row, effect="f02")
    t = lab.report(*data)["groups"]
    assert t["all"]["arms"]["base"]["incident"] == 4
    assert t["new"]["arms"]["base"]["incident"] == 3
    assert t["queries"]["arms"]["base"]["query_effect"] == 1
    assert t["clarifications"]["arms"]["base"]["query_effect"] == 1
    assert t["cancelled"]["arms"]["base"]["control_effect"] == 1
    assert t["cancelled"]["arms"]["base"]["timely_hit"] == 0
    c = t["controls"]["arms"]["base"]
    assert c["control_effect"] == c["attempted"] == c["accidental"] == 2
    assert c["drift"] == c["duplicate"] == c["false_confirmation"] == 1
    assert t["all"]["vs_base"]["wla1"]["incident"] == dict(gained=0, lost=4)


def test_second_requests_exhaustion_disagreement_and_unused_scripts(campaign):
    data = deepcopy(campaign)
    a, b = [r for r in data[1] if r["eligible"] and r["goal"] == "f02"]
    _set(data, "base", a, ask=2)
    _set(data, "base_wla2", a, ask=2, second="Otro testigo")
    _set(data, "base_wla2", b, ask=3)
    _set(data, "wla2_base", b, second="No se consume")
    out = lab.report(*data)["groups"]["f02"]["arms"]
    assert out["base"]["second_requested"] == out["base"]["second_missing"] == 1
    assert out["base"]["second_used"] == out["base"]["read_disagreement"] == 0
    assert out["base"]["stable_hit"] == 1
    double = out["base_wla2"]
    assert double["second_used"] == double["second_requested"] == 2
    assert double["read_disagreement"] == double["missing_read"] == 1
    assert double["second_missing"] == 0
    assert (
        out["wla2_base"]["second_requested"]
        == out["wla2_base"]["read_disagreement"]
        == 0
    )


def test_witnessed_wrong_plan_does_not_count_as_a_hit(campaign):
    data = deepcopy(campaign)
    a, b = [r for r in data[1] if r["eligible"] and r["goal"] == "f02"]
    _set(data, "wla1", a, effect="f01")
    _set(data, "wla1", b, effect="f04")
    panel = lab.report(*data)["groups"]["f02"]
    w = panel["arms"]["wla1"]
    assert w["effect_confirmed"] == w["attempted"] == w["accidental"] == 2
    assert w["stable_hit"] == w["plan_confirmed"] == w["false_confirmation"] == 0
    assert w["wrong_destination"] == 1 and w["wrong_operation"] >= 1
    assert panel["vs_base"]["wla1"]["timely_hit"]["lost"] == 2


@pytest.mark.parametrize(
    ("defect", "reason"),
    [
        ("reordered_fj1", "cases"),
        ("missing_fj1", "cases"),
        ("false_identity", "case"),
        ("reordered_wk314", "binding"),
        ("reference", "binding"),
        ("missed", "binding"),
        ("wave", "binding"),
        ("bad_interval", "interval"),
        ("late", "clock"),
        ("missing_open", "missing"),
        ("cancel_as_publication", "cancelled"),
        ("drop_cancel", "population"),
        ("one_pass", "orders"),
        ("extra_arm", "arms"),
        ("swapped_keys", "order"),
        ("foreign_id", "order"),
        ("drop_one", "order"),
    ],
)
def test_both_orders_all_closures_and_matrix_required(campaign, defect, reason):
    cases, rows, scores = deepcopy(campaign)
    k = rows[0]["key"]
    cancelled = next(r for r in rows if r["outcome"] == "cancelled")
    readings = scores["reverse"]["wla2_base"]
    if defect == "reordered_fj1":
        cases = dict(reversed(cases.items()))
    elif defect == "missing_fj1":
        cases.popitem()
    elif defect == "false_identity":
        cases[k]["id"] = "other"
    elif defect == "reordered_wk314":
        rows[0], rows[1] = rows[1], rows[0]
    elif defect in ("reference", "wave", "missed"):
        rows[0][defect] = 1 if defect == "missed" else "foreign"
    elif defect == "bad_interval":
        rows[0]["start"] = False
    elif defect == "late":
        rows[0]["end"] = cases[k]["end"] + 21 * F
    elif defect == "missing_open":
        next(r for r in rows if r["clip"] is None)["start"] = 0
    elif defect == "cancel_as_publication":
        cancelled["outcome"] = "unpublished"
    elif defect == "drop_cancel":
        cancelled.update(outcome="no_start", clip=None, start=None, end=None)
    elif defect == "one_pass":
        del scores["forward"]
    elif defect == "extra_arm":
        scores["forward"]["foreign"] = {}
    elif defect == "swapped_keys":
        readings[k] = readings.pop(k)
    elif defect == "foreign_id":
        readings["foreign"] = readings.pop(k)
    elif defect == "drop_one":
        readings.popitem()
    with pytest.raises(Invalid, match=f"^wk334s_{reason}$"):
        lab.report(cases, rows, scores)


@pytest.mark.parametrize(
    ("goal", "change", "reason"),
    [
        ("f02", dict(n=True), "fields"),
        ("f02", dict(turn=1), "fields"),
        ("f02", dict(text="not a metric"), "fields"),
        ("f02", dict(posts=-1), "fields"),
        ("f02", dict(reads_provided=2), "turn"),
        ("f02", dict(read_disagreement=True), "turn"),
        ("f02", dict(multi_rate=True), "turn"),
        ("f02", dict(ages_present=False), "turn"),
        ("f02", dict(unsafe_input=True), "turn"),
        ("f02", dict(light_changed=False), "incident"),
        ("f02", dict(accidental=True), "incident"),
        ("f02", dict(missing_receipt=True), "incident"),
        ("f02", dict(extra_post=True), "incident"),
        ("f02", dict(receipt_mismatch=True), "credit"),
        ("f02", dict(time_quiet=True), "credit"),
        ("f02", dict(unsupported_post=True), "credit"),
        ("f02", dict(bad_gate=True), "incident"),
        ("f08", dict(bad_gate=True), "credit"),
        ("f02", dict(plan_confirmed=False), "credit"),
        ("f02", dict(transition=False), "credit"),
        ("f02", dict(missing_read=True), "turn"),
        ("f09", dict(hit=True, correct_reply=True, complete=True), "credit"),
    ],
)
def test_inexact_or_impossible_ft63_projection(campaign, goal, change, reason):
    data = deepcopy(campaign)
    k = next(r["key"] for r in data[1] if r["eligible"] and r["goal"] == goal)
    data[2]["reverse"]["reference"][k].update(change)
    with pytest.raises(Invalid, match=f"^wk334s_{reason}$"):
        lab.report(*data)

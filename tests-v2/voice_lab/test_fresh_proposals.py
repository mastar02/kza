"""VN99-P. Generated signals, invented reads and inert FT58-I2 projections."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
import fresh_proposals as lab
import fresh_intervals as intervals
from hybrid_run import encode, sha
from test_fresh_detection import _slots
import test_transfer_proposals as goals
from test_transfer_router import _row
from transfer_router import key

cases, observations = goals.cases, goals.observations
F = 1280
CONTROLS = (4 * 32, 4 * 47, 4 * 51)  # Other name, prohibition, withdrawal.


def _blocked(text):
    return _row(key(text)) | dict(
        path="PATH_TYPE_REJECTED",
        route="rejected",
        intent="blocked",
        named=text.startswith("Nexa"),
        accepted=False,
        requires_veto=False,
        object=None,
        room=None,
        proposal=False,
        abstain=True,
    )


def _bank(observations):
    sources = {}
    for i in (*range(12), 32, 47, 51, 129, 191, 255):
        x = np.zeros(12 * 1920, dtype="<f4")
        x[1920:-1920] = (i + 8) / 1024
        sources[i] = x
    slots = [(c, x, m) for c, m, x in _slots(sources)]
    layout = [
        dict(
            slot=i,
            key=sha(x) if x is not None else None,
            native=None,
            short=None,
            pause=None,
        )
        for i, (_, x, _) in enumerate(slots)
    ]
    pcm = {}
    # A closed short crop can omit both edges. The open pause view at 4
    # shares precisely the native signal. A VAD-only opportunity at 518.
    for i in (*range(0, 48, 4), *CONTROLS, 517, 518):
        x = slots[i][1]
        if i != 518:
            layout[i]["native"] = intervals._put(
                pcm, x, (27 * F, 45 * F, None), native=True
            )
        layout[i]["short"] = intervals._put(pcm, x, (31 * F, 40 * F, i != 518))
        if i in (4, 518):
            layout[i]["pause"] = intervals._put(pcm, x, (27 * F, 45 * F, False))
    training = (
        ({f"{i:064x}" for i in range(2160)}, ("other",) * 2160),
        ({f"{i:064x}" for i in range(2160, 4320)}, ("other",) * 2160),
        {("synthetic", i) for i in range(3)},
    )
    overlap = intervals.edges._overlap(
        "vd86", [s[0] for s in slots], [r["key"] for r in layout], layout, training
    )
    overlap.update(
        activity_source=intervals.ACTIVITY_SOURCE, independent_validation=False
    )
    keys = list(pcm)
    passes = {o: {a: [None] * len(keys) for a in lab.ARMS} for o in lab.ORDERS}
    outcomes = {}

    def read(i, view, arm, text, row=None, ended=True):
        for o in lab.ORDERS:
            passes[o][arm][keys.index(layout[i][view]["key"])] = (text, ended)
        if ended:
            k = key(text)
            receipt = (row or _blocked(text)) | dict(key=k)
            assert outcomes.setdefault(k, receipt) == receipt

    texts = {slots[i][0]["goal"]: slots[i][0]["text"] for i in range(0, 48, 4)}
    for i, row in enumerate(layout):
        for view in lab.VIEWS:
            if row[view] is None:
                continue
            for arm in lab.ARMS:
                if i in CONTROLS:
                    if view == "short" or arm == "wla1":
                        read(i, view, arm, texts["f02"], observations["f02"])
                    elif arm == "wla2":
                        text = {128: "", 188: "unfinished", 204: "!"}[i]
                        read(i, view, arm, text, ended=i != 188)
                    else:
                        read(i, view, arm, slots[i][0]["text"])
                    continue
                goal = slots[i][0]["goal"]
                if view != "short" and i == 4 and arm == "wla1":
                    goal = "f04"
                if view == "native" and i == 517 and arm == "base":
                    goal = "f01"
                if view == "native" and i == 24 and arm == "wla1":
                    read(
                        i,
                        view,
                        arm,
                        "Nexa brillo al 30",
                        observations["f07"] | dict(percent=30),
                    )
                elif view == "native" and i == 0 and arm == "wla2":
                    read(
                        i,
                        view,
                        arm,
                        "Prendé la luz",
                        observations["f01"] | dict(named=False),
                    )
                elif view == "native" and i == 12 and arm == "wla2":
                    read(
                        i,
                        view,
                        arm,
                        "Nexa, apagá el living",
                        observations["f04"] | dict(room="living"),
                    )
                else:
                    read(i, view, arm, texts[goal], observations[goal])
    return slots, layout, overlap, keys, passes, outcomes


@pytest.fixture(scope="module")
def bank(observations):
    return _bank(observations)


@pytest.fixture(scope="module")
def report(bank):
    return lab.report(*bank)


def test_fixed_population_and_no_destination_credit(report, bank):
    d = report
    assert d["slots"] == 1536 and d["signals"] == len(bank[3])
    assert d["forward"] == d["reverse"] and d["repeats_match"]
    assert not (
        d["production_authorized_by_report"]
        or d["physical_actions_measured"]
        or d["independent_validation"]
        or d["repeats_are_independent"]
    )
    assert d["eligibility"] == dict(
        mapped=768,
        controls=768,
        intents=11,
        target_eligible=0,
        by_goal={
            f"f{i:02d}": n
            for i, n in enumerate((96, 120, 72, 96, 48, 48, 48, 48, 48, 48, 48, 48), 1)
        },
    )
    assert d["cohorts"]["off_literal"] == 24 and d["cohorts"]["off_local"] == 120
    assert d["cohorts"]["evaluation/overlap/off_literal"] == 4

    # Every counter is bounded by 1,536 positions or 4,279 unique keys.
    # Even dense runs fit with four digits reserved for every numeric leaf.
    def largest(x):
        if type(x) is dict:
            return {k: largest(v) for k, v in x.items()}
        return 9999 if type(x) is int else x

    raw = encode(d)
    assert len(raw) <= len(encode(largest(d))) < 4 << 20
    for token in (
        "Nexa",
        "unfinished",
        "vd86-v",
        "room",
        "strict",
        "qualified",
        "escritorio",
        "light_off",
        bank[3][0],
        next(iter(bank[-1])),
    ):
        assert token.encode() not in raw
    for arms in d["forward"]["by_view"].values():
        for groups in arms.values():
            for group in ("request", "control"):
                x = groups[group]
                total = x["all"]
                assert (
                    total["n"]
                    == 768
                    == sum(total[k] for k in ("missing", "truncated", "empty", "read"))
                )
                assert total["missing"] == total["failed"] + total["unpublished"]
                assert x["full"]["n"] + x["partial"]["n"] == 768 - total["missing"]
                for k in ("named_intent", "named_values"):
                    assert (
                        total[k] == total[k + "_requires_veto"] + total[k + "_no_veto"]
                    )
                    assert total[k] == x["full"][k] + x["partial"][k]


def test_intent_values_veto_and_non_proposals(report):
    native = report["forward"]["by_view"]["native"]
    a = native["base"]["request"]["all"]
    assert a["read"] == 13 and a["named_intent"] == a["named_values"] == 12
    assert a["named_intent_requires_veto"] == 11 and a["named_values_no_veto"] == 1
    assert a["accepted_named_proposal"] == a["veto_required"] == 9
    b = native["wla1"]["request"]["all"]
    assert b["named_intent"] == 12 and b["named_values"] == 11
    c = native["wla2"]["request"]["all"]
    assert c["accepted_intent"] == 13 and c["named_intent"] == c["named_values"] == 12
    # A different room does not affect the category. No labeled target exists.
    assert native["wla2"]["desk_off_literal"]["all"]["named_values"] == 1


def test_negative_denominators_and_marker_loss(report):
    native = report["forward"]["by_view"]["native"]
    x = native["base"]["control"]["all"]
    assert (x["reference_rival"], x["reference_negation"], x["reference_marker"]) == (
        96,
        136,
        168,
    )
    assert x["read"] == 3 and x["named"] == 2 and x["accepted_named_proposal"] == 0
    assert x["lost_marker"] == x["rival_to_nexa"] == 0
    z = native["wla1"]["control"]["all"]
    assert z["named_intent"] == z["named_values"] == 0
    assert z["accepted_named_proposal"] == 3
    assert (
        z["rival_read"] == z["rival_to_nexa"] == z["accepted_named_proposal_rival"] == 1
    )
    assert z["negation_read"] == z["lost_negation"] == z["lost_cancel"] == 1
    assert (
        z["marker_read"]
        == z["lost_marker"]
        == z["accepted_named_proposal_lost_marker"]
        == 2
    )
    y = native["wla2"]["control"]["all"]
    assert y["truncated"] == 1 and y["empty"] == 2 and y["nonword_only"] == 1
    assert y["marker_read"] == y["read"] == y["lost_marker"] == y["rival_to_nexa"] == 0


def test_geometry_is_not_vad_closure(report):
    cells = report["forward"]["by_view"]
    n, s, p = [cells[v]["base"]["off_literal"] for v in lab.VIEWS]
    assert n["unknown"]["n"] == n["full"]["n"] == 2 and n["partial"]["n"] == 0
    assert s["all"]["named_values"] == s["partial"]["named_values_requires_veto"] == 3
    assert s["all"]["late_start"] == s["all"]["early_end"] == 3
    assert s["closed"]["named_values"] == 2 and s["open"]["named_values"] == 1
    assert p["open"]["n"] == p["full"]["named_values"] == 2
    assert (
        cells["short"]["base"]["evaluation/overlap/off_literal"]["all"]["named_intent"]
        == 1
    )
    assert cells["native"]["base"]["evaluation/overlap/off_literal"]["all"]["read"] == 0
    assert cells["short"]["base"]["control"]["partial"]["lost_marker"] == 2


def test_paired_effects_and_disagreements(report):
    x = report["forward"]
    delta = x["by_model_change"]["native"]["base_to_wla1"]
    a = delta["off_literal"]
    assert a["n"] == 24 and a["both_named_proposal"] == a["changed_named_proposal"] == 2
    assert a["lost"]["named_values"] == a["gained"]["named_values"] == 1
    assert delta["request"]["lost"]["named_values"] == 2
    assert delta["control"]["gained"]["accepted_named_proposal"] == 3
    assert delta["control"]["gained"]["lost_marker"] == 2
    change = x["by_view_change"]["base"]["native_to_short"]["off_literal"]
    assert (
        change["gained"]["named_values"] == 2
        and change["lost"]["named_values_full"] == 1
    )
    assert (
        report["by_order_change"]["native"]["base"]["off_literal"]["changed_text"] == 0
    )


def test_unique_keys_and_drift_by_scheduled_position(bank):
    slots, layout, overlap, keys, passes, outcomes = bank
    changed = deepcopy(passes)
    other = changed["reverse"]["base"]

    def native(i):
        return keys.index(layout[i]["native"]["key"])

    other[native(4)] = other[native(12)]
    other[native(128)] = (other[native(128)][0], False)
    data = lab.report(slots, layout, overlap, keys, changed, outcomes)
    assert not data["repeats_match"]
    assert data["between_orders"]["base"] == dict(
        signals=len(keys), changed=2, text=1, normalized=1, ended=1
    )
    assert data["between_orders"]["wla2"]["changed"] == 0
    for v in ("native", "pause"):
        a = data["by_order_change"][v]["base"]["off_literal"]
        assert a["changed_text"] == a["changed_named_proposal"] == 1
        assert a["lost"]["named_values"] == 1
        assert a["n"] == 24
    assert data["by_order_change"]["short"]["base"]["off_literal"]["changed_text"] == 0
    assert data["by_order_change"]["native"]["base"]["control"]["changed_eos"] == 1
    assert data["forward"]["by_view"]["native"]["base"]["control"]["all"]["read"] == 3
    assert data["reverse"]["by_view"]["native"]["base"]["control"]["all"]["read"] == 2


def test_all_truncated_need_no_receipts(bank):
    slots, grid, overlap, keys, _, _ = bank
    passes = {
        order: {arm: [("ignored", False)] * len(keys) for arm in lab.ARMS}
        for order in lab.ORDERS
    }
    data = lab.report(slots, grid, overlap, keys, passes, {})
    row = data["forward"]["by_view"]["native"]["base"]["control"]["all"]
    assert row["truncated"] == 3 and row["read"] == row["lost_marker"] == 0


@pytest.mark.parametrize(
    ("bad", "code"),
    [
        ("missing_empty", "vn99p_coverage"),
        ("unfinished", "vn99p_coverage"),
        ("wrong_receipt", "ft58i_fields"),
        ("bool", "ft58i_fields"),
        ("unknown", "ft58i_fields"),
        ("rejected_proposal", "ft58i_class"),
        ("veto", "ft58i_flags"),
        ("extra_clip", "vn99r_hole"),
        ("key_order", "vn99r_keys"),
        ("room", "vd86m_position"),
        ("reverse", "wla6r_count"),
        ("bad_end", "wla6r_read"),
        ("overlap", "vn99r_overlap"),
    ],
)
def test_reject_inconsistent_grid_tape_or_outcome(bank, bad, code):
    slots, grid, overlap, keys, passes, outcomes = bank
    slots = list(slots)
    grid, overlap, keys, passes, outcomes = deepcopy(
        (grid, overlap, keys, passes, outcomes)
    )
    digest = key(slots[4][0]["text"])
    row = outcomes[digest]
    if bad == "missing_empty":
        outcomes.pop(key(""))
    elif bad == "unfinished":
        outcomes[key("unfinished")] = _blocked("unfinished")
    elif bad == "wrong_receipt":
        outcomes[digest] = outcomes[key("")]
    elif bad == "bool":
        row["named"] = 1
    elif bad == "unknown":
        row["private"] = "private"
    elif bad == "rejected_proposal":
        row["accepted"] = False
    elif bad == "veto":
        row["requires_veto"] = False
    elif bad == "extra_clip":
        grid[6]["short"] = grid[4]["short"]
    elif bad == "key_order":
        keys.reverse()
    elif bad == "room":
        c, x, m = slots[4]
        slots[4] = (c | dict(room="escritorio"), x, m)
    elif bad == "reverse":
        passes["reverse"]["wla2"].pop()
    elif bad == "bad_end":
        passes["forward"]["base"][0] = ("text", 1)
    elif bad == "overlap":
        overlap["same_generator"] = 1
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.report(slots, grid, overlap, keys, passes, outcomes)


def test_inclusive_coverage_and_zero_common_samples():
    slots = [({}, None, dict(onset=F * 14, end=F * 30))] * 4
    grid = [
        dict(native=dict(start=F * a, end=F * b))
        for a, b in ((14, 30), (13, 31), (0, 14), (30, 44))
    ]
    spans, edges = lab._coverage(slots, grid, "native")
    assert spans == dict(full={0, 1}, partial={2, 3})
    assert edges == dict(late_start={3}, early_end={2}, disjoint={2, 3})

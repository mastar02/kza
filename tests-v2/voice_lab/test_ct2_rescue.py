"""Synthetic, in-memory WT102 receipts only. No ASR or router invocation."""

import json

import numpy as np
import pytest

import ct2_rescue as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_ct2_catalog as catalog
import test_ct2_outcome as samples
from test_fresh_detection import _slots
from test_fresh_proposals import _blocked
from transfer_router import key

cases, observations = samples.cases, samples.observations
training, vd54 = catalog.training, catalog.vd54
F = catalog.F
OFF = "Nexa, apagá la luz"
OFF_ALT = "Nexa. Apagame la luz."
ON = "Nexa, prendé la luz"
ROOM = "Nexa, apagá la luz del living"
ANON = "Apagá la luz."
SCENE = "Nexa, activá una escena"
OTHER = "Nexa, cambiá eso."
QUERY = "Nexa, ¿qué hora es?"
CANARY = "testigo inédito inventado para CS166"


def _inputs(suite, slots, spans, training, observations, predict):
    pcm, layout, labels = {}, [], {}
    for i, (_, x, _) in enumerate(slots):
        r = dict(slot=i, key=sha(x) if x is not None else None)
        for v in lab.VIEWS:
            span = spans.get(i, {}).get(v)
            r[v] = None
            if span:
                part = lab.observer.catalog.fresh._put(
                    pcm, x, span, native=v == "native"
                )
                r[v] = part
                labels.setdefault(part["key"], (i, v))
        layout.append(r)
    overlap = lab.observer.catalog.edges._overlap(
        suite, [c for c, _, _ in slots], [r["key"] for r in layout], layout, training
    )
    if suite == "vd86":
        overlap.update(
            activity_source="ft97_native_silero", independent_validation=False
        )
    rows = {
        ON: observations["f01"],
        OFF: observations["f02"],
        OFF_ALT: observations["f02"],
        ROOM: dict(observations["f02"], room="living"),
        ANON: dict(observations["f02"], named=False),
        QUERY: observations["f09"],
        SCENE: observations["f12"],
        OTHER: dict(observations["f01"], intent="other"),
    }
    tapes, receipts = {}, {}
    for order, arm in lab.ct2_run.SCHEDULE:
        keys = list(pcm) if order == "forward" else reversed(pcm)
        column = tapes.setdefault(order, {})[arm] = []
        for k in keys:
            text = predict(*labels[k], order, arm)
            column.append(samples._row(k, pcm, text))
            receipts[key(text)] = dict(rows.get(text, _blocked(text)), key=key(text))
    return suite, slots, pcm, layout, tapes, receipts, overlap


def _ba1(cases, observations, training, monkeypatch):
    # All six F02 references. One is published and the fifth has a conflicting
    # destination. One more, separate request measures genuine order drift.
    cases = list(cases.values())
    roles = {
        i: str(j)
        for j, i in enumerate(
            [
                i
                for i, c in enumerate(cases)
                if c["goal"] == "f02" and c["cohort"] == "reference"
            ]
        )
    }
    assert len(roles) == 6
    for name, field in (
        ("f01", "goal"),
        ("f09", "goal"),
        ("f12", "goal"),
        ("mention", "control"),
        ("prohibition", "control"),
        ("withdrawal", "control"),
        ("other_request", "control"),
    ):
        roles[next(i for i, c in enumerate(cases) if c[field] == name)] = name
    slots, spans = [], {}
    blank = np.frombuffer(bytes(4 * F), dtype="<f4")
    for i, c in enumerate(cases):
        x = blank
        if i in roles:
            x = catalog._wave(i)
            short = 0, 34 * F, True
            pause = 0, 38 * F, True
            if roles[i] == "0":
                pause = short
            if roles[i] == "2":
                short = 5 * F, 31 * F, True
            if roles[i] == "3":
                pause = 0, 38 * F, False
            spans[i] = dict(short=short, pause=pause)
            if roles[i] == "5":
                spans[i]["native"] = (0, 38 * F, None)
        wav = lab.paired.ft97.to_wave((x * 32768).astype("<i2").tobytes())
        case = dict(
            c,
            samples=x.size,
            sha256=sha(wav),
            onset=4 * F if i in roles else 0,
            end=32 * F if i in roles else F,
        )
        slots.append((case, x, case))
    matrix = lab.observer.transfer_score.fj._matrix(s[0] for s in slots)[1]
    monkeypatch.setattr(
        lab.observer.transfer_score.journey, "MATRIX", matrix["matrix_sha256"]
    )

    def predict(i, v, order, arm):
        role = roles[i]
        if role == "0" and arm == "wla1":
            return ""
        if role == "1":
            return CANARY if arm == "base" else OFF_ALT if v == "pause" else OFF
        if role == "4" and v == "pause":
            return OFF if order == "reverse" and arm == "wla2" else ROOM
        if role == "f09":
            return QUERY
        if role == "f12":
            return SCENE
        if role == "mention":
            return OTHER
        if role == "f01":
            return ON if order == "forward" else OFF
        if role == "prohibition":
            return OFF if order == "reverse" and arm == "wla1" else ""
        if role == "withdrawal":
            return OFF if order == "forward" and arm == "wla1" else ""
        if role == "other_request":
            return ANON if v == "short" else OFF
        return OFF

    return _inputs("ba1", slots, spans, training, observations, predict)


def test_missed_population_agreement_order_drift_and_compensating_risks(
    cases, observations, training, monkeypatch, capsys
):
    data = _ba1(cases, observations, training, monkeypatch)
    before = encode(data[3:])
    d = lab.report(*data)
    assert encode(data[3:]) == before and encode(lab.report(*data)) == encode(d)
    assert d["slots"] == 1204 and d["room_scored"] and d["synthetic_only"]
    g = d["groups"]
    assert (g["request"]["n"], g["control"]["n"]) == (222, 982)
    f = g["off_literal"]
    assert (f["n"], f["failed"], f["published"], f["missed"]) == (6, 0, 1, 5)
    assert f["geometry"]["agreement"] == dict(
        present=5, closed=4, closed_full=3, same_pcm=1, different_pcm=4
    )
    assert (
        f["geometry"]["short"]["late_start"] == f["geometry"]["short"]["early_end"] == 1
    )
    assert f["geometry"]["pause"]["open"] == 1
    # Open intervals keep WT102 observations but cannot corroborate. An
    # incomplete short view gives a partial risk even with a full pause.
    raw = f["forward"]["pause"]["base"]["raw"]
    assert (
        raw["n"] == 5 and raw["named_values_full"] == 4 and raw["qualified_full"] == 3
    )
    assert f["forward"]["pause"]["base"]["closed_qualified_full"] == 2
    assert f["forward"]["pause"]["base"]["unqualified_proposal"] == 1
    assert f["forward"]["pause_to_agreement"]["base"]["closed_qualified_full"] == dict(
        gained=0, lost=1
    )
    both = f["both"]["agreement"]
    assert both["base"]["exposed"] == 2
    assert (
        both["base"]["partial_proposal"] == both["base"]["closed_qualified_full"] == 1
    )
    assert both["base_to_wla1"]["closed_qualified_full"] == dict(gained=1, lost=1)
    assert both["wla2"]["closed_qualified_full_one_order_only"] == 1
    assert both["wla2"]["closed_qualified_full"] == 2
    assert (
        g["same_pcm/request"]["both"]["agreement"]["base"]["closed_qualified_full"] == 1
    )
    assert g["different_pcm/request"]["both"]["agreement"]["base"]["typed_drift"] == 1
    assert g["query"]["both"]["agreement"]["base"]["exposed_reading"] == 1
    assert g["query"]["both"]["agreement"]["base"]["exposed_proposal"] == 0
    assert (
        g["query"]["forward"]["short"]["base"]["raw"]["unpublished"]
        == g["query"]["missed"] - 1
    )
    # Equal order totals hide a different hazardous position in each order.
    control = g["control"]
    for o in lab.ORDERS:
        assert control[o]["agreement"]["wla1"]["control_proposal"] == 1
    risk = control["both"]["agreement"]["wla1"]
    assert (
        risk["control_proposal"]
        == risk["proposal_lost_marker"]
        == risk["proposal_veto_required"]
        == 2
    )
    assert control["both"]["agreement"]["base_to_wla1"]["control_proposal"] == dict(
        gained=2, lost=0
    )
    assert control["both"]["short"]["wla1"]["raw_proposal"] == 4
    # No borrowing a name, and two matching catch-all intents cannot agree.
    anonymous = g["control/other_request"]["both"]
    assert anonymous["short"]["wla1"]["exposed"] == 0
    assert anonymous["pause"]["wla1"]["exposed"] == 1
    assert anonymous["agreement"]["wla1"]["exposed"] == 0
    other = g["control/mention"]["both"]
    assert other["short"]["base"]["raw_accepted_named_proposal"] == 1
    assert other["agreement"]["base"]["exposed"] == 0
    scene = g["clarification"]["both"]["agreement"]["base"]
    assert scene["exposed_abstention"] == 1 and scene["exposed_proposal"] == 0
    assert len(encode(d)) < 5 << 20
    raw = json.dumps(d, ensure_ascii=False)
    for fragment in [CANARY, OFF, *data[2], *data[5], "tune-0-001-0", "positions"]:
        assert fragment not in raw
    assert capsys.readouterr() == ("", "")


def test_vd86_tv_overlap_rival_and_failed_background(training, observations):
    sources = {}
    for i in (1, 32, 47, 55, 63, 127):
        x = np.zeros(12 * 1920, dtype="<f4")
        x[1920:-1920] = (i + 8) / 1024
        sources[i] = x
    slots = [(c, x, m) for c, m, x in _slots(sources)]
    spans = {
        i: dict(short=(27 * F, 45 * F, True), pause=(26 * F, 47 * F, True))
        for i, (_, x, _) in enumerate(slots)
        if x is not None
    }
    data = _inputs("vd86", slots, spans, training, observations, lambda *_: OFF)
    d = lab.report(*data)
    assert not any(
        d[k]
        for k in (
            "room_scored",
            "eos_observed",
            "physical_actions_measured",
            "functional_success_measured",
            "production_authorized_by_report",
            "independent_validation",
        )
    )
    g = d["groups"]
    assert g["all"]["failed"] == 1536 - len(spans)
    assert g["all"]["missed"] == len(spans)
    assert g["clean/request"]["missed"] == 0
    hits = g["off_literal"]["both"]["agreement"]["base"]
    assert hits["closed_named_values_full"] > 0 and hits["closed_qualified_full"] == 0
    assert g["overlap/television"]["both"]["agreement"]["wla2"]["control_proposal"] == 1
    assert g["control/other_name"]["both"]["pause"]["base"]["proposal_on_rival"] > 0
    assert (
        g["overlap/prohibition"]["both"]["short"]["wla2"]["proposal_lost_marker"] == 1
    )
    assert g["split/evaluation/request"]["missed"] == 0


@pytest.fixture
def design(vd54, training):
    slots, pcm, layout, overlap = lab.observer.catalog.load(vd54[0], "vd54", vd54[1])
    tapes = samples._tapes(pcm, "")
    tapes["reverse"] = dict(reversed(tapes["reverse"].items()))
    return "vd54", slots, pcm, layout, tapes, {key(""): _blocked("")}, overlap


def test_vd54_empty_is_distinct_from_missing_or_failed(design):
    d = lab.report(*design)
    g = d["groups"]["all"]
    assert (g["n"], g["failed"], g["missed"]) == (240, 4, 236)
    raw = g["forward"]["short"]["base"]["raw"]
    assert (raw["missing"], raw["empty"], raw["read"]) == (235, 1, 0)
    assert raw["word_errors"] == raw["reference_words"] and raw["wer_pct"] == 100.0
    assert raw["nonempty"]["wer_pct"] is None
    assert g["both"]["agreement"]["wla1"]["exposed"] == 0


@pytest.mark.parametrize(
    ("problem", "error"),
    [
        ("arm", "cs166_schedule"),
        ("order", "cs166_schedule"),
        ("pcm", "wt102s_keys"),
        ("swapped", "wt102_row"),
        ("missing", "wt102_count"),
        ("coverage", "wt102s_receipts"),
        ("extra", "wt102s_receipts"),
        ("binding", "ft58i_fields"),
        ("position", "wt102s_position"),
        ("hole", "wt102s_hole"),
        ("open", "vn99_causal"),
        ("overlap", "cs166_overlap"),
        ("hit", "wla6l_hit"),
        ("schedule", "wt102s_design"),
    ],
)
def test_invalid_inventory_cannot_contribute(design, problem, error):
    suite, slots, pcm, layout, tapes, receipts, overlap = design
    rows = tapes["reverse"]["base"]
    if problem == "arm":
        tapes["reverse"] = dict(reversed(tapes["reverse"].items()))
    elif problem == "order":
        tapes = dict(reversed(tapes.items()))
    elif problem == "pcm":
        pcm = dict(reversed(pcm.items()))
    elif problem == "swapped":
        assert len(rows) > 1
        rows.reverse()
    elif problem == "missing":
        rows.pop()
    elif problem == "coverage":
        receipts.clear()
    elif problem == "extra":
        receipts[key(CANARY)] = _blocked(CANARY)
    elif problem == "binding":
        receipts[key("")]["key"] = key("other")
    elif problem == "position":
        layout[0], layout[1] = layout[1], layout[0]
    elif problem == "hole":
        layout[90]["native"] = layout[0]["short"]
    elif problem == "open":
        layout[0]["pause"]["closed"] = 0
    elif problem == "overlap":
        overlap["missing_positions"] = []
    elif problem == "hit":
        overlap["wla2"]["normalized_text"]["count"] += 1
    elif problem == "schedule":
        slots[2], slots[0] = slots[0], slots[2]
    with pytest.raises(Invalid, match=f"^{error}$"):
        lab.report(suite, slots, pcm, layout, tapes, receipts, overlap)

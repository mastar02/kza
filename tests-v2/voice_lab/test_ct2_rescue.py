"""Synthetic, in-memory WT102 receipts only. No ASR or router invocation."""

from copy import deepcopy
import re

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
ON_HERE = "Nexa, prendé la luz del escritorio"
ROOM = "Nexa, apagá la luz del living"
ANON = "Apagá la luz."
SCENE = "Nexa, activá una escena"
OTHER = "Nexa, cambiá eso."
QUERY = "Nexa, ¿qué hora es?"
CANARY = "testigo inédito inventado para CS166"


def _public(report, data):
    """Budget all cohorts, including those with zero synthetic deliveries."""
    groups = report["groups"]
    assert len(encode(report)) < 5 << 20
    assert (
        sum(groups[k]["n"] for k in ("lighting", "query", "clarification"))
        == groups["request"]["n"]
    )
    assert (
        sum(g["n"] for k, g in groups.items() if k.startswith("control/"))
        == groups["control"]["n"]
    )
    for g in groups.values():
        assert g["n"] == g["missed"] + g["published"] + g["failed"]
    forbidden = {"positions", *data[2], *data[5]}
    for case, _, _ in data[1]:
        forbidden.update((case["id"], case["voice"], case["text"]))

    def counts_only(obj):
        if type(obj) is dict:
            assert forbidden.isdisjoint(obj)
            for k, v in obj.items():
                assert re.fullmatch(r"[a-z][a-z0-9_/]{0,56}", k)
                counts_only(v)
        else:
            assert obj is None or type(obj) in (int, float)

    counts_only(groups)
    assert report["suite"] == data[0] and report["schema"] == "nexa-synthetic-cs166-v1"
    assert all(
        type(v) in (bool, int)
        for k, v in report.items()
        if k not in ("groups", "suite", "schema")
    )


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
        ON_HERE: dict(observations["f01"], targeted=True, explicit_room=True),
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
            if order == "reverse" and arm == "wla2":
                return ON_HERE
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
    assert g["desk_off_literal"]["n"] == 6 and g["clean/request"]["missed"] > 0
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
    assert both["wla2"]["one_order_only"] == 1
    # The living-room read in forward still matches the requested values.
    # Reverse gives the local room. Their raw intersection is not repeatable.
    pause = f["both"]["pause"]["wla2"]
    assert pause["typed_drift"] == 1
    assert pause["closed_named_values_full"] == 3
    assert pause["closed_named_values_full_intersection"] == 4
    # Both reads in each order agree on F01. An explicit and an implicit
    # room both qualify for BA1, yet they are different typed observations.
    lighting = g["lighting"]["both"]["agreement"]
    assert lighting["wla2"]["typed_drift"] == 1
    assert lighting["wla2"]["closed_qualified_full"] == 2
    assert lighting["wla2"]["closed_qualified_full_intersection"] == 3
    assert lighting["base"]["wrong_values_proposal"] == 1
    assert lighting["base_to_wla2"]["closed_qualified_full"] == dict(gained=1, lost=0)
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
    raw = control["both"]["short"]["wla1"]
    assert raw["raw_proposal"] == 4
    assert raw["raw_veto_required"] == 3
    # The first BA1 mention also contains a negation. Its nonspecific
    # proposal survives in raw diagnostics but cannot enter the agreement.
    assert raw["raw_accepted_named_proposal_lost_marker"] == 3
    assert g["query"]["both"]["short"]["base"]["proposal_veto_required"] == 0
    # No borrowing a name, and two matching catch-all intents cannot agree.
    anonymous = g["control/other_request"]["both"]
    assert anonymous["short"]["wla1"]["exposed"] == 0
    assert anonymous["pause"]["wla1"]["exposed"] == 1
    assert anonymous["agreement"]["wla1"]["exposed"] == 0
    other = g["control/mention"]["both"]
    assert other["short"]["base"]["raw_accepted_named_proposal"] == 1
    assert other["short"]["base"]["raw_accepted_named_proposal_lost_marker"] == 1
    assert other["agreement"]["base"]["exposed"] == 0
    scene = g["clarification"]["both"]["agreement"]["base"]
    assert scene["exposed_abstention"] == 1 and scene["exposed_proposal"] == 0
    _public(d, data)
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

    def predict(i, view, order, arm):
        if i in (128, 129):
            # Swap a risky proposal between two profiles of the same rival.
            swap = arm == "wla1" or (arm == "wla2" and view == "pause")
            return OFF if i == 128 + swap else ""
        if i == 4 and arm == "wla2" and order == "reverse":
            return ROOM
        return OFF

    data = _inputs("vd86", slots, spans, training, observations, predict)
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
    rivals = g["control/other_name"]
    raw = rivals["both"]["short"]["base"]
    assert raw["raw_rival_to_nexa"] == raw["raw_named_without_address"] > 0
    for o in (*lab.ORDERS, "both"):
        pair = rivals[o]["agreement"]
        for flag in (
            "proposal_on_rival",
            "proposal_without_address",
            "proposal_veto_required",
            "light_change",
        ):
            assert pair["base"][flag] == pair["wla1"][flag] > 0
            assert pair["base_to_wla1"][flag] == dict(gained=1, lost=1)
            assert rivals[o]["short_to_pause"]["wla2"][flag] == dict(gained=1, lost=1)
            assert rivals[o]["pause_to_agreement"]["wla2"][flag] == dict(
                gained=0, lost=1
            )
    vd = g["off_literal"]["both"]["agreement"]["wla2"]
    assert vd["typed_drift"] == 1
    assert (
        vd["closed_named_values_full"] + 1
        == vd["closed_named_values_full_intersection"]
    )
    assert (
        g["overlap/prohibition"]["both"]["short"]["wla2"]["proposal_lost_marker"] == 1
    )
    assert g["split/evaluation/request"]["missed"] == 0
    _public(d, data)
    refs, _ = lab.paired._catalog("vd86", slots)
    for change in (dict(activity_source="other"), dict(independent_validation=0)):
        with pytest.raises(Invalid, match="^cs166_overlap$"):
            lab._clean("vd86", slots, data[3], refs, data[6] | change)


@pytest.fixture
def design(vd54):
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
    _public(d, design)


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
        ("train_count", "cs166_training"),
        ("clip_map", "cs166_training"),
        ("union", "cs166_union"),
        ("bad_item", "cs166_input"),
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
    elif problem == "train_count":
        overlap["wla2"]["training"] = 4320.0
    elif problem == "clip_map":
        overlap["wla1"]["clip_pcm"] = []
    elif problem == "union":
        assert overlap["wla2"]["normalized_text"]["count"] > 0
        overlap["wla2"]["normalized_text"] = dict(count=0, distinct=0, positions=[])
    elif problem == "bad_item":
        del overlap["wla2"]["normalized_text"]["positions"]
    elif problem == "schedule":
        slots[2], slots[0] = slots[0], slots[2]
    with pytest.raises(Invalid, match=f"^{error}$"):
        lab.report(suite, slots, pcm, layout, tapes, receipts, overlap)


def test_overlap_internal_consistency_and_external_binding(
    cases, observations, training, monkeypatch
):
    suite, slots, pcm, layout, _, _, info = _ba1(
        cases, observations, training, monkeypatch
    )
    refs, _ = lab.paired._catalog(suite, slots)
    empty = dict(count=0, distinct=0, positions=[])
    first = info["wla1"]
    assert (
        0 in first["wave_pcm"]["positions"]
        and 0 in first["clip_pcm"]["pause"]["positions"]
    )
    with pytest.raises(Invalid, match="^wla6l_membership$"):
        inconsistent = info | dict(wla1=first | dict(wave_pcm=empty))
        lab._clean(suite, slots, layout, refs, inconsistent)
    with pytest.raises(Invalid, match="^cs166_union$"):
        lab._clean(suite, slots, layout, refs, info | dict(wla2_extra=first))
    speakers = [(c["voice"], c["speaker"]) for c, _, _ in slots]
    voice = lab.observer.catalog.edges._hits(speakers, {speakers[0]})
    with pytest.raises(Invalid, match="^cs166_voice$"):
        lab._clean(suite, slots, layout, refs, info | dict(voice=voice))
    # Coherent erasure cannot be inferred from membership alone. WT102-U
    # binds the full evidence, so the caller must authenticate this digest.
    erased = deepcopy(info)
    for arm in lab.lexical._TRAINS:
        erased[arm]["normalized_text"] = empty
    before, after = [
        lab.ct2_run._columns(suite, slots, pcm, layout, x) for x in (info, erased)
    ]
    assert before["overlap"] == sha(encode(info)) != after["overlap"]


def test_strata_are_closed_on_actual_reference_and_control_fields(design):
    suite, slots, _, layout, *_ = design
    _, cohorts = lab.paired._catalog(suite, slots)
    geometry = lab._geometry(slots, layout)
    for role, field, error in (
        ("request", "goal", "cs166_goal"),
        ("control", "family", "cs166_control"),
    ):
        changed = slots.copy()
        i = min(cohorts[role])
        case, wave, marks = slots[i]
        changed[i] = (case | {field: CANARY}, wave, marks)
        with pytest.raises(Invalid, match=f"^{error}$"):
            lab._strata(changed, cohorts, geometry, set())
        if role == "request":
            with pytest.raises(Invalid, match="^wt102p_target$"):
                lab.paired._catalog(suite, changed)


def test_oversize_aggregate_is_rejected(design, monkeypatch):
    # 20 bytes per serialized counter including the separator.
    monkeypatch.setattr(lab, "_score", lambda *_: {"all": [10**18] * (1 << 18)})
    with pytest.raises(Invalid, match="^cs166_limit$"):
        lab.report(*design)

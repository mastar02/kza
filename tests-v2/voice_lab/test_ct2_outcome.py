"""WT102-S. Synthetic FT97 grids, returned strings and inert typed doubles."""

from copy import deepcopy

import numpy as np
import pytest

import ct2_catalog as catalog
import ct2_outcome as lab
from experiment import Invalid
from hybrid_run import encode, sha
import measure
import test_ct2_catalog as fixtures
import test_fresh_proposals as fresh
from transfer_router import key

cases, observations = fresh.cases, fresh.observations
training, vd54 = fixtures.training, fixtures.vd54


def _row(k, pcm, text):
    return dict(
        key=k,
        samples=pcm[k].size,
        text=text,
        avg_logprob=-0.25,
        compression_ratio=1.25,
        no_speech_prob=0.0,
        worker_ms=0,
        cpu_ns=0,
        wall_ns=5,
    )


def _tapes(pcm, text):
    return {
        order: {
            arm: [
                _row(k, pcm, text)
                for k in (list(pcm) if order == "forward" else reversed(pcm))
            ]
            for arm in lab.ARMS
        }
        for order in lab.ORDERS
    }


def _closed(cells, size):
    assert tuple(cells) == ("forward", "reverse")
    for views in cells.values():
        assert tuple(views) == ("native", "short", "pause")
        for arms in views.values():
            assert tuple(arms) == ("base", "wla1", "wla2")
            for column in arms.values():
                assert len(column) == size
                for c in column:
                    assert tuple(c) == lab.FIELDS
                    assert all(type(x) is int and x >= 0 for x in c.values())
                    assert c["n"] == 1 and c["reference_words"] > 0
                    assert c["missing"] == c["failed"] + c["unpublished"]
                    assert c["full"] + c["partial"] == 1 - c["missing"]
                    assert c["read"] + c["empty"] == 1 - c["missing"]
                    if not c["read"]:
                        assert c["word_errors"] == c["reference_words"]
                    assert c["named_values_full"] == c["named_values"] * c["full"]
                    assert c["qualified_full"] == c["qualified"] * c["full"]


def test_ba1_credits_by_position_not_sha(tmp_path, monkeypatch, observations):
    root = tmp_path.resolve()
    seal, _, _, rows, _ = fixtures._ba1(root, monkeypatch)
    slots, pcm, layout, _ = catalog.load(root, "ba1", seal)
    # Replace just the synthetic fixture's matrix pin, before the observer runs.
    matrix = lab.transfer_score.fj._matrix(rows.values())[1]
    monkeypatch.setattr(lab.transfer_score.journey, "MATRIX", matrix["matrix_sha256"])
    text = slots[0][0]["text"]
    receipts = {key(text): observations["f01"]}
    tapes = _tapes(pcm, text)
    cells = lab.observe("ba1", slots, pcm, layout, tapes, receipts)
    _closed(cells, 1204)
    assert cells["forward"] == cells["reverse"]
    c = cells["forward"]["native"]["base"]
    assert c[0] == c[1] and c[0] is not c[1]
    assert c[0]["exact"] == c[0]["named_values"] == c[0]["qualified"] == 1
    assert c[0]["partial"] and not c[0]["qualified_full"]
    assert c[628]["accepted_named_proposal_lost_marker"] == 1
    assert not c[628]["target_eligible"] and not c[628]["qualified"]
    assert c[2]["unpublished"] and c[2]["target_eligible"]
    assert sum(x["target_eligible"] for x in c) == 222
    bad = slots.copy()
    bad[0] = (dict(slots[0][0], cohort="control"), *slots[0][1:])
    with pytest.raises(Invalid, match="ft57bs_matrix"):
        lab.observe("ba1", bad, pcm, layout, tapes, receipts)


def test_room_qualifier_is_distinct_from_the_device_or_wrong_room(cases, observations):
    case = next(c for c in cases.values() if c["goal"] == "f02")
    part = dict(key="a" * 64)
    text = "Nexa, apagá la luz del escritorio"
    for room, explicit, credit in (
        ("escritorio", True, 1),
        ("escritorio", False, 0),
        ("living", True, 0),
    ):
        row = dict(
            observations["f02"],
            key=key(text),
            targeted=True,
            explicit_room=explicit,
            room=room,
        )
        cell = lab._cell(
            (case, object(), case),
            measure.words(case["text"]),
            part,
            {part["key"]: (text, True)},
            {key(text): row},
            True,
            False,
        )
        assert cell["named_values_full"] == cell["veto_required"] == 1
        assert cell["qualified"] == cell["qualified_full"] == credit


def test_vd54_holes_without_room_credit(vd54, observations):
    root, seal = vd54
    slots, pcm, layout, _ = catalog.load(root, "vd54", seal)
    text = slots[0][0]["text"]
    tapes = _tapes(pcm, text)
    receipts = {key(text): dict(observations["f01"], key=key(text))}
    cells = lab.observe("vd54", slots, pcm, layout, tapes, receipts)
    _closed(cells, 240)
    c = cells["forward"]
    assert sum(x["failed"] for x in c["pause"]["base"]) == 4
    assert c["native"]["base"][0]["unpublished"]
    assert c["pause"]["base"][0]["named_values"]
    assert c["pause"]["base"][90]["failed"]
    assert not any(x["target_eligible"] or x["qualified"] for x in c["pause"]["base"])
    bad = slots.copy()
    bad[0] = (*slots[0][:2], dict(slots[0][2], pcm_sha256="0" * 64))
    with pytest.raises(Invalid, match="wt102s_binding"):
        lab.observe("vd54", bad, pcm, layout, tapes, receipts)
    case, wave, marks = slots[0]
    missing = dict(marks)
    del missing["pcm_sha256"]
    for wrong in (missing, dict(marks, wav=slots[2][2]["wav"])):
        bad[0] = (case, wave, wrong)
        with pytest.raises(Invalid, match="wt102s_binding"):
            lab._grid("vd54", bad, pcm, layout)
    # _validate rejects fractional PCM before conversion back to int16.
    altered = wave.copy()
    altered[0] += np.copysign(0.5 / 32768, altered[0])
    altered.setflags(write=False)
    bad[0] = (case, altered, marks)
    with pytest.raises(ValueError, match="ft56v_pcm"):
        lab._grid("vd54", bad, pcm, [dict(layout[0], key=sha(altered)), *layout[1:]])
    broken = deepcopy(layout)
    broken[90]["pause"] = layout[0]["pause"]
    with pytest.raises(Invalid, match="wt102s_hole"):
        lab.observe("vd54", slots, pcm, broken, tapes, receipts)


@pytest.fixture(scope="module")
def grid(observations):
    slots, layout, _, keys, passes, receipts = fresh._bank(observations)
    pcm = {}
    for (_, x, _), row in zip(slots, layout, strict=True):
        for view in lab.VIEWS:
            part = row[view]
            if part:
                raw = x[part["start"] : part["end"]].tobytes()
                pcm[sha(raw)] = np.frombuffer(raw, dtype="<f4")
    assert list(pcm) == keys
    tapes = _tapes(pcm, "")
    for order, arms in tapes.items():
        for arm, rows in arms.items():
            for row in rows:
                text, returned = passes[order][arm][keys.index(row["key"])]
                row["text"] = text if returned else ""
    # The reverse read of this one signal differs from the forward text.
    crop = layout[4]["native"]["key"]
    row = next(r for r in tapes["reverse"]["base"] if r["key"] == crop)
    row["text"] = slots[0][0]["text"]
    return slots, pcm, layout, tapes, receipts


@pytest.mark.parametrize("bad", ["lost", "float", "wrong_kind", "geometry"])
def test_no_silent_risk_or_geometry_loss(monkeypatch, bad):
    flags = {"read": True}
    if bad == "float":
        flags["veto_required"] = 0.8
    if bad == "wrong_kind":
        flags["missing"] = True
    monkeypatch.setattr(lab.route, "_observation", lambda *_: flags)
    with pytest.raises(
        Invalid, match="wt102s_fields" if bad == "lost" else "wt102s_flags"
    ):
        lab._cell(
            ({}, object(), {}),
            ["nexa"],
            {"key": "a"},
            {"a": ("nexa", True)},
            {},
            True,
            bad == "geometry",
        )


def test_vd86_open_and_partial_crops_disagreement_and_risks(grid):
    slots, pcm, layout, tapes, receipts = grid
    before = sha(encode((layout, tapes, receipts)))
    cells = lab.observe("vd86", *grid)
    assert before == sha(encode((layout, tapes, receipts)))
    _closed(cells, 1536)
    forward = cells["forward"]
    c = forward["native"]
    assert c["base"][4] == forward["pause"]["base"][4]
    assert c["base"][4]["full"] == c["base"][4]["named_values_full"] == 1
    assert c["base"][4]["exact"] and not c["base"][4]["qualified"]
    assert not cells["reverse"]["native"]["base"][4]["named_intent"]
    assert c["base"][4]["initial_nexa_correct"] == 1
    assert c["base"][518]["unpublished"] and forward["pause"]["base"][518]["read"]
    assert c["wla1"][24]["named_intent"] and not c["wla1"][24]["named_values"]
    assert c["wla2"][0]["proposal"] and not c["wla2"][0]["accepted_named_proposal"]
    assert c["wla2"][12]["named_values"] and not c["wla2"][12]["target_eligible"]
    short = forward["short"]["base"][4]
    assert short["exact"] and short["partial"] and not short["named_values_full"]
    rival, negation, cancel = fresh.CONTROLS
    x = c["wla1"][rival]
    assert x["rival_to_nexa"] == x["initial_nexa_without_address"] == 1
    assert x["named_without_address"] == x["accepted_named_proposal"] == 1
    for i in (negation, cancel):
        assert c["wla1"][i]["accepted_named_proposal_lost_marker"] == 1
        assert c["wla1"][i]["veto_required"] == 1
        assert not c["base"][i]["proposal"]
    assert c["wla2"][rival]["empty"] and c["wla2"][cancel]["empty"]
    assert c["wla2"][cancel]["word_errors"] == len(
        measure.words(slots[cancel][0]["text"])
    )
    assert all(x["target_eligible"] == x["qualified"] == 0 for x in c["base"])
    assert all(not x.flags.writeable for x in pcm.values())


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("suite", "wt102s_grid"),
        ("gap", "wt102s_grid"),
        ("bool", "wt102s_position"),
        ("swapped", "wt102s_position"),
        ("rebound", "wt102s_interval"),
        ("wave", "wt102s_wave"),
        ("extra", "wt102s_interval"),
        ("bad_closed", "vn99_causal"),
        ("order", "wt102s_keys"),
        ("missing", "wt102s_keys"),
        ("script", "vd86m_position"),
    ],
)
def test_reject_rebound_catalog(grid, mutation, reason):
    source, pcm, original, tapes, receipts = grid
    suite, slots, layout = "vd86", source.copy(), deepcopy(original)
    if mutation == "suite":
        suite = "ba1"
    elif mutation == "gap":
        slots.pop()
    elif mutation == "bool":
        layout[0]["slot"] = False
    elif mutation == "swapped":
        layout[0], layout[4] = layout[4], layout[0]
    elif mutation == "rebound":
        layout[0]["native"]["key"] = layout[4]["native"]["key"]
    elif mutation == "wave":
        layout[0]["key"] = layout[4]["key"]
    elif mutation == "extra":
        layout[0]["native"]["padded"] = False
    elif mutation == "bad_closed":
        layout[0]["short"]["closed"] = 1
    elif mutation == "order":
        pcm = dict(reversed(pcm.items()))
    elif mutation == "missing":
        pcm = pcm.copy()
        pcm.popitem()
    elif mutation == "script":
        slots[0] = (dict(slots[0][0], request=1), *slots[0][1:])
    with pytest.raises(Invalid, match=reason):
        lab.observe(suite, slots, pcm, layout, tapes, receipts)


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("pass", "wt102s_orders"),
        ("arm", "wt102s_arms"),
        ("direction", "wt102_row"),
        ("dup", "wt102_row"),
        ("short", "wt102_count"),
        ("wire", "wt102_wire"),
        ("ended", "wt102_row"),
        ("empty", "wt102s_receipts"),
        ("punctuation", "wt102s_receipts"),
        ("unseen", "wt102s_receipts"),
        ("unicode", "wt102s_receipts"),
        ("digest", "ft58i_fields"),
        ("veto", "ft58i_fields"),
        ("mutable", "wt102_pcm"),
    ],
)
def test_every_return_requires_its_own_verified_receipt(grid, mutation, reason):
    _, pcm, _, source, original = grid
    tapes, receipts = deepcopy(source), deepcopy(original)
    reverse = tapes["reverse"]["wla2"]
    if mutation == "pass":
        del tapes["reverse"]
    elif mutation == "arm":
        del tapes["reverse"]["wla2"]
    elif mutation == "direction":
        reverse.reverse()
    elif mutation == "dup":
        reverse[0] = reverse[1]
    elif mutation == "short":
        reverse.pop()
    elif mutation == "wire":
        reverse[0]["avg_logprob"] = -0.1
    elif mutation == "ended":
        reverse[0]["ended"] = True
    elif mutation in ("empty", "punctuation"):
        del receipts[key("" if mutation == "empty" else "!")]
    elif mutation == "unseen":
        receipts[key("abcd")] = fresh._blocked("abcd")
    elif mutation == "unicode":
        reverse[0]["text"] = "Nexa, apaga\u0301 la luz"
    elif mutation == "digest":
        receipts[key("")]["key"] = key("!")
    elif mutation == "veto":
        receipts[key("!")]["requires_veto"] = 0
    elif mutation == "mutable":
        pcm = pcm.copy()
        k = next(iter(pcm))
        pcm[k] = pcm[k].copy()
    with pytest.raises(Invalid, match=reason):
        lab._columns(pcm, tapes, receipts)

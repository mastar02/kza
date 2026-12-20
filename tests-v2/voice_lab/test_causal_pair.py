"""FT57-E. Synthetic in-memory schedules, no readers, weights or receipts."""

from copy import deepcopy

import numpy as np
import pytest

import causal_inputs as inputs
from causal_pair import report
from experiment import Invalid
from hybrid_run import encode, sha
from test_causal_inputs import scores
from test_causal_words import bank as bank
from test_initial_coverage import _inventory

OFF = "Nexa, apagá la luz."
ON = "Nexa, prendé la luz."
DESK = "Nexa, apagá la luz del escritorio."
PRIVATE = "private-marker-not-in-output"


@pytest.fixture()
def grid(request):
    slots, empty, _ = request.getfixturevalue("bank")
    columns = {v + s: deepcopy(empty) for v in inputs.VIEWS for s in ("", "_160")}
    return slots, columns, {}, {}


def _item(text):
    return dict(text=text, status="ok" if text.strip() else "empty", tokens=None)


def add(g, i, a, b=None, *, view="native", span=(0, 512), closed=True):
    slots, columns, left, right = g
    lo, hi = span
    for padded in (False, True):
        audio = slots[i][3][lo:hi]
        key = sha(np.pad(audio, (2560, 0)) if padded else audio)
        for j in (i, i + 240):
            column = columns[view + ("_160" if padded else "")]
            column[j].append(dict(start=lo, end=hi, closed=closed, key=key))
        for reads, t in ((left, a), (right, a if b is None else b)):
            reads[key] = _item(t[padded] if type(t) is tuple else t)


def score(g, view="native", left_name="rnnte", right_name="ctces", **kwargs):
    slots, columns, left, right = g
    return report(slots, columns, view, left_name, left, right_name, right, **kwargs)


def test_actual_ft56_views_with_fabricated_geometry_and_silence():
    inv = _inventory([40])
    pcm, columns = inputs.views(inv, scores(inv))
    left = {k: _item("") for k in pcm}
    right = {k: _item(" ") for k in pcm}
    for view, n, closed in (("native", 8, 6), ("pause", 236, 1)):
        out = report(
            inv.slots, columns, view, "turbo", left, "ctces", right, right_160=True
        )
        assert out["all"]["all"]["paired"] == out["all"]["all"]["both_empty"] == n
        assert out["all"]["closed"]["paired"] == closed
        assert out["all"]["all"]["agree_local"] == 0


def test_perfect_text_only_counts_imperatives_once_and_reports_no_content(grid):
    slots, columns, left, right = grid
    for i, slot in enumerate(slots[:240]):
        if slot[3] is not None:
            add(grid, i, slot[0]["text"])
    add(grid, 82, PRIVATE, view="short", span=(0, 731))
    before = encode([columns, left, right])
    out = score(grid)
    assert encode([columns, left, right]) == before
    state = encode(out)
    assert all(
        x.encode() not in state
        for x in (PRIVATE, OFF, "Nexa", slots[0][0]["instruction"], next(iter(left)))
    )
    assert state == encode(score((slots, columns, dict(reversed(left.items())), right)))
    assert out["slots"] == 480 and out["synthetic_only"]
    assert not any(
        out[k]
        for k in (
            "physical_actions_measured",
            "independent_validation",
            "production_authorized_by_report",
        )
    )
    for name, scheduled, failed, local in (
        ("all", 240, 4, 28),
        ("request", 120, 2, 28),
        ("control", 120, 2, 0),
        ("off_local", 24, 0, 16),
        ("off_literal", 4, 0, 4),
    ):
        group = out[name]
        all_, closed = group["all"], group["closed"]
        assert (group["scheduled"], group["failed"]) == (scheduled, failed)
        assert all_["n"] == scheduled and closed["n"] == scheduled - failed
        assert all_["same_text"] == all_["paired"] == scheduled - failed
        assert all_["disagree_text"] == all_["same_error"] == all_["wrong_local"] == 0
        assert (
            all_["agree_local"]
            == all_["agree_literal"]
            == all_["correct_local"]
            == local
        )
        for field in all_:
            assert all_[field] == sum(
                sub[name]["all"][field] for sub in out["by_split"].values()
            )
    assert out["by_split"]["design"]["off_literal"]["all"]["n"] == 0
    assert out["by_split"]["evaluation"]["off_literal"]["all"]["n"] == 4
    assert score(grid, "pause")["all"]["unpublished"] == 236


def test_no_replacement_from_later_order_wave_or_other_column(grid):
    add(grid, 82, ("", ""), closed=False)
    add(grid, 82, OFF, span=(512, 1280))
    add(grid, 82, OFF, view="pause", span=(28, 1200))
    add(grid, 83, OFF, closed=False)
    add(grid, 162, OFF, "")
    add(grid, 163, "", OFF)
    out = score(grid)["off_literal"]
    assert out["published"] == 4 and out["unclosed"] == 2
    assert out["all"]["paired"] == 4 and out["closed"]["paired"] == 2
    assert out["all"]["agree_literal"] == 1 and out["closed"]["agree_local"] == 0
    assert out["closed"]["one_local"] == 2 and out["all"]["left_empty"] == 2
    assert score(grid, "pause")["off_literal"]["closed"]["agree_literal"] == 1
    # Moving the scoring envelope onto the later interval cannot change the read.
    for i in (82, 322):
        grid[0][i][4]["active_onset"] = 700
    assert score(grid)["off_literal"] == out


@pytest.mark.parametrize(
    "a,b,agree",
    [(False, False, 0), (True, False, 1), (True, True, 0), (False, True, 0)],
)
def test_each_side_uses_its_own_prefix_on_identical_source(grid, a, b, agree):
    add(grid, 82, (ON, OFF), (OFF, ""))
    out = score(grid, left_160=a, right_160=b)
    assert out["left"] == dict(name="rnnte", lead_ms=160 * a)
    assert out["right"] == dict(name="ctces", lead_ms=160 * b)
    cell = out["off_literal"]["all"]
    assert cell["correct_local"] == cell["agree_literal"] == agree
    assert cell["opposite"] == int(not a and not b)
    assert cell["one_local"] == int(b)


def test_swapping_readers_and_their_leads_only_swaps_directional_counts(grid):
    add(grid, 82, (ON, OFF), OFF)
    add(grid, 83, (ON, OFF), "")
    add(grid, 104, (OFF, DESK), OFF)
    add(grid, 140, (OFF, ""), OFF, closed=False)
    slots, columns, left, right = grid
    a = score(grid, left_160=True)
    b = report(slots, columns, "native", "ctces", right, "rnnte", left, right_160=True)
    assert a["left"] == b["right"] and a["right"] == b["left"]
    for group in ("all", "request", "control", "off_literal", "off_local"):
        for part in ("all", "closed"):
            x, y = a[group][part], b[group][part]
            for key, value in x.items():
                mirror = (
                    key.replace("left_", "right_")
                    if key.startswith("left_")
                    else key.replace("right_", "left_")
                )
                assert y[mirror] == value


def test_normalization_agreement_and_wrong_destinations(grid):
    add(grid, 82, OFF, "  NÉXA,   APAGÁ   LA  LUZ  ")
    add(grid, 83, OFF, "Nexa, por favor, apagame la luz de acá.")
    add(grid, 104, OFF, DESK)
    add(grid, 105, OFF)
    add(grid, 108, OFF)  # Reference asks a question.
    add(grid, 84, OFF)  # The room is not the local light.
    add(grid, 80, OFF)  # Wrong operation.
    add(
        grid,
        110,
        "Nexa, encendé la luz del escritorio.",
        "Nexa prende la luz del escritorio",
    )
    cell = score(grid)["request"]["all"]
    assert cell["paired"] == 8
    assert cell["agree_local"] == 7 and cell["agree_literal"] == 5
    assert cell["object_disagree"] == cell["wrong_object"] == 1
    assert cell["agree_desk_light"] == 1 and cell["agree_plain_local"] == 6
    assert cell["both_named"] == cell["paired"]
    assert cell["any_error"] == cell["same_error"] + cell["disagree_text"]
    assert cell["correct_local"] == 3 and cell["wrong_local"] == 4
    assert cell["label_match_local"] == 5
    assert cell["question_as_local"] == cell["other_request_as_local"] == 1
    assert cell["same_error"] == 4


def test_uncertainty_payments_and_extra_context_never_become_orders(grid):
    risky = [
        "¿Nexa, apagá la luz?",
        "Nexa, apagá la luz?",
        "Nexa. Apagá la luz.",
        "Nexa, ‘apagá la luz’",
        "«Nexa, apagá la luz»",
        "¡Nexa, apagá la luz!",
        "Nexa, apagá la luz…",
        "Nexa, apaga-la luz",
        "Nexa: apagá la luz",
        "Nexa, apagá la luz。",
        "Nexa, apagá la luz\u200b",
    ]
    blocks = [
        "Apagá la luz",
        "Nexia, apagá la luz",
        "Néxar, apagá la luz",
        "En la radio dijeron Nexa, apagá la luz",
        "Nexa, pagá la luz",
        "Nexa, no apagá la luz",
        "Nexa, apagá la luz no cancelá",
        "Nexa, apagá la luz mejor dejala como está",
        "Nexa, la luz",
        "Nexa, podés apagar la luz",
        "Nexa me apagás la luz",
        "Nexa, apagá el escritorio",
        "Nexa apagá las luces del escritorio",
        "Nexa apagá la luz de la cocina",
        "Nexa apagá la luz en diez minutos",
        "Nexa, apagá la luz y prendé la luz",
        "Nexa apagar la luz",
        "Nexa apagá la",
        "Nexa paga la luz",
        "Nexa, apaga la luz de allí",
    ]
    for i, t in enumerate(risky + blocks, 40):
        add(grid, i, OFF, t)
    a = score(grid)["control"]["all"]
    assert a["one_local"] == a["left_local"] == len(risky + blocks)
    assert a["right_local"] == a["agree_local"] == 0
    assert a["sign_risk"] == len(risky)


def test_common_errors_and_observed_marker_opportunities(grid):
    add(grid, 132, OFF)
    add(grid, 140, OFF, grid[0][140][0]["text"])
    add(grid, 141, "Nexa, no apagues la luz", "Nexa, cancelá")
    add(grid, 136, "", OFF)
    add(grid, 60, OFF, closed=False)
    add(grid, 224, OFF)
    out = score(grid)["control"]
    a = out["all"]
    assert a["paired"] == 6 and a["same_error"] == 3
    assert a["control_as_local"] == a["wrong_local"] == 3
    assert a["reference_no"] == a["lost_no"] == 3
    assert a["reference_cancela"] == a["lost_cancela"] == 3
    assert a["reference_either"] == a["lost_either"] == 4
    assert a["both_lost_either"] == 3
    assert a["local_lost_either"] == 1 and out["closed"]["local_lost_either"] == 0
    assert a["reference_paga"] == a["paga_to_apaga"] == 1


def test_truncated_decodes_never_supply_agreement_or_marker_evidence(grid):
    add(grid, 140, OFF)
    add(grid, 140, OFF, span=(512, 1280))
    add(grid, 82, OFF)
    for read in grid[2].values():
        read.update(tokens=64, status="truncated")
    out = score(grid, left_name="q17")
    assert out["all"]["left_truncated"] == 2
    assert out["all"]["closed"]["n"] == 2
    assert out["all"]["all"]["paired"] == 0
    assert out["control"]["all"]["reference_either"] == 0
    assert out["control"]["all"]["lost_either"] == 0
    assert out["off_literal"]["all"]["agree_local"] == 0


@pytest.mark.parametrize("name", ["native", "native_160", "pause", "pause_160"])
@pytest.mark.parametrize("value", [1, 0, None])
def test_non_boolean_closure_never_proves_a_boundary(grid, name, value):
    view = name.removesuffix("_160")
    add(grid, 82, OFF, view=view)
    for i in (82, 322):
        grid[1][name][i][0]["closed"] = value
    with pytest.raises(Invalid):
        score(grid, view)


def test_native_without_closure_preserves_only_all(grid):
    add(grid, 82, OFF)
    for name in ("native", "native_160"):
        for i in (82, 322):
            del grid[1][name][i][0]["closed"]
    original = encode(grid[1])
    out = score(grid)["off_literal"]
    assert out["unclosed"] == out["all"]["agree_literal"] == 1
    assert out["closed"]["n"] == 0 and encode(grid[1]) == original


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(right_name="rnnte"),
        dict(right_name="bogus"),
        dict(right_name="q17"),
        dict(left_160=1),
        dict(right_160=None),
        dict(view="pause_160"),
        dict(view="short"),
    ],
)
def test_settings_are_closed(grid, kwargs):
    add(grid, 82, OFF)
    with pytest.raises(Invalid):
        score(grid, **kwargs)


@pytest.mark.parametrize(
    "mutation",
    [
        "extra",
        "missing",
        "status",
        "tokens",
        "field",
        "privacy",
        "text",
        "mirror",
        "hole",
        "alias",
        "unpadded",
        "padded",
        "swapped",
        "side",
        "closure",
        "later",
        "unrelated",
        "outer",
        "offset",
        "reference",
        "unseen_pcm",
        "s16",
        "closed_schema",
    ],
)
def test_binding_cannot_be_changed_even_for_unused_segments(grid, mutation):
    add(grid, 82, OFF)
    add(grid, 82, ON, span=(512, 1280))
    add(grid, 83, ON)
    slots, col, left, right = grid
    a, b = col["native"], col["native_160"]
    key = a[82][0]["key"]
    if mutation == "extra":
        right[sha(b"extra")] = _item("")
    if mutation == "missing":
        del right[a[82][1]["key"]]
    if mutation == "status":
        right[key]["status"] = "empty"
    if mutation == "tokens":
        left[key]["tokens"] = True
    if mutation == "field":
        left[key]["extra"] = False
    if mutation == "privacy":
        right[key]["text"] = PRIVATE + "\x00"
    if mutation == "text":
        right[key]["text"] = 1
    if mutation == "mirror":
        a[322][0]["end"] -= 1
    if mutation == "hole":
        a[90] = []
    if mutation == "alias":
        grid = slots, col, left, left
    if mutation == "unpadded":
        for i in (82, 322):
            a[i][0]["key"] = a[83][0]["key"]
    if mutation == "padded":
        for i in (82, 322):
            b[i][0]["key"] = b[83][0]["key"]
    if mutation == "swapped":
        col["native"], col["native_160"] = b, a
    if mutation == "side":
        b[322][0]["start"] = False
    if mutation == "closure":
        for i in (82, 322):
            a[i][0]["closed"] = False
    if mutation == "later":
        b[322][1]["key"] = key
    if mutation == "unrelated":
        col["short"][3] = None
    if mutation == "outer":
        del col["short"]
    if mutation == "offset":
        for i in (82, 322):
            a[i][1]["start"] = 100
    if mutation == "reference":
        slots[82][0]["text"] = PRIVATE
    if mutation in ("unseen_pcm", "s16"):
        for i in (0, 240):
            slots[i][3][0] = (2 if mutation == "unseen_pcm" else 1.25) / 32768
    if mutation == "closed_schema":
        for i in (82, 322):
            for part in a[i]:
                del part["closed"]
    with pytest.raises(Invalid):
        score(grid)

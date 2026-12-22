"""HF415. Independent synthetic crossings, omissions and boundary mutations."""

from copy import deepcopy
from itertools import product
import json

import pytest

from experiment import Invalid
from quiet_follow import CLIPS
from test_continuity_score import _CONTROL, _REQUEST, _cell, _f32, _twins
from warm_restart_score import report

_ARMS = ("26", "15")
_HEADS = ("primary", "probe")


@pytest.fixture
def cells():
    rows = []
    for level, twin in product((64, 22), ("fixed", "moving")):
        rows.extend(
            _cell(level, hz, twin) for hz in (1000, 3000, 7050, 1037, 3037, 7087)
        )
        rows.extend(
            _cell(level, 1000, twin, v, gap) for v, gap in product(CLIPS, (0, 26))
        )
    for c in rows:
        for arm in _ARMS:
            c[arm] = {h: c["keep"][h].copy() for h in _HEADS}
            for h in _HEADS:
                c[arm][h][75] = None
                if c["voice"] is None:
                    c[arm][h][151] = None
    return rows


def test_census_order_denominators_and_no_trace(cells):
    original = deepcopy(cells)
    result = report(cells)
    assert cells == original
    assert result == report(cells[::-1])
    assert result["n"] == 104 and result["pairs"] == 52
    assert tuple(result["arms"]) == _ARMS
    assert result["arms"]["26"] == result["arms"]["15"]
    encoded = json.dumps(result, allow_nan=False)
    assert all(key not in encoded for key in (*CLIPS, "fixed", "moving", "vad"))
    for arm in result["arms"].values():
        assert arm["veto"] == ["insufficient_recovery"]
        groups = arm["groups"]
        assert {name: g["n"] for name, g in groups.items()} == {
            "requests_gap0": 20,
            "requests_gap26": 20,
            "controls_gap0": 20,
            "controls_gap26": 20,
            "tones": 24,
        }
        tones = groups["tones"]
        assert tones.keys() == {"n", "whole"}
        whole = tones["whole"]
        assert whole["frames"] == 24 * 160
        for h, delay in (("primary", 15), ("probe", 11)):
            counts = whole[h]
            assert counts["keep_measured"] == 24 * (160 - delay)
            assert counts["reset_measured"] == 24 * (150 - 2 * delay)
            # The final session has all eight warm measurements.
            assert counts["warm_measured"] == 24 * (158 - delay)
            measured = counts["warm_measured"]
            for group in ("requests", "controls"):
                for gap in (0, 26):
                    g = groups[f"{group}_gap{gap}"]
                    assert g["before"]["frames"] == 20 * (76 + gap)
                    assert g["first26"]["frames"] == 20 * 26
                    assert g["rest"]["frames"] == 20 * 70
                    assert g["first26"][h]["warm_measured"] == 20 * 26
                    assert g["first26"][h]["reset_measured"] == 20 * (
                        26 if gap else 26 - delay
                    )
                    assert g["whole"][h]["warm_measured"] == 20 * (171 + gap - delay)
                    measured += g["whole"][h]["warm_measured"]
            assert arm["twins"][h] == dict(
                measured=measured // 2, different=0, different_pairs=0
            )
            assert arm["settled"][h]["different"] == 0


def _six_losses(rows):
    # Three pairs of requests missed by reset in gap0. The fourth was
    # missed even by keep, so its new crossings cannot meet the target.
    requests = [name for name, kind in CLIPS.items() if kind != "none"]
    pairs = [_twins(rows, voice, 0) for voice in requests[:4]]
    for pair in pairs[:3]:
        for c in pair:
            c["keep"]["primary"][76:78] = [_f32(0.40)] * 2
    for pair in pairs[:2]:
        for c in pair:
            c["26"]["primary"][78] = _f32(0.40)
    return pairs


def test_recovery_requires_the_same_cell_not_the_same_frame_or_just_any_gain(cells):
    first, second, _, other = _six_losses(cells)
    for c in first + other:
        c["15"]["primary"][76] = 1.0
    for c in second:
        c["15"]["probe"][76] = 1.0
    arms = report(cells)["arms"]
    assert arms["26"]["veto"] == []
    assert arms["15"]["veto"] == ["insufficient_recovery"]
    for arm, recovered in (("26", 4), ("15", 2)):
        first26 = arms[arm]["groups"]["requests_gap0"]["first26"]["primary"]
        assert first26["keep"] == 12
        assert first26["keep_cells"] == first26["recoverable_cells"] == 6
        assert first26["reset_cells"] == 0
        assert first26["gained_cells_vs_reset"] == first26["warm_cells"] == 4
        assert first26["recovered_cells"] == recovered
        assert first26["lost_cells_vs_keep"] == 6 - recovered
        assert first26["gained_cells_vs_keep"] == 4 - recovered
    # Three is inclusive, but an unpaired recovery still fails twin identity.
    second[0]["15"]["primary"][76] = 1.0
    assert report(cells)["arms"]["15"]["veto"] == ["twin_primary"]


@pytest.mark.parametrize("head,gate", (("primary", 0.40), ("probe", 0.90)))
@pytest.mark.parametrize("gap", (0, 26))
def test_displaced_request_frame_is_a_loss_even_with_a_preserved_cell(
    cells, head, gate, gap
):
    _six_losses(cells)
    # Use the other level, separate from the six losses.
    for c in cells:
        if (c["level"], c["voice"], c["gap"]) == (22, _REQUEST, gap):
            i = 76 + gap + 15
            for key in ("keep", "reset", "15"):
                c[key][head][i] = _f32(gate)
            c["26"][head][i] = _f32(gate, -1)
            c["26"][head][i + 1] = _f32(gate)
    arm = report(cells)["arms"]["26"]
    group = f"requests_gap{gap}"
    assert arm["veto"] == (
        [f"lost_{group}_{head}", f"settled_{head}"] if gap else [f"lost_{group}_{head}"]
    )
    counts = arm["groups"][group]["first26"][head]
    assert counts["lost_vs_reset"] == 2
    assert counts["warm"] == counts["reset"] - 2 + counts["gained_vs_reset"]
    assert counts["lost_cells_vs_reset"] == 0


def test_new_frame_veto_applies_to_exposed_control_and_both_before_bands(cells):
    _six_losses(cells)
    for c in _twins(cells, _CONTROL, 0):
        for key in ("keep", "reset", "26", "15"):
            c[key]["probe"][87] = _f32(0.90)
        c["26"]["probe"][76] = _f32(0.90)
    for voice in (_CONTROL, _REQUEST):
        for c in _twins(cells, voice, 26):
            c["26"]["primary"][76] = _f32(0.40)
            c["15"]["primary"][76] = _f32(0.40, -1)
    arms = report(cells)["arms"]
    assert arms["26"]["veto"] == [
        "before_controls_gap26_primary",
        "before_requests_gap26_primary",
        "new_controls_gap0_probe",
        "new_controls_gap26_primary",
    ]
    assert arms["15"]["veto"] == ["insufficient_recovery"]
    groups = arms["26"]["groups"]
    counts = groups["controls_gap0"]["whole"]["probe"]
    assert counts["gained_cells_vs_reset"] == 0
    assert counts["gained_vs_reset"] == 2
    for name in ("controls_gap26", "requests_gap26"):
        g = groups[name]
        assert g["before"]["primary"]["gained_cells_vs_reset"] == 2
        assert g["first26"]["primary"]["gained_vs_reset"] == 0


@pytest.mark.parametrize(
    "head,gate,bound", (("primary", 0.40, 26), ("probe", 0.90, 22))
)
def test_inclusive_bitwise_horizon_restarts_on_last_eight_frames(
    cells, head, gate, bound
):
    _six_losses(cells)
    pair = _twins(cells)
    for c in pair:
        c["26"][head][75 + bound - 1] = -0.0
        c["26"][head][152] = _f32(gate, -1)
        c["26"][head][159] = _f32(gate)
    arm = report(cells)["arms"]["26"]
    assert arm["veto"] == ["new_tones_" + head]
    counts = arm["groups"]["tones"]["whole"][head]
    assert counts["gained_vs_reset"] == counts["gained_cells_vs_reset"] == 2
    assert counts["gained_vs_keep"] == 2
    for c in pair:
        c["26"][head][75 + bound] = -0.0
    pair[1]["26"][head][159] = _f32(gate, 1)
    arm = report(cells)["arms"]["26"]
    assert arm["veto"] == ["new_tones_" + head, "settled_" + head, "twin_" + head]
    stable = arm["settled"][head]
    assert stable["different_cells"] == stable["different"] == 2
    assert stable["measured"] == 24 * (76 - bound) + 40 * (97 - bound + 123 - bound)
    assert arm["twins"][head]["different_pairs"] == arm["twins"][head]["different"] == 1


def test_voice_tail_includes_both_sides_of_tone_omission_and_rest(cells):
    _six_losses(cells)
    for c in _twins(cells, _CONTROL, 0):
        for key in ("keep", "reset", "26", "15"):
            for i in (101, 102, 151, 152):
                c[key]["primary"][i] = 1.0
    arm = report(cells)["arms"]["26"]
    assert arm["veto"] == []
    g = arm["groups"]["controls_gap0"]
    assert g["whole"]["primary"]["warm"] == 8
    assert g["first26"]["primary"]["warm"] == 2
    assert g["rest"]["primary"]["warm"] == 6


@pytest.mark.parametrize(
    "bad", (False, 1, "0", -0.01, 1.01, 0.90, float("nan"), float("inf"))
)
def test_reject_non_native_scores_in_last_cell(cells, bad):
    cells[-1]["15"]["primary"][-1] = bad
    with pytest.raises(Invalid, match="^hf415_score$"):
        report(cells)


@pytest.mark.parametrize(
    "mutate,reason",
    (
        (lambda rows: rows.pop(), "hf415_count"),
        (lambda rows: rows[0].pop("15"), "hf415_cell"),
        (lambda rows: rows[0].update(note="synthetic"), "hf415_cell"),
        (lambda rows: rows.__setitem__(0, rows[1]), "hf406_grid"),
        (
            lambda rows: rows[0]["reset"]["primary"].__setitem__(150, -0.0),
            "hf415_reference",
        ),
        (lambda rows: rows[0]["reset"]["vad"].__setitem__(75, 0.0), "hf406_support"),
        (lambda rows: rows[0]["26"].update(vad=[]), "hf415_trace"),
        (lambda rows: rows[0]["15"].pop("primary"), "hf415_trace"),
        (lambda rows: rows[0]["26"]["primary"].pop(), "hf415_length"),
        (lambda rows: rows[0]["26"].update(primary=(0.0,) * 160), "hf415_length"),
        (lambda rows: rows[0]["26"]["probe"].__setitem__(74, -0.0), "hf415_prefix"),
    ),
)
def test_input_and_reference_invariants(cells, mutate, reason):
    mutate(cells)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        report(cells)


@pytest.mark.parametrize(
    "head,i",
    (
        ("primary", 14),
        ("probe", 11),
        ("probe", 75),
        ("primary", 76),
        ("primary", 151),
        ("probe", 152),
        ("primary", 159),
    ),
)
def test_support_includes_every_actual_frame_after_omissions(cells, head, i):
    values = cells[0]["26"][head]
    values[i] = 0.0 if values[i] is None else None
    with pytest.raises(Invalid, match="^hf415_support$"):
        report(cells)


def test_omitted_crossing_only_lost_to_keep_and_counts_balance(cells):
    _six_losses(cells)
    for c in _twins(cells):
        c["keep"]["primary"][75] = 1.0
        c["keep"]["primary"][151] = 1.0
    for c in _twins(cells, _REQUEST, 26):
        for path in ("keep", "reset", "15", "26"):
            c[path]["probe"][73] = 1.0
        c["26"]["probe"][77] = 1.0
    result = report(cells)
    assert result["arms"]["26"]["veto"] == ["before_requests_gap26_probe"]
    for arm in result["arms"].values():
        tones = arm["groups"]["tones"]["whole"]["primary"]
        assert tones["lost_vs_keep"] == 4
        assert tones["lost_cells_vs_keep"] == 2
        assert tones["lost_vs_reset"] == tones["lost_cells_vs_reset"] == 0
        for g in arm["groups"].values():
            for name in g.keys() - {"n"}:
                b = g[name]
                for head in _HEADS:
                    e = b[head]
                    assert all(type(v) is int and v >= 0 for v in e.values())
                    assert e["recovered_cells"] <= e["recoverable_cells"] <= b["n"]
                    assert (
                        e["reset_measured"]
                        <= e["warm_measured"]
                        <= e["keep_measured"]
                        <= b["frames"]
                    )
                    for ref in ("keep", "reset"):
                        assert (
                            e["warm"]
                            == e[ref] + e["gained_vs_" + ref] - e["lost_vs_" + ref]
                        )
                        assert (
                            e["warm_cells"]
                            == e[ref + "_cells"]
                            + e["gained_cells_vs_" + ref]
                            - e["lost_cells_vs_" + ref]
                        )


@pytest.mark.parametrize("arm,head", tuple(product(_ARMS, _HEADS)))
def test_twin_disagreement_even_on_unmeasured_reset_frame(cells, arm, head):
    _six_losses(cells)
    pair = _twins(cells, _REQUEST, 26)
    pair[0][arm][head][76] = -0.0
    result = report(cells)["arms"]
    assert result["26"]["veto"] == (["twin_" + head] if arm == "26" else [])
    assert result["15"]["veto"] == (
        ["insufficient_recovery", "twin_" + head]
        if arm == "15"
        else ["insufficient_recovery"]
    )
    assert result[arm]["twins"][head]["different_pairs"] == 1
    assert result[arm]["settled"][head]["different_cells"] == 0

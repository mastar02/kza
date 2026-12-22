"""HF406. Hand-built traces, independent of the detector and the audio calendar."""

from copy import deepcopy
from itertools import product
import json
import struct

import pytest

from continuity_score import report
from experiment import Invalid
from quiet_follow import CLIPS

_REQUEST = "tune-0-001-0"
_CONTROL = "guard-0-000-0"


def _f32(value, step=0):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return struct.unpack("<f", struct.pack("<I", bits + step))[0]


def _cell(level, hz, twin, voice=None, gap=None):
    n = 160 if voice is None else 76 + gap + 96
    cell = dict(level=level, hz=hz, twin=twin, voice=voice, gap=gap)
    for key in ("keep", "reset"):
        trace = {}
        for name, delay in (("vad", 0), ("primary", 15), ("probe", 11)):
            values = [0.0] * n
            values[:delay] = [None] * delay
            if key == "reset":
                for skip in (75, 151) if voice is None else (75,):
                    end = min(n, skip + 1 + delay)
                    values[skip:end] = [None] * (end - skip)
            trace[name] = values
        cell[key] = trace
    return cell


@pytest.fixture
def cells():
    return [
        _cell(*key)
        for key in product(
            (64, 22), (1000, 3000, 7050, 1037, 3037, 7087), ("fixed", "moving")
        )
    ] + [
        _cell(level, 1000, twin, voice, gap)
        for level, voice, gap, twin in product(
            (64, 22), CLIPS, (0, 26), ("fixed", "moving")
        )
    ]


def _twins(cells, voice=None, gap=None):
    result = [
        c
        for c in cells
        if (c["level"], c["hz"], c["voice"], c["gap"]) == (64, 1000, voice, gap)
    ]
    assert len(result) == 2
    return result


def test_grid_preserves_unavailable_frames_last_eight_and_canonical_order(cells):
    original = deepcopy(cells)
    result = report(cells)
    assert cells == original
    assert result == report(cells[::-1])
    assert result["n"] == 104 and result["pairs"] == 52
    assert result["veto"] == result["violations"] == []
    g = result["groups"]
    assert g["tones"]["n"] == 24 and g["voices"]["n"] == 80
    assert g["requests"]["n"] == g["controls"]["n"] == 40
    assert g["tone_7050"]["n"] == 4
    assert g["level22"]["n"] == 52
    assert g["controls_gap26"]["n"] == g["requests_gap0"]["n"] == 20
    tones = g["tones"]["whole"]
    assert tones["frames"] == 24 * 160
    assert tones["vad_low"]["keep"] == 24 * 160
    assert tones["vad_low"]["reset"] == 24 * 158
    assert tones["primary"]["keep_measured"] == 24 * 145
    assert tones["primary"]["reset_measured"] == 24 * 120
    assert tones["probe"]["reset_measured"] == 24 * 128
    assert tones["vad"]["reset_measured"] == 24 * 158
    assert g["gap0"]["first26"]["primary"]["reset_measured"] == 40 * 11
    assert g["gap0"]["first26"]["probe"]["reset_measured"] == 40 * 15
    assert g["gap26"]["first26"]["primary"]["reset_measured"] == 40 * 26
    assert g["all"]["before"]["frames"] == 40 * (76 + 102)
    assert g["all"]["first26"]["frames"] == 80 * 26
    assert g["all"]["rest"]["frames"] == 80 * 70
    assert (
        result["twins"]["reset"]["vad"]["measured"]
        == (24 * 158 + 40 * (171 + 197)) // 2
    )
    encoded = json.dumps(result, allow_nan=False)
    assert '"trace"' not in encoded and '"scores"' not in encoded


@pytest.mark.parametrize(
    ("head", "gate", "boundary"), (("primary", 0.40, 26), ("probe", 0.90, 22))
)
def test_omitted_unready_and_changed_are_distinct_losses_at_exact_f32_gate(
    cells, head, gate, boundary
):
    for c in _twins(cells, _REQUEST, 0):
        for i in (75, 76, 76 + boundary - 3):
            c["keep"][head][i] = _f32(gate)
        c["reset"][head][76 + boundary - 3] = _f32(gate, -1)
        c["reset"][head][76 + boundary - 2] = _f32(gate)
        for way in ("keep", "reset"):
            c[way][head][101] = _f32(gate)
            c[way][head][102] = _f32(gate, -1)
    result = report(cells)
    assert not result["veto"]
    g = result["groups"]["requests_gap0"]
    assert g["before"][head]["lost_omitted"] == 2
    assert g["first26"][head]["lost_warmup"] == 2
    assert g["first26"][head]["lost_changed"] == 2
    assert g["first26"][head]["gained"] == 2
    assert g["first26"][head]["both"] == 2
    assert g["whole"][head]["lost"] == 6
    assert g["whole"][head]["lost_cells"] == 0
    assert g["before"][head]["lost_cells"] == 2
    assert g["rest"][head]["keep"] == 0
    assert result["groups"]["controls"]["whole"][head]["lost"] == 0


@pytest.mark.parametrize("head,local", (("primary", 26), ("probe", 22)))
def test_first_required_frame_is_inclusive_and_counts_signed_zero(cells, head, local):
    for c in _twins(cells):
        c["reset"][head][76 + local - 2] = -0.0
        c["reset"][head][76 + local - 1] = -0.0
    result = report(cells)
    assert result["veto"] == ["settled_" + head]
    assert [v["frames"] for v in result["violations"]] == [[76 + local]] * 2
    assert result["groups"]["tones"]["whole"][head]["different"] == 4


@pytest.mark.parametrize(
    "way,head", tuple(product(("keep", "reset"), ("primary", "probe")))
)
def test_twin_disagreement_in_early_supported_window_is_a_veto(cells, way, head):
    _twins(cells)[1][way][head][92] = -0.0
    result = report(cells)
    assert result["veto"] == ["twin_" + way + "_" + head]
    assert result["violations"][0]["frames"] == [93]
    assert result["twins"][way][head]["different_pairs"] == 1
    assert result["twins"][way][head]["different"] == 1


def test_all_violations_survive_and_vad_prefix_is_checked(cells):
    c = _twins(cells)[0]
    c["reset"]["vad"][74] = -0.0
    c["keep"]["primary"][74] = 1.0
    c["reset"]["probe"][150] = 1.0
    result = report(cells)
    assert set(result["veto"]) == {
        "prefix_vad",
        "prefix_primary",
        "settled_probe",
        "twin_keep_primary",
        "twin_reset_probe",
    }
    assert {v["reason"] for v in result["violations"]} == set(result["veto"])
    assert result == report(cells[::-1])
    tone = result["groups"]["tones"]["whole"]
    assert tone["primary"]["lost"] == 1 and tone["probe"]["gained"] == 1


def test_vad_is_measured_after_restart_without_assuming_oww_horizon(cells):
    c = _twins(cells, _CONTROL, 26)[1]
    for way in ("keep", "reset"):
        c[way]["vad"][101] = _f32(0.35)
        c[way]["vad"][102] = _f32(0.35, -1)
        c[way]["vad"][103] = _f32(0.20)
        c[way]["vad"][104] = _f32(0.20, -1)
    c["reset"]["vad"][127] = _f32(0.35)
    c["keep"]["vad"][128] = 1.0
    _twins(cells)[0]["reset"]["vad"][159] = 1.0
    result = report(cells)
    assert result["veto"] == []
    assert result["twins"]["reset"]["vad"]["different_pairs"] == 2
    g = result["groups"]["controls_gap26"]
    assert g["before"]["vad"]["both"] == 1
    assert g["first26"]["vad"]["keep"] == 0
    assert g["first26"]["vad"]["gained_cells"] == 1
    assert g["first26"]["vad_low"]["keep"] == 20 * 26 - 2
    assert g["first26"]["vad_low"]["lost_changed"] == 1
    assert g["first26"]["vad_low"]["reset"] == 20 * 26 - 3
    assert g["rest"]["vad"]["lost_cells"] == 1
    assert result["groups"]["tones"]["whole"]["vad"]["gained"] == 1


@pytest.mark.parametrize(
    "mutate,code",
    (
        (lambda cells: cells.pop(), "count"),
        (lambda cells: cells.append(cells[-1]), "count"),
        (lambda cells: cells[-1].update(cells[-2]), "grid"),
        (lambda cells: cells[0].update(level=64.0), "grid"),
        (lambda cells: cells[0].update(hz=1000.0), "grid"),
        (lambda cells: cells[0].update(gap=0), "grid"),
        (lambda cells: cells[0].update(twin="other"), "grid"),
        (lambda cells: cells[24].update(gap=False), "grid"),
        (lambda cells: cells[24].update(hz=3000), "grid"),
        (lambda cells: cells[24].update(voice="unregistered"), "grid"),
        (lambda cells: cells[24].update(voice=[]), "grid"),
        (lambda cells: cells[-1].update(text="unexpected"), "cell"),
        (lambda cells: cells[-1].pop("reset"), "cell"),
        (lambda cells: cells[0]["reset"].pop("vad"), "trace"),
        (lambda cells: cells[0]["keep"].update(vad=()), "trace"),
        (lambda cells: cells[0]["keep"].update(other=[]), "trace"),
        (lambda cells: cells[0]["keep"]["vad"].pop(), "length"),
        (lambda cells: cells[-1]["reset"]["probe"].append(1.0), "length"),
    ),
)
def test_invalid_grid_or_shape_aborts_instead_of_returning_partial_counts(
    cells, mutate, code
):
    mutate(cells)
    with pytest.raises(Invalid, match=f"^hf406_{code}$"):
        report(cells)


@pytest.mark.parametrize(
    "value",
    (
        0,
        True,
        0.35,
        0.20,
        0.400000001,
        -0.125,
        1.125,
        float("nan"),
        float("inf"),
        "zero",
    ),
)
def test_only_exact_finite_python_f32_probabilities(cells, value):
    cells[0]["keep"]["primary"][-1] = value
    with pytest.raises(Invalid, match="^hf406_score$"):
        report(cells)


@pytest.mark.parametrize(
    "way,head,index",
    (
        ("keep", "vad", 0),
        ("keep", "primary", 14),
        ("keep", "primary", 15),
        ("keep", "probe", 10),
        ("keep", "probe", 11),
        ("keep", "primary", 75),
        ("reset", "vad", 75),
        ("reset", "vad", 76),
        ("reset", "primary", 75),
        ("reset", "primary", 90),
        ("reset", "primary", 91),
        ("reset", "probe", 86),
        ("reset", "probe", 87),
        ("reset", "probe", 151),
        ("reset", "vad", 151),
        ("reset", "vad", 152),
        ("reset", "vad", 159),
        ("reset", "primary", 159),
        ("reset", "probe", 159),
    ),
)
def test_fill_a_hole_or_remove_a_required_score(cells, way, head, index):
    trace = cells[0][way][head]
    trace[index] = 0.0 if trace[index] is None else None
    with pytest.raises(Invalid, match="^hf406_support$"):
        report(cells)


def test_voice_does_not_restart_at_tone_only_boundary(cells):
    c = _twins(cells, _REQUEST, 26)[1]
    c["reset"]["vad"][151] = None
    with pytest.raises(Invalid, match="^hf406_support$"):
        report(cells)


@pytest.mark.parametrize("gap", (0, 26))
def test_voice_minimum_length_and_mismatched_twins(cells, gap):
    pair = _twins(cells, _CONTROL, gap)
    for c in pair:
        for way in ("keep", "reset"):
            for trace in c[way].values():
                del trace[76 + gap + 26 :]
    assert not report(cells)["veto"]
    for way in ("keep", "reset"):
        for trace in pair[1][way].values():
            trace.append(0.0)
    with pytest.raises(Invalid, match="^hf406_twins$"):
        report(cells)
    for way in ("keep", "reset"):
        for trace in pair[0][way].values():
            trace.pop()
    with pytest.raises(Invalid, match="^hf406_length$"):
        report(cells)


def test_counts_balance_even_when_an_oww_violation_coexists_with_real_early_changes(
    cells,
):
    for c in _twins(cells, _REQUEST, 0):
        c["reset"]["primary"][91] = 1.0
        c["reset"]["primary"][101] = 1.0
        c["keep"]["primary"][74] = 1.0
    result = report(cells)
    whole = result["groups"]["voices"]["whole"]["primary"]
    assert whole["different"] == 6
    assert (
        whole["different_prefix"]
        == whole["different_early"]
        == whole["different_settled"]
        == 2
    )
    for g in result["groups"].values():
        for name in g.keys() - {"n"}:
            band = g[name]
            for k in ("primary", "probe", "vad", "vad_low"):
                e = band[k]
                assert 0 <= e["reset_measured"] <= e["keep_measured"] <= band["frames"]
                assert e["keep"] == e["both"] + e["lost"] <= e["keep_measured"]
                assert e["reset"] == e["both"] + e["gained"] <= e["reset_measured"]
                assert (
                    e["lost"]
                    == e["lost_warmup"] + e["lost_omitted"] + e["lost_changed"]
                )
                assert (
                    e["reset_cells"]
                    == e["keep_cells"] - e["lost_cells"] + e["gained_cells"]
                )


def test_early_shift_and_twin_vad_changes_are_diagnostic_not_cross_head_vetoes(cells):
    fixed, moving = _twins(cells, _REQUEST, 0)
    for c in (fixed, moving):
        c["keep"]["probe"][87] = _f32(0.90)
        c["reset"]["probe"][88] = _f32(0.90)
    for path in ("keep", "reset"):
        moving[path]["vad"][74] = -0.0
    result = report(cells)
    assert result["veto"] == []
    first = result["groups"]["requests_gap0"]["first26"]
    assert first["probe"]["shifted_first"] == 2
    assert first["probe"]["lost"] == first["probe"]["gained"] == 2
    assert first["probe"]["lost_cells"] == first["probe"]["gained_cells"] == 0
    for path in ("keep", "reset"):
        assert result["twins"][path]["vad"]["different"] == 1
    assert first["primary"]["early_measured"] == 20 * 10
    assert first["primary"]["settled_measured"] == 20
    assert first["probe"]["early_measured"] == 20 * 10
    assert first["probe"]["settled_measured"] == 20 * 5
    assert "settled_measured" not in first["vad"]

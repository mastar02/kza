"""AR228-L. Independent generated levels and the four synthetic AR226 mixes."""

from itertools import permutations

import numpy as np
import pytest

import array_objection as ar
import array_rebuild
from experiment import Invalid


F = 1280
NO = dict(eligible=False, relative=False, joint=False)
CLEAR = dict(eligible=True, relative=False, joint=False)
REL = dict(eligible=True, relative=True, joint=False)
BOTH = dict(eligible=True, relative=True, joint=True)


def _scene(floors=(0.002,) * 4, n=36):
    return (
        [np.full(n * F, level, dtype="<f4") for level in floors],
        [[0.0] * n for _ in floors],
        [True, False, False, False],
    )


def _voice(scene, role, start, amplitude, length=3, score=0.5):
    pcm, vad, _ = scene
    pcm[role][start * F : (start + length) * F] = amplitude
    vad[role][start : start + length] = [score] * length


def _inputs(scene, at=28):
    mixes, vads, detected = scene
    for x in mixes:
        x.flags.writeable = False
    return [mixes, vads, detected, 0, at]


@pytest.mark.parametrize("shift", [-4, -3, -2, -1, 0, 1, 2, 3, 4])
def test_positive_intersection_includes_one_shared_frame_but_not_a_touch(shift):
    scene = _scene()
    _voice(scene, 0, 20, 0.02)
    _voice(scene, 1, 20 + shift, -0.04)
    assert ar.objection(*_inputs(scene)) == (BOTH if abs(shift) <= 2 else CLEAR)


@pytest.mark.parametrize("start", [12, 13, 29, 30])
def test_window_does_not_borrow_a_missing_frame(start):
    scene = _scene()
    _voice(scene, 0, start, 0.02)
    _voice(scene, 1, start, 0.04)
    assert ar.objection(*_inputs(scene)) == (BOTH if start in (13, 29) else NO)


def test_silent_history_is_not_required_for_the_cold_floor():
    scene = _scene()
    for role in range(4):
        _voice(scene, role, 0, 0.02 if not role else 0.04, length=36)
    assert ar.objection(*_inputs(scene)) == BOTH


def test_rival_cannot_use_the_frame_before_the_left_edge():
    scene = _scene()
    _voice(scene, 0, 13, 0.02)
    _voice(scene, 1, 12, 0.04)
    assert ar.objection(*_inputs(scene)) == CLEAR


@pytest.mark.parametrize(
    ("at", "expected"), [(0, NO), (14, NO), (15, BOTH), (16, NO), (18, NO)]
)
def test_incomplete_context_abstains_even_with_two_strong_triples(at, expected):
    scene = _scene(n=19)
    _voice(scene, 0, 11, 0.02)
    _voice(scene, 1, 11, 0.04)
    assert ar.objection(*_inputs(scene, at)) == expected


@pytest.mark.parametrize(
    ("profile", "expected"),
    [("clear", BOTH), ("gain", REL), ("impact", BOTH), ("tie", CLEAR)],
)
def test_actual_mix_all_role_permutations_and_no_audio_in_result(profile, expected):
    info = dict(
        id="tune-2-013-0", sha256="0" * 64, onset=17 * F, end=20 * F, samples=86 * F
    )
    wave = np.zeros(info["samples"], dtype="<f4")
    wave[17 * F : 20 * F] = 0.5
    wave.flags.writeable = False
    mixes = [array_rebuild.synthesize(info, wave, profile, i, 42) for i in range(4)]
    vads = [[0.0] * 86 for _ in range(4)]
    for v, d in zip(
        vads, (0, 0, 0, 0) if profile == "tie" else (0, 1, 2, 1), strict=True
    ):
        v[17 + d : 20 + d] = [0.75] * 3
    for order in permutations(range(4)):
        result = ar.objection(
            tuple(mixes[i] for i in order),
            [vads[i] for i in order],
            [i == 1 for i in order],
            order.index(1),
            23,
        )
        assert result == expected
        assert all(type(value) is bool for value in result.values())


def _next(x, direction):
    return float(np.nextafter(np.float32(x), np.float32(direction)))


@pytest.mark.parametrize("step", [-1, 0, 1])
@pytest.mark.parametrize("test_raw", [False, True])
def test_native_f32_equal_lead_is_sufficient_and_one_ulp_lower_is_not(step, test_raw):
    # 1.8f * floor rounds to 2^-8 locally and 2^-9 (or 2^-7) remotely.
    # This isolates the raw and relative comparisons at exact powers of two.
    other = 2 ** (-9 if test_raw else -7)
    scene = _scene((2**-8 / 1.8, other / 1.8, 0.002, 0.002))
    boundary = float(np.sqrt(np.float32(2))) * (2**-5 if test_raw else 2**-4)
    value = _next(boundary, step) if step else boundary
    _voice(scene, 0, 20, 2**-5)
    _voice(scene, 1, 20, value)
    assert ar.objection(*_inputs(scene)) == (
        BOTH if step >= 0 else REL if test_raw else CLEAR
    )


@pytest.mark.parametrize(
    ("level", "vad", "expected"),
    [
        (2**-8, 0.5, BOTH),
        (_next(2**-8, 0), 0.5, NO),
        (2**-8, _next(0.5, 0), NO),
        (2**-8, _next(0.5, 1), BOTH),
    ],
)
def test_voiced_threshold_relative_one_and_vad_half(level, vad, expected):
    scene = _scene((2**-8 / 1.8,) * 4)
    _voice(scene, 0, 22, level, score=vad)
    _voice(scene, 1, 22, 1.0)
    assert ar.objection(*_inputs(scene)) == expected


def test_disconnected_votes_impact_and_already_triggered_peer_cannot_object():
    scene = _scene()
    _voice(scene, 0, 20, 0.02)
    _voice(scene, 1, 20, 1.0)
    scene[1][1][21] = 0.0
    _voice(scene, 2, 19, 0.32, 2)
    _voice(scene, 3, 20, -1.0)
    scene[2][3] = True
    assert ar.objection(*_inputs(scene)) == CLEAR


def test_joint_never_combines_two_rivals_or_a_disjoint_window():
    scene = _scene((0.002, 0.001, 0.006, 0.002))
    _voice(scene, 0, 20, 0.02)
    _voice(scene, 1, 20, 0.018)  # only relative
    _voice(scene, 2, 20, 0.04)  # only absolute
    _voice(scene, 3, 23, 0.5)  # both but touches only another rival below
    _voice(scene, 2, 21, 0.04)
    assert ar.objection(*_inputs(scene)) == REL


def test_joint_never_combines_two_triples_of_the_same_rival():
    scene = _scene((0.002, 0.02, 0.002, 0.002))
    # At frame 13 the p20 of role 1 is .001. Before frame 28 it is .02.
    scene[0][1][: 4 * F] = 0.001
    for i in (13, 28):
        _voice(scene, 0, i, 0.02)
    _voice(scene, 1, 13, 0.018)
    _voice(scene, 1, 28, 0.04)
    assert ar.objection(*_inputs(scene)) == REL


def test_bound_uses_the_whole_winner_window_even_if_its_peak_is_not_shared():
    scene = _scene()
    _voice(scene, 0, 14, 0.05)
    _voice(scene, 0, 25, 0.01)
    _voice(scene, 1, 25, 0.04)
    assert ar.objection(*_inputs(scene)) == CLEAR


@pytest.mark.parametrize(
    ("last", "expected"),
    [
        (0.2, BOTH),
        (0.1999999999, BOTH),
        (_next(0.2, 0), CLEAR),
    ],
)
def test_floor_freezes_before_trigger_and_only_idle_history_counts(last, expected):
    scene = _scene((0.002, 0.008, 0.002, 0.002))
    # Twelve idle frames leave the default .002 floor. Only a thirteenth
    # before W can raise it, since the quiet trigger itself is excluded.
    scene[1][1][12:19] = [0.2] * 6 + [last]
    _voice(scene, 0, 20, 0.004)
    _voice(scene, 1, 20, 0.010)
    assert ar.objection(*_inputs(scene, 19)) == expected


@pytest.mark.parametrize(
    ("low", "high", "floor"),
    [
        (0.0, 0.0, 0.0006),
        (0.2, 0.4, 0.05),
        (0.001, 0.006, 0.004999996162950993),
    ],
)
def test_p20_clamps_and_interpolates_only_last_125_idle_levels(low, high, floor):
    scene = _scene((high,) * 4, n=170)
    # 125 observed values after eviction: 25 low, 100 high. rank 24.8 rounds down to 24.799999237060547 in f32.
    scene[0][0][: 45 * F] = low
    scene[1][0][45:50] = [0.2] * 5
    _voice(scene, 0, 150, 0.25)
    mixes, vads, _, _, at = _inputs(scene, 150)
    triples = list(ar._triples(mixes[0], vads[0], at))
    expected = np.float32(0.25) / (np.float32(1.8) * np.float32(floor))
    assert triples == [(152, 0.25, float(expected))]


def test_frame_rms_matches_serial_f64_energy_with_final_f32_rounding():
    # The small squares vanish when accumulated after 1.0, but their
    # combined energy moves the reversed frame across an f32 RMS midpoint.
    frame = np.full(F, 2**-27, dtype="<f4")
    frame[:2] = [1.0, 0.00020662142196670175]
    low = float(np.float32((1 / F) ** 0.5))
    for samples, expected in ((frame, low), (frame[::-1], _next(low, 1))):
        energy = 0.0
        for sample in samples:
            energy += float(sample) * float(sample)
        assert float(np.float32((energy / F) ** 0.5)) == expected
        assert ar._rms(samples) == expected


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        (0, [], "roles"),
        (1, None, "roles"),
        (2, [True] * 3, "roles"),
        (2, [1] * 4, "roles"),
        (2, [False] * 4, "winner"),
        (3, False, "winner"),
        (3, 4, "winner"),
        (3, -1, "winner"),
        (4, 1.0, "at"),
        (4, True, "at"),
        (4, -1, "at"),
        (4, 36, "at"),
    ],
)
def test_invalid_shape_or_role_is_not_an_abstention(field, value, reason):
    args = _inputs(_scene())
    args[field] = value
    with pytest.raises(Invalid, match=f"^ar228_{reason}$"):
        ar.objection(*args)


@pytest.mark.parametrize(
    "score", [None, 0, True, "not-a-score", float("inf"), float("nan"), -0.1, 1.01]
)
def test_invalid_vad_in_the_last_role_even_on_an_unusable_window(score):
    args = _inputs(_scene(), 0)
    args[1][-1][-1] = score
    with pytest.raises(Invalid, match="^ar228_vad$"):
        ar.objection(*args)


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x.astype(">f4"),
        lambda x: x.astype("<f8"),
        lambda x: x.reshape(-1, F),
        lambda x: x[:0],
        lambda x: np.zeros_like(x, dtype=np.dtype("<f4", metadata={"x": 0})),
        *[lambda x, v=v: np.full_like(x, v) for v in (-1.01, 1.01, np.inf, np.nan)],
    ],
)
def test_pcm_type_finiteness_and_levels(change):
    args = _inputs(_scene())
    pcm = change(args[0][2])
    pcm.flags.writeable = False
    args[0][2] = pcm
    with pytest.raises(Invalid, match="^ar228_pcm$"):
        ar.objection(*args)


@pytest.mark.parametrize("both", [False, True])
def test_frame_count_must_agree_across_streams(both):
    args = _inputs(_scene())
    args[0][3] = args[0][3][:-F]
    if both:
        args[1][3].pop()
    with pytest.raises(Invalid, match="^ar228_length$"):
        ar.objection(*args)


def test_mutable_pcm_is_rejected_even_with_another_active_role():
    args = _inputs(_scene())
    args[2][3] = True
    args[0][3] = args[0][3].copy()
    with pytest.raises(Invalid, match="^ar228_pcm$"):
        ar.objection(*args)


def test_decision_ignores_evidence_beyond_w_plus_three_and_does_not_modify_pcm():
    scene = _scene()
    _voice(scene, 0, 29, 0.02)
    _voice(scene, 1, 30, 0.04, length=6)
    inputs = _inputs(scene)
    before = [pcm.tobytes() for pcm in inputs[0]]
    assert ar.objection(*inputs) == CLEAR
    assert before == [pcm.tobytes() for pcm in inputs[0]]
    short = [pcm[: 32 * F] for pcm in inputs[0]]
    vads = [v[:32] for v in inputs[1]]
    assert ar.objection(short, vads, *inputs[2:]) == CLEAR


def test_winner_and_rival_must_sustain_every_frame_not_just_a_peak():
    scene = _scene()
    _voice(scene, 0, 20, 0.02)
    _voice(scene, 1, 20, 1.0)
    _voice(scene, 1, 21, 0.01, length=1)
    assert ar.objection(*_inputs(scene)) == CLEAR


def test_sliding_triples_include_the_last_three_in_a_four_frame_run():
    scene = _scene()
    _voice(scene, 0, 21, 0.02)
    _voice(scene, 1, 20, 0.01, 1)
    _voice(scene, 1, 21, 0.04)
    assert ar.objection(*_inputs(scene)) == BOTH


@pytest.mark.parametrize(
    ("level", "expected"), [(0.01, CLEAR), (0.02, REL), (0.08, BOTH)]
)
def test_winners_two_maxima_can_come_from_different_triples(level, expected):
    # Winning relative peak .012 / .0018 early, raw peak .05 late.
    # The rival overlaps only the first, but must clear both global bounds.
    scene = _scene((0.02, 0.001, 0.002, 0.002))
    scene[0][0][: 4 * F] = 0.001
    _voice(scene, 0, 13, 0.012)
    _voice(scene, 0, 28, 0.05)
    _voice(scene, 1, 13, level)
    assert ar.objection(*_inputs(scene)) == expected

"""SF-W1. Synthetic score words on the clock of the native WakeBank."""

import pytest

import wake_phase as phase
from experiment import Invalid

# Exact IEEE binary32 words, including the thresholds rounded by Rust.
VOICE = 0x3EB33333  # 0.35 rounds down
PRIMARY = 0x3ECCCCCD  # 0.40 rounds up
EXTRA = 0x3F0CCCCD  # 0.55 rounds up
ONE = 0x3F800000
SERIES = ("primary", "tempo11", "tempo12", "extra", "vad")


def _fixture(lead=0, frames=13):
    case = dict(id="blind-0-700-0", sha256="ab" * 32, samples=frames * 1280)
    n = lead + frames
    row = dict(
        **case,
        lead=lead,
        primary=[0] * n,
        tempo11=[0] * (n + n // 10),
        tempo12=[0] * (n + n // 5),
        extra=[0] * n,
        vad=[0] * n if lead in (0, 30, 31, 40) else None,
    )
    return row, case


@pytest.mark.parametrize("lead", (0, *range(30, 41)))
def test_source_clock_keeps_fractional_cadence_from_before_the_wave(lead):
    row, case = _fixture(lead)
    # Independent cadence: one call, plus a second every tenth or fifth
    # source frame. Adjacent frames use disjoint bands, alternating winners.
    slow, slower, expected = [], [], []
    for tick in range(1, len(row["primary"]) + 1):
        high = 0x3D800000 + 8 * tick
        a, b = (high, high - 1) if tick % 2 else (high - 1, high)
        slow.append(a)
        slower.append(b)
        if tick % 10 == 0:
            slow.append(high - 2)
        if tick % 5 == 0:
            slower.append(high - 3)
        expected.append(high)
    row.update(tempo11=slow, tempo12=slower, extra=expected)
    # The primary and VAD are never part of the extra score.
    row["primary"][-1] = ONE
    if row["vad"] is not None:
        row["vad"][-2] = ONE
    phase.validate(row, case, lead)
    row["vad"] = [0] * len(expected) if row["vad"] is None else None
    with pytest.raises(Invalid):
        phase.validate(row, case, lead)


@pytest.mark.parametrize("view", ["tempo11", "tempo12"])
@pytest.mark.parametrize("offset", [-2, -1])
def test_last_double_interval_requires_either_peak_at_exact_source_position(
    view, offset
):
    # 31 prefixed frames + 9 source frames. Both clocks complete two
    # calls at source frame 39, neither would do so after resetting at 31.
    row, case = _fixture(31, 9)
    row[view][offset] = row["extra"][-1] = ONE
    phase.validate(row, case, 31)
    expected = dict(primary=None, tempo11=None, tempo12=None, extra=8, either=8)
    assert phase._instant(row) == expected | {view: 8}
    row["extra"][-2:] = [ONE, 0]
    with pytest.raises(Invalid):
        phase.validate(row, case, 31)


def test_instant_excludes_prefix_and_converts_each_view_before_taking_the_union():
    row, case = _fixture(31, 9)
    # Last prefixed frame. These peaks invalidate a phase attribution but
    # must never be credited to the wave itself.
    row["primary"][30] = PRIMARY
    row["tempo11"][33] = row["tempo12"][36] = row["extra"][30] = EXTRA
    phase.validate(row, case, 31)
    assert phase._instant(row) == dict(
        primary=None, tempo11=None, tempo12=None, extra=None, either=None
    )

    # Different rates yield an earlier hit at a larger call index. The
    # second of the two 12/10 calls at tick 35 still belongs to that tick.
    row["tempo12"][41] = row["extra"][34] = EXTRA
    row["tempo11"][39] = row["extra"][36] = EXTRA
    row["primary"][37] = PRIMARY
    phase.validate(row, case, 31)
    assert phase._instant(row) == dict(
        primary=6, tempo11=5, tempo12=3, extra=3, either=3
    )
    row["primary"][31] = PRIMARY
    assert phase._instant(row) == dict(
        primary=0, tempo11=5, tempo12=3, extra=3, either=0
    )


@pytest.mark.parametrize("view", ["tempo11", "tempo12"])
@pytest.mark.parametrize("position", [0, 30, 31, -1])
def test_one_ulp_change_in_peak_rejects_even_when_crossing_is_unchanged(view, position):
    row, case = _fixture(31)
    row[view] = [PRIMARY - 1] * len(row[view])
    row["extra"] = [PRIMARY - 1] * len(row["primary"])
    phase.validate(row, case, 31)
    row["extra"][position] += 1
    with pytest.raises(Invalid):
        phase.validate(row, case, 31)


@pytest.mark.parametrize(
    "key,value",
    [
        ("id", "blind-0-700-1"),
        ("sha256", "aa" * 32),
        ("samples", 14 * 1280),
        ("samples", float(13 * 1280)),
        ("lead", False),
        ("lead", 0.0),
        ("unexpected", {}),
    ],
)
def test_closed_native_header(key, value):
    row, case = _fixture()
    with pytest.raises(Invalid):
        phase.validate(row | {key: value}, case, 0)


@pytest.mark.parametrize("lead", [29, 41])
def test_even_a_complete_row_cannot_add_unregistered_phases(lead):
    row, case = _fixture(lead)
    with pytest.raises(Invalid):
        phase.validate(row, case, lead)


@pytest.mark.parametrize("frames,remainder", [(0, 0), (13, 1)])
def test_waves_require_nonempty_complete_frames_even_with_matching_header(
    frames, remainder
):
    row, case = _fixture(31, frames)
    row["samples"] = case["samples"] = frames * 1280 + remainder
    with pytest.raises(Invalid):
        phase.validate(row, case, 31)


def test_row_cannot_move_between_two_valid_prefixes():
    row, case = _fixture(33)
    phase.validate(row, case, 33)
    with pytest.raises(Invalid):
        phase.validate(row | {"lead": 32}, case, 33)


@pytest.mark.parametrize("name", SERIES)
@pytest.mark.parametrize("mutation", ["missing", "short", "long", "bool", "float"])
def test_series_are_required_complete_and_strictly_integer(name, mutation):
    row, case = _fixture(30)
    if mutation == "missing":
        del row[name]
    elif mutation == "short":
        row[name].pop()
    elif mutation == "long":
        row[name].append(0)
    else:
        # Both equal zero numerically, even where a maximum is recomputed.
        row[name][-1] = False if mutation == "bool" else 0.0
    with pytest.raises(Invalid):
        phase.validate(row, case, 30)


@pytest.mark.parametrize(
    "name,bad",
    [
        ("tempo11", -1),
        ("tempo12", -1),
        ("tempo11", ONE + 1),
        ("tempo12", 0x7FC00000),
        ("primary", 0x80000000),
        ("primary", ONE + 1),
        ("vad", 0x7F800000),
        ("vad", 1 << 32),
    ],
)
def test_illegal_bits_rejected_even_with_consistent_integer_maximum(name, bad):
    row, case = _fixture(40)
    row[name][-1] = bad
    if name.startswith("tempo"):
        row["extra"][-1] = max(0, bad)
    with pytest.raises(Invalid):
        phase.validate(row, case, 40)


@pytest.mark.parametrize(
    "threshold,bits", [(0.40, PRIMARY), (0.55, EXTRA), (0.35, VOICE)]
)
def test_first_uses_the_rounded_threshold_and_the_earliest_frame(threshold, bits):
    below = [0, bits - 1, bits - 1]
    assert phase.first(below, threshold) is None
    for scores, index in (
        ([bits], 0),
        (below + [bits], 3),
        ([0, bits + 1, ONE, bits], 1),
    ):
        found = phase.first(scores, threshold)
        assert type(found) is int and found == index


@pytest.mark.parametrize(
    "frame,voices,expected",
    [
        (0, [0, 1], None),
        (1, [0], 1),
        (3, [0, 1, 2], 3),
        (24, [0, 23], 24),
        (25, [0, 25], None),
        (32, [7, 8, 31], 24),
        (32, [7, 14, 15], 18),
        (32, [7, 15, 31], 17),
        (32, [31], 1),
        (32, [], None),
    ],
)
def test_age_is_oldest_voice_in_previous_24_excluding_crossing(frame, voices, expected):
    vad = [VOICE - 1] * (frame + 3)
    for i in voices:
        vad[i] = VOICE
    vad[frame:] = [ONE, ONE, ONE]
    actual = phase.age(vad, frame)
    assert type(actual) is type(expected) and actual == expected
